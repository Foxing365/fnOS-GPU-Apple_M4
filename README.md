# fnOS Photos Apple Acceleration

在飞牛相册的 AI 设置中选择 Apple M4，可以把人脸检测、人脸特征提取和智能识别的图像特征提取交给 Mac。飞牛继续负责照片解码、缩略图、索引和人物聚合。视频转码使用飞牛自己的链路。

## 正式部署

Mac 上有两个由系统 `launchd` 常驻的 HTTPS 服务。收到推理请求时才启动 Swift / Core ML 模型进程。默认空闲 180 秒后，各模型独立退出，轻量的 HTTPS 服务继续接受请求。

| 服务 | 默认端口 | Mac 执行的工作 | 空闲实测¹ |
| --- | ---: | --- | ---: |
| 人脸识别 | 17329 | 人脸检测（9 组输出）、人脸特征（512 维） | 19.8 MiB |
| 智能识别 | 17330 | 图像特征（768 维） | 15.5 MiB |

¹ 一台 M4 Mac mini 的进程物理内存足迹。飞牛经 HTTPS 提交三种合成张量、三个模型进程退出后采样。识别过程中会额外占用内存，空闲后的第一笔请求需要重新加载对应模型。

按部署指南构建本机模型、配置证书、安装两项系统服务并验证三条推理路径。原有的人脸部署也可以分步升级。[生产部署与回退](deploy/生产部署.md)

## 早期 ONNX Runtime 基准

使用飞牛相册 ARM 人脸标准模型 1.0.1，Mac 运行 macOS 26.7.3 和 ONNX Runtime 1.32.0。输入为随机生成的张量。Core ML 设为 `CPUAndGPU`，计算计划记录了 `MLGPUComputeDevice Apple M4`，ONNX Runtime 的运行记录也确认执行了 Core ML 节点。

| 模型 | 输入形状 | M4 CPU | M4 Core ML | 与 CPU 输出的最大绝对误差 |
| --- | --- | ---: | ---: | ---: |
| 人脸检测（det） | `1,3,640,640` | 67.86 ms | 10.71 ms | 0.0000031 |
| 人脸特征（rec） | `1,3,112,112` | 33.07 ms | 7.03 ms | 0.0000053 |

以上是 Mac 本机测试的中位数，CPU 会话使用两个线程，预热后测 8 次。时间只包含模型执行。特征模型仍有部分节点留在 CPU。输出误差来自测试输入，人物匹配和聚类需要另外做端到端回归。

## 运行模型验证

需要 Apple Silicon macOS、Python 3.11 或更新版本，以及自备的 ONNX 模型。用这个命令在项目目录安装依赖。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[probe]'
```

指定自己的模型路径。参数 `--static` 会针对给定输入尺寸生成临时副本，用于 Core ML 编译。

```sh
fnos-apple-probe /path/to/det.onnx --shape 1,3,640,640 --static --compute-plan
fnos-apple-probe /path/to/rec.onnx --shape 1,3,112,112 --static --compute-plan
```

在 Core ML 计算计划日志中查看 `Device Usage`，在 JSON 结果中查看 `provider_kernel_events`。会话列出 Core ML 只代表后端已加载，实际执行由事件计数确认，设备由计算计划确认。

## 独立实验用 Python 推理服务

服务只加载命令行允许的模型，以原版文件的 SHA-256 标识模型。发送预处理后的张量，接收模型输出，照片读取、阈值判断和人物聚合由调用方处理。项目仅授权自身代码。模型、飞牛程序和照片均由使用者自行提供。

```sh
umask 077
openssl rand -hex 32 > /tmp/fnos-apple-lab-token
fnos-apple-host --token-file /tmp/fnos-apple-lab-token \
  --model /path/to/det.onnx 1,3,640,640 \
  --model /path/to/rec.onnx 1,3,112,112
```

默认只监听回环地址。另一个终端可以发送随机张量并查看输出维度。

```sh
MODEL_KEY="$(shasum -a 256 /path/to/det.onnx | cut -d ' ' -f 1)"
python -m fnos_apple_accel.guest --endpoint http://127.0.0.1:7329 \
  --token-file /tmp/fnos-apple-lab-token --model-key "$MODEL_KEY" --shape 1,3,640,640
```

跨虚拟机实验可以用 `--bind` 指定 Mac 的私网地址，用 `--peer` 限定测试虚拟机的 IP。明文连接用于隔离网络里的合成输入测试。传输个人照片生成的张量需要加密隧道。服务接口需要随机令牌，不接受上传模型。

`lab/onnxruntime` 是供单个测试进程使用的 Python 导入适配层。只有显式设置 `FNOS_APPLE_ENDPOINT`、`FNOS_APPLE_TOKEN_FILE`、`FNOS_APPLE_MODEL_KEYS` 并匹配模型哈希的会话才切到 Mac。它目前覆盖常用的张量 `run()` 和模型元数据接口。

可以在实验用 ARM64 飞牛上通过临时 Unix socket 启动原版 worker，提交一张测试图。指定设备上已有的 worker 和模型路径。脚本创建独立进程，结束时清理临时文件。

```sh
export FNOS_FACE_WORKER=/path/to/face_det.bin
export FNOS_FACE_MODELS=/path/to/face-model-1.0.1
export FNOS_ORT_PATH=/path/to/ai-manager/python/site-packages
export FNOS_APPLE_ENDPOINT='http://<mac-private-ip>:7329'
export FNOS_APPLE_TOKEN_FILE=/path/to/lab-token
sh lab/run-face-worker.sh /path/to/test-image.jpg
```

脚本输出 worker 的返回码和人脸数量。Mac 端日志记录收到的模型标识。ARM64 上实测原版 worker 成功预热两份模型，并通过相同桥接处理图片。空白图返回零张人脸，NASA 公开测试照片在实验阈值 `FNOS_FACE_CONFIDENCE=0.45` 下返回一张人脸特征。两次图片测试均经过 Mac 端的人脸检测，照片测试也经过 Mac 端的特征提取。 [测试照片来源](https://scikit-image.org/docs/stable/api/skimage.data#skimage.data.astronaut)

## 原生相册接入

原生相册通过 `/p/api/v1/ai-base/` 下的 `gpus`、`setting`、`gpu` 和 `validate-gpu` 读取设备、显示所选设备并提交切换。相册后端向 `ai_manager_internal.sock` 转发带签名的请求。ARM 飞牛 0.9.14 相册前端读取 `data.list` 中的 `id` 和 `name`，并通过 `gpuId` 提交选择。

实验版 `fnos-apple-manager` 在 Unix socket 边界保留请求正文、签名和原有鉴权。观察模式只记录设置和安装接口的返回码。发现模式在 Mac 返回真实 Apple Silicon 型号且对应模型已加载时增加设备选项。实测飞牛 1.2.1011 对带签名的 Apple 设备选择返回 `400 / invalid hardware`，未签名请求返回 `5000 / invalid sign`。配置匹配实测的拒绝码和消息后，适配层才记录 Apple 选择。选中时，worker 的 ONNX 导入适配层把已允许的人脸模型请求送给 Mac。取消选择后，同一 worker 回到本地会话。

```sh
fnos-apple-manager --listen /path/to/lab-observer.sock --upstream /path/to/lab-ai-manager.sock
python -m unittest discover -s tests -v
```

本次测试保留了原 socket 的访问权限，通过临时 bind mount 为测试机的 `face_det.bin` 加入 ONNX 适配层。适配层和 worker 共用 `--selection-file` 与 `FNOS_APPLE_SELECTION_FILE` 指定的状态文件。设置页显示「Apple M4」「调用成功」，刷新后保持选中。扫描一张 NASA 公开测试照片时，原版 `ai_manager` 启动人脸 worker，Mac 在预热后收到该照片的检测和特征提取请求，两者都成功返回。Mac 端的检测与特征提取耗时分别为 14.8 ms 和 9.5 ms，计时不含传输与人物聚合。Core ML 计算计划显示两者都包含 Apple M4 GPU 执行的算子。 [测试照片来源](https://scikit-image.org/docs/stable/api/skimage.data#skimage.data.astronaut)

实验测试覆盖张量输入限制、模型允许列表、鉴权错误原样返回、分块传输后的签名验证、设备选择与断连，以及推理临时目录的清理范围。

## 旧实验环境的登录自启与恢复

`lab/boot/` 包含 Mac 和测试虚拟机使用的启动配置。

- Mac 将项目安装到独立 Python 环境，将两个模型和测试令牌保存在自己的长期使用目录。用这个 Python 运行 `write-launch-agent.py <目录> --bind <Mac 私网地址> --peer <测试机地址>` 生成 LaunchAgent，再通过 `launchctl bootstrap "gui/$(id -u)" <plist>` 加载。推理服务随后随 macOS 用户登录启动。
- 测试虚拟机将项目代码和 `lab/onnxruntime` 放在 `/root/fnos-apple-lab`。将原版 `face_det.bin` 保存在其中的 `worker/face_det.bin`，并将原版 worker 的 `lib` 目录链接至 `worker/lib`。将 `guest-boot.sh` 安装为 `boot-helper.sh`，将 `face-worker.sh` 安装为 `worker/bridge-launch.sh`。
- 测试虚拟机的 `boot.env` 记录 `LAB_HOSTNAME`、`FNOS_APPLE_ENDPOINT`、`FNOS_APPLE_MODEL_KEYS`、`FNOS_APPLE_REJECTION_CODE` 和 `FNOS_APPLE_REJECTION_MESSAGE`。使用与 Mac 对应的两个模型哈希和单独生成的测试令牌。对实测飞牛版本，硬件拒绝码和消息分别是 `400` 和 `invalid hardware`。
- 将 `fnos-apple-lab.service` 放入测试虚拟机的 `/etc/systemd/system/`，将 `ai-manager.conf` 放入该虚拟机的 `/etc/systemd/system/ai_manager.service.d/`，然后执行 `systemctl daemon-reload`。启动时先验证原版 worker 文件，再挂载适配层。转发服务在独立 socket 上完成权限同步和签名拒绝探测，再以原子重命名接管原路径。关闭兼容服务时按 inode 核对后恢复原 socket。

实测通过了一次完整的飞牛测试虚拟机重启。登录相册后，Apple M4 仍处于选中状态，关闭后重新选择也返回「调用成功」。重启后添加了一张不同尺寸的测试照片。人脸检测和特征提取均由 Mac 的 LaunchAgent 服务处理，预热后的 Mac 执行时间为 16.3 ms 和 7.2 ms，均返回 HTTP 200。Core ML 计算计划确认两个模型均使用了 Apple M4 GPU。

## 故障恢复复测

- 注入转发服务就绪失败后，原 socket 的 inode 保持不变，未签名请求仍被飞牛拒绝。强制终止运行中的转发进程后，systemd 恢复原 socket，并重新启动转发。接管前后的 ACL 一致。
- Mac 推理进程暂停时，相册刷新后显示硬件加速关闭，保存的 Apple 选择仍在。强制终止进程后，LaunchAgent 启动了新进程，并清除该监听地址和端口对应的旧模型临时目录。正式模型和令牌文件继续保留。
- 飞牛管理请求缺少签名时返回 `5000 / invalid sign`。测试虚拟机请求 Mac 推理接口时，缺少令牌返回 HTTP 403。
- 应用上述修复后再次完整重启测试虚拟机。原生相册恢复了 Apple M4 选择，随后识别了另一张不同尺寸的公开测试照片。预热后的检测和特征提取分别用时 19.6 ms 和 9.9 ms，Mac 端均返回 HTTP 200。测试覆盖故障恢复后的新任务。

### 恢复未完成的人脸识别

Apple 推理连接异常时，worker 在测试机上记录待恢复状态。Mac 连续两次报告 Apple GPU 和两个人脸模型均已就绪后，转发服务调用测试机配置的补扫程序。待恢复状态保存在 `/root/fnos-apple-lab/recovery`。触发失败时保留状态并重试。若触发过程中又有推理失败，新状态继续保留。照片、张量和人脸特征由原有流程处理。

在测试机上将 `lab/boot/wake-photos.py` 安装为 `/root/fnos-apple-lab/wake-photos.py`，设置为可执行文件。在 `boot.env` 增加 `FNOS_APPLE_RESUME_COMMAND=/root/fnos-apple-lab/wake-photos.py`，并在同一目录保存 `recovery-photos.json`。示例中的目录需要已由该相册用户加入索引，`photo_user` 是飞牛相册内部用户 ID。

```json
{"hostname":"fnos-lab-example","directory":"/path/to/indexed/Photos","photo_user":1}
```

该程序向配置的目录写入一张临时空白 PNG。原版相册索引后，程序删除临时文件并等待该账户的原生 `autoRemain` 补扫启动。测试配置只覆盖一个相册账户，依赖相册 0.9.14 的索引和定时行为。它以只读方式查询相册的索引记录。

批量故障测试使用同一张公开人像的 12 个不同版本。前 6 张完成后，在第 7 张检测结果返回前终止 Mac 推理进程。监听中断 183 秒，恢复后约 131 秒开始自动补扫。补扫在重启后的 Mac 推理进程上使用 Apple M4，完成剩余 6 张的检测和特征提取。飞牛索引中 12 张各有一条人脸记录，临时图片已移除。

## 参考

- [生产部署、HTTPS、自启和回退](deploy/生产部署.md)
- [ONNX Runtime Core ML 执行后端](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)
- [飞牛 AI 相册](https://help.fnnas.com/articles/v1/photo/photo-ai)
- [社区对 NVIDIA 相册驱动的适配记录](https://github.com/conversun/fnos-apps/tree/main/apps/nvidia-driver)
