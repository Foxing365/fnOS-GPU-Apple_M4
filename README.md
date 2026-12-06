# fnOS Photos Apple Acceleration

目标是在飞牛相册现有的 AI 设置中选择 Apple Silicon 加速设备，并让飞牛自己的模型和人物索引流程使用它。项目处于实验阶段。已验证原版 ARM64 飞牛人脸 worker 可以向 Mac 发出推理请求，飞牛原生设备列表仍未接通。

## M4 实测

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

## 独立测试推理桥接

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

当前观察到相册的 `ai_manager` 单独负责硬件枚举、就绪检查和任务启动。ARM 飞牛的模型 worker 则通过本地 Unix socket 接收任务。单独跑通模型服务或替换 worker 的推理调用，都不足以让苹果设备出现在相册设置中。当前公开资料中未发现可新增 Apple/Core ML 设备和推理后端的插件接口。

下一阶段需要在隔离环境接通飞牛设备枚举与调度，验证相册能显示实际设备、切换设备后调用 Mac，并在断连后显示明确的状态。还要用飞牛发起的人脸任务核对检测、特征匹配和最终人物聚合，再考虑部署到长期运行的相册。

## 参考

- [ONNX Runtime Core ML 执行后端](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)
- [飞牛 AI 相册](https://help.fnnas.com/articles/v1/photo/photo-ai)
- [社区对 NVIDIA 相册驱动的适配记录](https://github.com/conversun/fnos-apps/tree/main/apps/nvidia-driver)
