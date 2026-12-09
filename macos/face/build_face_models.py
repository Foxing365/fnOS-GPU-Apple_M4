"""Build the two verified fnOS face models as complete Core ML bundles on Apple Silicon."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

MODELS = {
    "FaceDetector": ("det.onnx", "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91", (1, 3, 640, 640)),
    "FaceRecognizer": ("rec.onnx", "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43", (1, 3, 112, 112)),
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def lower_recognizer(model):
    nodes = list(model.graph.node)
    flatten, linear, normalization = nodes[-3:]
    if [n.op_type for n in nodes[-3:]] != ["Flatten", "Gemm", "BatchNormalization"]:
        raise ValueError("Unexpected recognizer tail")
    axis = next(helper.get_attribute_value(a) for a in flatten.attribute if a.name == "axis")
    if axis != 1 or list(flatten.input) != ["680"] or list(normalization.output) != ["683"]:
        raise ValueError("Unexpected recognizer axes or names")

    def shape(name, dims):
        model.graph.initializer.append(numpy_helper.from_array(np.array(dims, dtype=np.int64), name))
        return name

    # The native network's 1x512x7x7 activation is contiguous in ONNX NCHW order.
    # Rank-4 BN broadcasts the original five inputs over two singleton spatial axes.
    flat = helper.make_node("Reshape", ["680", shape("face_flatten_shape", [1, 25088])], ["681"],
                            name="face_equivalent_flatten")
    expand = helper.make_node("Reshape", ["682", shape("face_bn_nchw", [1, 512, 1, 1])],
                              ["bn_682_nchw"], name="face_expand_features")
    normalization.input[0] = "bn_682_nchw"
    normalization.output[0] = "bn_683_nchw"
    restore = helper.make_node("Reshape", ["bn_683_nchw", shape("face_bn_vector", [1, 512])],
                               ["683"], name="face_restore_features")
    del model.graph.node[:]
    model.graph.node.extend(nodes[:-3] + [flat, linear, expand, normalization, restore])


def export(name, src, shape, workspace, dest):
    model = onnx.load(src)
    dims = model.graph.input[0].type.tensor_type.shape.dim
    if len(dims) != len(shape):
        raise ValueError("Unexpected model rank")
    for dim, value in zip(dims, shape, strict=True):
        if dim.HasField("dim_value") and dim.dim_value != value:
            raise ValueError("Input specialization conflicts with a fixed dimension")
        dim.dim_value = value
    if name == "FaceRecognizer":
        lower_recognizer(model)
    onnx.checker.check_model(model)
    path = workspace / f"{name}.onnx"
    onnx.save(model, path)
    del model

    cache = workspace / f"{name}-cache"
    cache.mkdir(mode=0o700)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    provider = "CoreMLExecutionProvider"
    providers = [(provider, {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU",
                             "ProfileComputePlan": "0", "ModelCacheDirectory": str(cache)}),
                 "CPUExecutionProvider"]
    session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
    if provider not in session.get_providers():
        raise RuntimeError("Missing Core ML execution provider")
    session.disable_fallback()
    del session
    packages = list(cache.rglob("compiled_model.mlmodelc"))
    if len(packages) != 1:
        raise RuntimeError(f"Expected one complete Core ML partition for {name}")
    shutil.copytree(packages[0], dest)
    return {str(f.relative_to(dest)): digest(f) for f in sorted(dest.rglob("*")) if f.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Directory of original fnOS det.onnx and rec.onnx")
    parser.add_argument("--output", required=True, type=Path, help="New, private directory for the model bundles")
    args = parser.parse_args()
    if ort.__version__ != "1.32.0" or "CoreMLExecutionProvider" not in ort.get_available_providers():
        parser.error("Use macOS arm64 ONNX Runtime 1.32.0 with Core ML")
    for filename, expected, _ in MODELS.values():
        if digest(args.source / filename) != expected:
            parser.error(f"Original model digest differs: {filename}")
    destination = args.output.absolute()
    if destination.exists() or destination.is_symlink():
        parser.error("Use a new output directory")
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".face-build-") as temp:
        workspace = Path(temp)
        result = workspace / "complete"
        result.mkdir(mode=0o700)
        manifest = {}
        for name, (filename, _, shape) in MODELS.items():
            target = result / f"{name}.mlmodelc"
            manifest[target.name] = export(name, args.source / filename, shape, workspace, target)
        (result / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        result.rename(destination)


if __name__ == "__main__":
    main()
