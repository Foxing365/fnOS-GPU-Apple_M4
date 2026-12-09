"""Build the native fnOS medium image encoder from a local original ONNX model."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

MODEL_KEY = "73a177536d297a3e3767ee1cd55f4ab9045bd0c2a4ac9a584fb77eaf3b7e1988"
# Canonical protobuf of the supported vision projection before the final ONNX L2 and division.
GRAPH_DIGEST = "fcac00fa924703bef46df1bc835b8c60592ea57a256fdcb86c1b5fe81714adbd"
BLOB_DIGEST = "c7de9d3885745b55e4b9dc469aa450736ad0c7a6106f0b721448ee2c3c7e45fc"
SPEC = Path("Data/com.microsoft.OnnxRuntime/model.mlmodel")
WEIGHTS = SPEC.parent / "weights/weight.bin"


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def export_partitions(model, cache):
    import onnxruntime as ort

    provider = "CoreMLExecutionProvider"
    if ort.__version__ != "1.32.0" or provider not in ort.get_available_providers():
        raise RuntimeError("Use ONNX Runtime 1.32.0 on an Apple Silicon Mac with Core ML")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    settings = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU",
                "ProfileComputePlan": "0", "ModelCacheDirectory": str(cache)}
    session = ort.InferenceSession(str(model), sess_options=options,
                                   providers=[(provider, settings), "CPUExecutionProvider"])
    if provider not in session.get_providers():
        raise RuntimeError("Core ML export failed")
    session.disable_fallback()


def discover_projection(model, workspace):
    cache = workspace / "ort-cache"
    cache.mkdir()
    # Release the runtime and any compiler allocations before rewriting the protobuf.
    process = get_context("spawn").Process(target=export_partitions, args=(model, cache))
    process.start()
    try:
        process.join()
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
    if process.exitcode != 0:
        raise RuntimeError("Could not export the original model to Core ML")
    # ORT keys the outer directory by model URL and can reorder the blob records.
    # Select the locally generated projection by the public Core ML signature.
    candidates = []
    for manifest in cache.rglob("Manifest.json"):
        package = manifest.parent
        if (package / SPEC).is_file() and (package / WEIGHTS).is_file():
            if is_projection(parse(package / SPEC)):
                candidates.append(package)
    if len(candidates) != 1:
        raise ValueError("Could not identify one supported image projection in the Core ML cache")
    return candidates[0]


def parse(path):
    from coremltools.proto import Model_pb2

    model = Model_pb2.Model()
    model.ParseFromString(path.read_bytes())
    return model


def is_projection(model):
    from coremltools.proto import FeatureTypes_pb2

    fp32 = FeatureTypes_pb2.ArrayFeatureType.FLOAT32
    def features(descriptions):
        return [(v.name, v.type.multiArrayType.dataType, list(v.type.multiArrayType.shape))
                for v in descriptions]
    return (model.WhichOneof("Type") == "mlProgram"
            and features(model.description.input) == [("image", fp32, [1, 3, 224, 224])]
            and features(model.description.output) == [("_itc_vl_image_proj_fc_MatMul_output_0", fp32, [1, 768])])


def canonical_digest(model):
    return hashlib.sha256(model.SerializeToString(deterministic=True)).hexdigest()


def constants(model):
    def visit(block):
        for op in block.operations:
            if op.type == "const" and "val" in op.attributes:
                yield op.attributes["val"]
            for nested in op.blocks:
                yield from visit(nested)
    for name in sorted(model.mlProgram.functions):
        blocks = model.mlProgram.functions[name].block_specializations
        for spec in sorted(blocks):
            yield from visit(blocks[spec])


def raw_fp32(value):
    from google.protobuf.internal.decoder import _DecodeVarint

    if not value.HasField("immediateValue"):
        return None
    immediate = value.immediateValue
    if not immediate.HasField("tensor") or not immediate.tensor.HasField("floats"):
        return None
    floats = immediate.tensor.floats
    if len(floats.values) < 64:
        return None
    packed = floats.SerializeToString()
    length, start = _DecodeVarint(packed, 1)
    if packed[0] != 10 or length != len(packed) - start or length != 4 * len(floats.values):
        raise ValueError("Unexpected packed FP32 constant representation")
    return memoryview(packed)[start:]


def compact(source, target, *, supplied):
    import numpy as np
    from coremltools.libmilstoragepython import _BlobStorageReader, _BlobStorageWriter
    from google.protobuf.internal.encoder import _VarintBytes

    manifest = json.loads((source / "Manifest.json").read_text())
    links = set(item["path"] for item in manifest["itemInfoEntries"].values())
    if links != {"com.microsoft.OnnxRuntime/model.mlmodel", "com.microsoft.OnnxRuntime/weights"}:
        raise ValueError("Unexpected source package layout")
    if supplied and file_digest(source / WEIGHTS) != BLOB_DIGEST:
        raise ValueError("Unexpected original Core ML weights")

    program = parse(source / SPEC)
    original_graph_digest = canonical_digest(program)
    if not is_projection(program):
        raise ValueError("Unexpected image projection signature")
    if supplied and original_graph_digest != GRAPH_DIGEST:
        raise ValueError("Unrecognized external source package; omit --source-package to export the local ONNX")
    (target / WEIGHTS.parent).mkdir(parents=True)
    shutil.copyfile(source / "Manifest.json", target / "Manifest.json")
    shutil.copyfile(source / WEIGHTS, target / WEIGHTS)
    writer = _BlobStorageWriter(str(target / WEIGHTS), False)
    moved = {}
    for index, value in enumerate(constants(program)):
        raw = raw_fp32(value)
        if raw is None:
            continue
        offset = writer.write_float_data(np.frombuffer(raw, dtype="<f4"))
        moved[index] = (offset, len(raw), hashlib.sha256(raw).digest())
        value.ClearField("immediateValue")
        value.blobFileValue.fileName = "@model_path/weights/weight.bin"
        value.blobFileValue.offset = offset
    del writer
    if len(moved) != 172:
        raise ValueError("Unexpected number of externalized FP32 constants")
    (target / SPEC).write_bytes(program.SerializeToString(deterministic=True))
    del program
    gc.collect()

    # Invert the transformation from the saved files and verify every original graph field.
    restored = parse(target / SPEC)
    reader = _BlobStorageReader(str(target / WEIGHTS))
    for index, value in enumerate(constants(restored)):
        if index not in moved:
            continue
        offset, size, expected = moved[index]
        reference = value.blobFileValue
        if reference.fileName != "@model_path/weights/weight.bin" or reference.offset != offset:
            raise ValueError("Incorrect external weight reference")
        data = reader.read_float_data(offset).tobytes()
        if len(data) != size or hashlib.sha256(data).digest() != expected:
            raise ValueError("Externalized weight bytes changed")
        value.ClearField("blobFileValue")
        value.immediateValue.tensor.floats.ParseFromString(b"\x0a" + _VarintBytes(size) + data)
    if canonical_digest(restored) != original_graph_digest:
        raise ValueError("Restoring the externalized weights changed the graph")
    # The original blob is an append-only prefix except for the four-byte record count.
    with (source / WEIGHTS).open("rb") as old, (target / WEIGHTS).open("rb") as new:
        count = int.from_bytes(old.read(4), "little")
        if int.from_bytes(new.read(4), "little") != count + len(moved):
            raise ValueError("Invalid new blob record count")
        while chunk := old.read(4 * 1024 * 1024):
            if new.read(len(chunk)) != chunk:
                raise ValueError("An original weight record changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Local original fnOS img2vec.onnx")
    parser.add_argument("--output", required=True, type=Path, help="New SmartImage.mlmodelc directory")
    parser.add_argument("--source-package", type=Path,
                        help="Optional original ORT projection package containing Manifest.json and Data")
    args = parser.parse_args()
    os.umask(0o077)
    model = args.model.resolve(strict=True)
    if file_digest(model) != MODEL_KEY:
        parser.error("Unexpected medium image encoder SHA-256")
    destination = args.output.absolute()
    if destination.exists() or destination.is_symlink() or destination.name != "SmartImage.mlmodelc":
        parser.error("The output must be a new directory named SmartImage.mlmodelc")
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    with TemporaryDirectory(dir=destination.parent, prefix=".smart-build-") as tmp:
        workspace = Path(tmp)
        source = (args.source_package.resolve(strict=True) if args.source_package
                  else discover_projection(model, workspace))
        package = workspace / "SmartImage.mlpackage"
        compact(source, package, supplied=args.source_package is not None)
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), str(workspace)], check=True)
        built = workspace / destination.name
        if not (built / "model.mil").is_file():
            raise RuntimeError("Apple's compiler did not produce a complete image model")
        built.rename(destination)


if __name__ == "__main__":
    main()
