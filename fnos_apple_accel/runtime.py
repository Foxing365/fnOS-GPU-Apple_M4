import hashlib
from pathlib import Path

import onnxruntime as ort

COREML = "CoreMLExecutionProvider"
COMPUTE_UNITS = ("CPUAndGPU", "CPUAndNeuralEngine", "ALL")


def model_digest(path: Path) -> str:
    with path.open("rb") as model:
        return hashlib.file_digest(model, "sha256").hexdigest()


def specialize_input(model_path: Path, shape: tuple[int, ...], output: Path) -> None:
    import onnx

    model = onnx.load(model_path)
    if len(model.graph.input) != 1:
        raise ValueError("Input specialization expects a single-input model.")
    dimensions = model.graph.input[0].type.tensor_type.shape.dim
    if len(dimensions) != len(shape) or any(size < 1 for size in shape):
        raise ValueError("The input shape must match the model's input rank and be positive.")
    for dimension, size in zip(dimensions, shape, strict=True):
        if dimension.HasField("dim_value") and dimension.dim_value != size:
            raise ValueError(f"Fixed dimension {dimension.dim_value} cannot be set to {size}.")
        dimension.dim_value = size
    onnx.save(model, output)


def create_session(
    model: Path,
    compute_units: str | None,
    *,
    profile_prefix: Path | None = None,
    compute_plan: bool = False,
    threads: int = 2,
) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 2
    if profile_prefix is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile_prefix)

    providers = ["CPUExecutionProvider"]
    if compute_units is not None:
        if COREML not in ort.get_available_providers():
            raise RuntimeError("This ONNX Runtime build lacks the Core ML provider.")
        providers.insert(
            0,
            (
                COREML,
                {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": compute_units,
                    "ProfileComputePlan": str(int(compute_plan)),
                },
            ),
        )
    session = ort.InferenceSession(str(model), sess_options=options, providers=providers)
    if compute_units is not None and COREML not in session.get_providers():
        raise RuntimeError("Core ML session initialization fell back to CPU.")
    session.disable_fallback()
    return session
