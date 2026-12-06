import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import onnxruntime as ort

from .runtime import COMPUTE_UNITS, COREML, create_session, specialize_input


def run_samples(session, tensor, repeats):
    inputs = session.get_inputs()
    if len(inputs) != 1 or inputs[0].type != "tensor(float)":
        raise ValueError("The probe expects a single float32 input.")
    feed = {inputs[0].name: tensor}
    outputs = session.run(None, feed)
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        session.run(None, feed)
        samples.append((perf_counter() - start) * 1_000)
    return outputs, round(median(samples), 3)


def profile_counts(session):
    events = json.loads(Path(session.end_profiling()).read_text())
    return Counter(
        event["args"]["provider"]
        for event in events
        if event.get("cat") == "Node" and "provider" in event.get("args", {})
    )


def main():
    parser = argparse.ArgumentParser(description="Compare CPU and Core ML with synthetic input.")
    parser.add_argument("model", type=Path)
    parser.add_argument("--shape", required=True, type=lambda value: tuple(map(int, value.split(","))))
    parser.add_argument("--compute-units", choices=COMPUTE_UNITS, default="CPUAndGPU")
    parser.add_argument("--static", action="store_true", help="Specialize a temporary copy of the ONNX graph.")
    parser.add_argument("--compute-plan", action="store_true", help="Emit Core ML per-operation device placement.")
    parser.add_argument("--repeats", default=10, type=int)
    args = parser.parse_args()
    if args.repeats < 1 or not args.shape or any(size < 1 for size in args.shape):
        parser.error("A positive repeat count and input dimensions are required.")
    if args.compute_plan:
        ort.set_default_logger_severity(1)

    with TemporaryDirectory(prefix="fnos-apple-probe-") as temp:
        directory = Path(temp)
        path = args.model
        if args.static:
            path = directory / "specialized.onnx"
            specialize_input(args.model, args.shape, path)
        tensor = np.random.default_rng(0).normal(0, 0.5, size=args.shape).astype(np.float32)
        baseline = create_session(args.model, None)
        expected, cpu_ms = run_samples(baseline, tensor, args.repeats)
        del baseline
        accelerated = create_session(
            path, args.compute_units,
            profile_prefix=directory / "ort",
            compute_plan=args.compute_plan,
        )
        actual, coreml_ms = run_samples(accelerated, tensor, args.repeats)
        counts = profile_counts(accelerated)
        if [value.shape for value in expected] != [value.shape for value in actual]:
            raise RuntimeError("The output shapes differ from CPU.")
        errors = [float(np.max(np.abs(a - b))) for a, b in zip(expected, actual, strict=True)]
        if not np.all(np.isfinite(errors)):
            raise RuntimeError("Non-finite outputs detected.")
        print(json.dumps({
            "model": args.model.name,
            "shape": args.shape,
            "compute_units": args.compute_units,
            "static": args.static,
            "cpu_ms": cpu_ms,
            "coreml_ms": coreml_ms,
            "provider_kernel_events": counts,
            "output_max_abs_error": errors,
        }, indent=2))
        return int(not counts[COREML])


if __name__ == "__main__":
    raise SystemExit(main())
