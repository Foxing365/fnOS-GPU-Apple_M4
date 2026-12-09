"""Compile the Swift workers for locally built models and install their stdlib-only HTTPS entry points."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

SOURCE = Path(__file__).resolve().parent
FACE_BUNDLES = {"det": "FaceDetector.mlmodelc", "rec": "FaceRecognizer.mlmodelc"}


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundle_manifest(bundle):
    if bundle.is_symlink() or not bundle.is_dir():
        raise ValueError(f"Missing locally built model directory: {bundle.name}")
    hashes = {}
    for path in sorted(bundle.rglob("*")):
        if path.is_symlink():
            raise ValueError("A compiled model may not contain symbolic links")
        if path.is_dir():
            continue
        name = path.relative_to(bundle).as_posix()
        if not path.is_file() or not all(c.isascii() and (c.isalnum() or c in "._-/") for c in name):
            raise ValueError("Unexpected file in the compiled model")
        hashes[name] = file_digest(path)
    if not {"model.mil", "coremldata.bin", "weights/weight.bin"} <= hashes.keys():
        raise ValueError(f"Incomplete compiled model: {bundle.name}")
    return hashes


def fingerprint(hashes):
    digest = hashlib.sha256()
    for name, value in sorted(hashes.items()):
        digest.update(name.encode() + b"\0" + value.encode() + b"\n")
    return digest.hexdigest()


def stage_worker(workspace, role, worker, declaration, frontend):
    dst = workspace / role
    dst.mkdir()
    pins = workspace / f"{role}ModelPins.swift"
    pins.write_text(declaration + "\n")
    binary = dst / f"{role}-coreml"
    subprocess.run(["xcrun", "swiftc", "-parse-as-library", "-O", "-target", "arm64-apple-macos14.4",
                    str(SOURCE / role / worker), str(pins), "-o", str(binary)], check=True)
    subprocess.run(["codesign", "--verify", "--strict", str(binary)], check=True)
    binary.chmod(0o700)
    for name in frontend:
        shutil.copyfile(SOURCE / role / name, dst / name)
        (dst / name).chmod(0o600)


def swift_dictionary(values):
    return "[" + ", ".join(f'"{key}": "{value}"' for key, value in sorted(values.items())) + "]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path,
                        help="Private runtime directory containing face/models and smart/SmartImage.mlmodelc")
    args = parser.parse_args()
    os.umask(0o077)
    runtime = args.runtime.resolve(strict=True)
    face_dir = runtime / "face/models"
    recorded = json.loads((face_dir / "manifest.json").read_text())
    face = {}
    for role, name in FACE_BUNDLES.items():
        hashes = bundle_manifest(face_dir / name)
        if hashes != recorded.get(name):
            raise ValueError(f"Bundle differs from the local model build: {name}")
        face[role] = fingerprint(hashes)
    smart = bundle_manifest(runtime / "smart/SmartImage.mlmodelc")
    # Pin actual local artifacts in the executable. Inference never trusts a writable manifest.
    with TemporaryDirectory(dir=runtime, prefix=".swift-build-") as tmp:
        workspace = Path(tmp)
        stage_worker(workspace, "face", "FaceWorker.swift",
                     "let localBundlePins = " + swift_dictionary(face), ("serve_faces.py", "metadata-live.json"))
        stage_worker(workspace, "smart", "SmartWorker.swift",
                     "let localModelFiles = " + swift_dictionary(smart), ("serve.py", "lazy_worker.py"))
        for role in ("face", "smart"):
            for file in (workspace / role).iterdir():
                os.replace(file, runtime / role / file.name)


if __name__ == "__main__":
    main()
