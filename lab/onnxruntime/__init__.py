"""PYTHONPATH overlay for a disposable fnOS worker, with no installed-file edits."""

from importlib.machinery import PathFinder
import os
from pathlib import Path
import sys


def load_installed_onnxruntime():
    overlay_root = Path(__file__).resolve().parents[1]
    real_path = [entry for entry in sys.path if Path(entry).resolve() != overlay_root]
    spec = PathFinder.find_spec(__name__, real_path)
    if spec is None or spec.loader is None:
        raise ImportError("Add the worker's original ONNX Runtime to PYTHONPATH after the overlay.")
    module = sys.modules[__name__]
    module.__file__ = spec.origin
    module.__spec__ = spec
    module.__path__ = spec.submodule_search_locations
    spec.loader.exec_module(module)


load_installed_onnxruntime()

from fnos_apple_accel.guest import RemoteInference, install_session_bridge

if "FNOS_APPLE_ENDPOINT" in os.environ:
    token = Path(os.environ["FNOS_APPLE_TOKEN_FILE"]).read_text().strip()
    keys = set(os.environ["FNOS_APPLE_MODEL_KEYS"].split(","))
    selection_path = os.environ.get("FNOS_APPLE_SELECTION_FILE")
    install_session_bridge(
        sys.modules[__name__],
        RemoteInference(os.environ["FNOS_APPLE_ENDPOINT"], token),
        keys,
        Path(selection_path) if selection_path else None,
    )
