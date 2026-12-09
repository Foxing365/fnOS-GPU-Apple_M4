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
    recovery_directory = os.environ.get("FNOS_APPLE_RECOVERY_DIRECTORY")
    ca_file = os.environ.get("FNOS_APPLE_CA_FILE")
    on_unavailable = None
    if recovery_directory:
        from fnos_apple_accel.recovery import PendingFaces

        on_unavailable = PendingFaces(Path(recovery_directory)).mark
    smart = os.environ.get("FNOS_APPLE_SMART_WORKER") == "1"
    transport = RemoteInference
    if smart:
        from smart_bridge import SmartRemoteInference, install_smart_fallback
        transport = SmartRemoteInference
    install_session_bridge(
        sys.modules[__name__],
        transport(
            os.environ["FNOS_APPLE_ENDPOINT"], token, on_unavailable,
            ca_file=Path(ca_file) if ca_file else None,
        ),
        keys,
        Path(selection_path) if selection_path else None,
    )
    if smart:
        install_smart_fallback(sys.modules[__name__])
