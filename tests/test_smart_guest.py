from hashlib import sha256
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from urllib.error import URLError

from fnos_apple_accel.guest import RemoteInference, install_session_bridge


source = Path(__file__).resolve().parents[1] / "deploy/smart/smart_bridge.py"
spec = importlib.util.spec_from_file_location("smart_bridge", source)
smart = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smart)


class TestSmartWorker(TestCase):
    def test_only_image_prediction_gets_cold_start_budget(self):
        transport = smart.SmartRemoteInference("https://localhost", "fixture")
        with patch.object(RemoteInference, "request", return_value=b"{}") as request:
            transport.health()
            self.assertEqual(request.call_args.kwargs["timeout"], 2)
            transport.model("abc")
            self.assertEqual(request.call_args.kwargs["timeout"], 15)
            transport.request("/v1/infer/abc", b"tensor", inference=True)
            self.assertEqual(request.call_args.kwargs["timeout"], 180)

    def test_mac_selection_outage_fallback_and_recovery(self):
        class NativeSession:
            def __init__(self, model):
                self.native_loaded = True

            def run(self, names, feed, options=None):
                return ["local"]

        class Remote:
            offline = False

            def model(self, key):
                if self.offline:
                    raise URLError("test outage")
                return {"outputs": [{"name": "feature"}]}

            def run(self, key, feed):
                if self.offline:
                    raise URLError("test outage")
                return {"feature": ["remote"]}

        modules = SimpleNamespace(
            InferenceSession=NativeSession,
            capi=SimpleNamespace(onnxruntime_inference_collection=SimpleNamespace()),
        )
        remote = Remote()
        with TemporaryDirectory() as temp, patch.object(smart, "monotonic", return_value=100) as now:
            selected = Path(temp) / "selected"
            selected.touch()
            key = sha256(b"smart").hexdigest()
            install_session_bridge(modules, remote, {key}, selected)
            smart.install_smart_fallback(modules)
            session = modules.InferenceSession(b"smart")
            self.assertFalse(hasattr(session, "native_loaded"))
            self.assertEqual(session.run(None, {}), [["remote"]])
            self.assertTrue(modules.InferenceSession(b"other").native_loaded)
            remote.offline = True
            self.assertEqual(session.run(None, {}), ["local"])
            cold_during_outage = modules.InferenceSession(b"smart")
            self.assertTrue(cold_during_outage.native_loaded)
            remote.offline = False
            now.return_value = 144
            self.assertEqual(session.run(None, {}), ["local"])
            now.return_value = 145
            self.assertEqual(session.run(None, {}), [["remote"]])
            self.assertEqual(cold_during_outage.run(None, {}), [["remote"]])
            selected.unlink()
            self.assertEqual(session.run(None, {}), ["local"])
