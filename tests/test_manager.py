from hashlib import sha256
from hmac import compare_digest, digest
from http.client import IncompleteRead
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
from socketserver import UnixStreamServer
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from fnos_apple_accel.guest import install_session_bridge
from fnos_apple_accel.manager import (
    APPLE_ID, DETAIL, GPUS, SET_GPU, VALIDATE_GPU,
    HardwareAdapter, ManagerSocket, UnixHTTPConnection,
)

KEY = sha256(b"fixture model").hexdigest()
UNSUPPORTED = 20818
SIGNING_KEY = b"fixture signature secret"
UNSUPPORTED_MESSAGE = "hardware is unavailable"


def signature(method, path, payload):
    return digest(SIGNING_KEY, method.encode() + b" " + path.encode() + b" " + payload, "sha256").hex()


class TestRelayTimeout(TestCase):
    def test_connection_and_ai_response_have_separate_timeouts(self):
        with patch("fnos_apple_accel.manager.socket.socket") as make_socket:
            conn = UnixHTTPConnection("/fixture.sock")
            conn.connect()
            timeouts = [c.args[0] for c in make_socket.return_value.settimeout.call_args_list]
            self.assertEqual(timeouts, [8, 300])


class SignedManagerFixture(BaseHTTPRequestHandler):
    def reply(self):
        payload = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        expected = signature(self.command, self.path, payload)
        body = {"code": 0, "msg": "", "data": None}
        if not compare_digest(self.headers.get("X-Fixture-Signature", ""), expected):
            body.update(code=5000, msg="invalid sign")
        elif self.path == GPUS:
            body["data"] = {"list": []}
        elif self.path == DETAIL:
            body["data"] = {"gpuId": ""}
        elif self.path in {SET_GPU, VALIDATE_GPU} and json.loads(payload)["gpuId"]:
            body.update(code=UNSUPPORTED, msg=UNSUPPORTED_MESSAGE)
        result = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(result)))
        self.end_headers()
        self.wfile.write(result)

    do_GET = reply
    do_POST = reply
    do_PUT = reply

    def log_message(self, _format, *_args):
        return


class CoreMLFixture:
    ready = True

    def health(self):
        return {"device": "Apple M4", "compute_units": "CPUAndGPU", "models": [KEY] if self.ready else []}

    def model(self, model_key):
        return {
            "inputs": [{"name": "x", "type": "tensor(float)", "shape": [1]}],
            "outputs": [{"name": "y", "type": "tensor(float)", "shape": [1]}],
            "providers": ["CoreMLExecutionProvider"],
        }

    def run(self, model_key, feed):
        return {"y": feed["x"] + 1}


class TestManagerAdapter(TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory(prefix="fnos-manager-", dir="/tmp")
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.upstream_path = root / "manager.sock"
        self.relay_path = root / "relay.sock"
        self.state = root / "selected"
        self.remote = CoreMLFixture()
        fixture = UnixStreamServer(str(self.upstream_path), SignedManagerFixture)
        adapter = HardwareAdapter(self.remote, {KEY}, self.state, UNSUPPORTED, UNSUPPORTED_MESSAGE)
        self.adapter = adapter
        relay = ManagerSocket(self.relay_path, self.upstream_path, adapter)
        for server in (fixture, relay):
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.server_close)
            self.addCleanup(thread.join, 2)
            self.addCleanup(server.shutdown)

    def request(self, method, path, data=None, signed=True):
        raw = json.dumps(data).encode() if data is not None else b""
        headers = {}
        if signed:
            headers["X-Fixture-Signature"] = signature(method, path, raw)
        conn = UnixHTTPConnection(self.relay_path)
        try:
            conn.request(method, path, body=raw, headers=headers)
            return json.loads(conn.getresponse().read())
        finally:
            conn.close()

    def test_bad_signature_is_not_translated_or_persisted(self):
        self.assertEqual(self.request("GET", GPUS, signed=False)["code"], 5000)
        self.assertEqual(self.request("POST", SET_GPU, {"gpuId": APPLE_ID}, signed=False)["code"], 5000)
        self.assertFalse(self.state.exists())

    def test_matching_code_with_an_unverified_message_does_not_select(self):
        self.adapter.unsupported_message = "Different error"
        self.assertEqual(self.request("POST", SET_GPU, {"gpuId": APPLE_ID})["code"], UNSUPPORTED)
        self.assertFalse(self.state.exists())

    def test_host_disconnect_during_health_keeps_device_unavailable(self):
        with patch.object(self.remote, "health", side_effect=IncompleteRead(b"{")):
            self.assertEqual(self.request("GET", GPUS)["data"]["list"], [])

    def test_mutation_body_keeps_its_signature_when_forwarded_from_chunks(self):
        raw = b'{"gpuId":"apple-coreml"}'
        headers = {
            "Transfer-Encoding": "chunked",
            "X-Fixture-Signature": signature("PUT", SET_GPU, raw),
        }
        conn = UnixHTTPConnection(self.relay_path)
        try:
            conn.request("PUT", SET_GPU, body=[raw[:10], raw[10:]], headers=headers, encode_chunked=True)
            self.assertEqual(json.loads(conn.getresponse().read())["code"], 0)
        finally:
            conn.close()
        self.assertTrue(self.state.is_file())

    def test_device_requires_host_and_models_and_can_be_deselected(self):
        self.remote.ready = False
        self.assertEqual(self.request("GET", GPUS)["data"]["list"], [])
        self.assertEqual(self.request("POST", SET_GPU, {"gpuId": APPLE_ID})["code"], UNSUPPORTED)
        self.remote.ready = True
        self.assertEqual(self.request("GET", GPUS)["data"]["list"], [{"id": APPLE_ID, "name": "Apple M4"}])
        self.assertEqual(self.request("POST", VALIDATE_GPU, {"gpuId": APPLE_ID})["code"], 0)
        self.assertFalse(self.state.exists())
        self.assertEqual(self.request("POST", SET_GPU, {"gpuId": APPLE_ID})["code"], 0)
        self.assertEqual(self.request("GET", DETAIL)["data"]["gpuId"], APPLE_ID)
        self.remote.ready = False
        self.assertEqual(self.request("GET", DETAIL)["data"]["gpuId"], "")
        self.assertEqual(self.request("GET", GPUS)["data"]["list"], [])
        self.assertTrue(self.state.is_file())
        self.remote.ready = True
        self.assertEqual(self.request("GET", DETAIL)["data"]["gpuId"], APPLE_ID)
        self.assertEqual(self.request("POST", SET_GPU, {"gpuId": ""})["code"], 0)
        self.assertFalse(self.state.exists())

    def test_same_worker_changes_route_after_selection(self):
        from types import SimpleNamespace

        class LocalSession:
            def __init__(self, _model):
                pass

            def get_providers(self):
                return ["CPUExecutionProvider"]

            def run(self, _outputs, feed, _options=None):
                return [feed["x"]]

        ort = SimpleNamespace(
            InferenceSession=LocalSession,
            capi=SimpleNamespace(onnxruntime_inference_collection=SimpleNamespace()),
        )
        install_session_bridge(ort, self.remote, {KEY}, self.state)
        session = ort.InferenceSession(b"fixture model")
        feed = {"x": np.array([3], dtype=np.float32)}
        self.assertEqual(session.get_providers(), ["CPUExecutionProvider"])
        self.assertEqual(session.run(None, feed)[0].tolist(), [3])
        self.assertEqual(self.request("POST", SET_GPU, {"gpuId": APPLE_ID})["code"], 0)
        self.assertEqual(session.get_providers(), ["CoreMLExecutionProvider"])
        self.assertEqual(session.run(None, feed)[0].tolist(), [4])
        self.assertEqual(self.request("POST", SET_GPU, {"gpuId": ""})["code"], 0)
        self.assertEqual(session.run(None, feed)[0].tolist(), [3])
