from hashlib import sha256
from ipaddress import IPv4Address
import json
from pathlib import Path
import shutil
import ssl
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from urllib.error import HTTPError, URLError

import numpy as np

from fnos_apple_accel.guest import RemoteInference, install_session_bridge
from fnos_apple_accel.host import InferenceServer, prepare_scratch
from fnos_apple_accel.wire import HEADER_LENGTH, decode, encode


class TestWire(TestCase):
    def test_round_trip_handles_strided_arrays(self):
        expected = np.arange(20, dtype=np.float32).reshape(4, 5)[:, ::2]
        received = decode(encode({"x": expected}))
        np.testing.assert_array_equal(received["x"], expected)

    def test_rejects_claimed_array_larger_than_payload(self):
        header = json.dumps([["x", "<f4", [16_000_000, 16_000_000]]]).encode()
        with self.assertRaisesRegex(ValueError, "truncated"):
            decode(HEADER_LENGTH.pack(len(header)) + header + b"\x00")

    def test_only_previous_runtime_directories_are_cleaned(self):
        with TemporaryDirectory() as temp:
            private = Path(temp)
            address = IPv4Address("127.0.0.1")
            scratch = prepare_scratch(private, address, 17329)
            stale = scratch / "session-old"
            stale.mkdir()
            (stale / "model.onnx").touch()
            other = private / "other"
            other.mkdir()
            symlink = scratch / "session-link"
            symlink.symlink_to(other)
            prepare_scratch(private, address, 17329)
            self.assertFalse(stale.exists())
            self.assertTrue(other.is_dir())
            self.assertTrue(symlink.is_symlink())


class TestTLS(TestCase):
    @skipUnless(shutil.which("openssl"), "openssl creates the test certificate")
    def test_pinned_tls_and_inference_authentication(self):
        with TemporaryDirectory() as directory:
            cert = Path(directory) / "test.crt"
            key = Path(directory) / "test.key"
            subprocess.run(
                ["openssl", "req", "-new", "-newkey", "rsa:2048", "-x509", "-nodes", "-days", "1",
                 "-subj", "/CN=Test inference", "-addext", "subjectAltName=IP:127.0.0.1",
                 "-keyout", str(key), "-out", str(cert)],
                check=True, capture_output=True,
            )
            tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            tls.load_cert_chain(cert, key)
            with InferenceServer(("127.0.0.1", 0), "test-token", "127.0.0.1", {}, "CPUAndGPU", tls) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    endpoint = f"https://127.0.0.1:{server.server_port}"
                    with self.assertRaises(URLError):
                        RemoteInference(endpoint, "test-token").health()
                    with self.assertRaises(HTTPError) as bad_token:
                        RemoteInference(endpoint, "incorrect", ca_file=cert).health()
                    self.assertEqual(bad_token.exception.code, 403)
                    remote = RemoteInference(endpoint, "test-token", ca_file=cert)
                    self.assertEqual(remote.health()["compute_units"], "CPUAndGPU")
                    with self.assertRaises(ValueError):
                        RemoteInference(endpoint.replace("https:", "http:"), "test-token", ca_file=cert)
                finally:
                    server.shutdown()
                    thread.join(2)


class TestBridge(TestCase):
    def setUp(self):
        class Model:
            def get_inputs(self):
                return [SimpleNamespace(name="x", shape=[2], type="tensor(float)")]

            def get_outputs(self):
                return [SimpleNamespace(name="y", shape=[2], type="tensor(float)")]

            def get_providers(self):
                return ["CoreMLExecutionProvider"]

            def run(self, output_names, inputs):
                return [inputs["x"] * 2]

        self.model_bytes = b"test-model"
        self.key = sha256(self.model_bytes).hexdigest()
        self.token = "1234567890abcdef" * 4
        self.server = InferenceServer(
            ("127.0.0.1", 0), self.token, "127.0.0.1", {self.key: Model()}, "CPUAndGPU"
        )
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join, 2)
        self.addCleanup(self.server.shutdown)
        self.endpoint = f"http://127.0.0.1:{self.server.server_port}"

    def test_enforces_token_and_model_allowlist(self):
        with self.assertRaises(HTTPError) as wrong_token:
            RemoteInference(self.endpoint, "incorrect").health()
        self.assertEqual(wrong_token.exception.code, 403)
        remote = RemoteInference(self.endpoint, self.token)
        with self.assertRaises(HTTPError) as unknown_model:
            remote.model("0" * 64)
        self.assertEqual(unknown_model.exception.code, 404)

    def test_allowlisted_model_runs_remotely_without_loading_cpu_session(self):
        class OriginalSession:
            def __init__(self, _):
                self.local = True

        ort = SimpleNamespace(
            InferenceSession=OriginalSession,
            capi=SimpleNamespace(onnxruntime_inference_collection=SimpleNamespace()),
        )
        remote = RemoteInference(self.endpoint, self.token)
        install_session_bridge(ort, remote, {self.key})
        with TemporaryDirectory() as temp:
            path = Path(temp) / "test.onnx"
            path.write_bytes(self.model_bytes)
            session = ort.InferenceSession(path)
            self.assertFalse(hasattr(session, "local"))
            self.assertEqual(session.get_inputs()[0].name, "x")
            np.testing.assert_array_equal(
                session.run(None, {"x": np.array([1, 3], dtype=np.float32)})[0], [2, 6]
            )
            self.assertTrue(ort.InferenceSession(b"other-model").local)
