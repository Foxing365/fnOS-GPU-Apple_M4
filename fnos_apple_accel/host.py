import argparse
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, HTTPServer
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import ssl
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import onnxruntime as ort
from onnxruntime.capi import onnxruntime_pybind11_state as ort_errors

from .runtime import COMPUTE_UNITS, create_session, model_digest, specialize_input
from .wire import CONTENT_TYPE, MAX_BYTES, decode, encode


class InferenceServer(HTTPServer):
    def __init__(self, bind, token, peer, models, compute_units, tls=None):
        self.token = f"Bearer {token}".encode()
        self.peer = peer
        self.models = models
        self.compute_units = compute_units
        self.device_name = apple_device_name()
        self.tls = tls
        super().__init__(bind, InferenceHandler)

    def get_request(self):
        connection, address = super().get_request()
        if self.tls is not None:
            try:
                if not self.verify_request(connection, address):
                    raise ConnectionAbortedError("Unexpected inference peer.")
                connection.settimeout(3)
                connection = self.tls.wrap_socket(connection, server_side=True)
            except OSError:
                connection.close()
                raise
        connection.settimeout(15)
        return connection, address

    def verify_request(self, request, client_address):
        return client_address[0] == self.peer


class InferenceHandler(BaseHTTPRequestHandler):
    def allowed(self):
        supplied = self.headers.get("Authorization", "").encode()
        if self.client_address[0] != self.server.peer or not compare_digest(supplied, self.server.token):
            self.send_error(403)
            return False
        return True

    def reply(self, payload, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if not self.allowed():
            return
        model_prefix = "/v1/model/"
        key = self.path.removeprefix(model_prefix)
        if self.path == "/v1/health":
            response = {
                "device": self.server.device_name,
                "compute_units": self.server.compute_units,
                "models": list(self.server.models),
            }
        elif self.path.startswith(model_prefix) and key in self.server.models:
            session = self.server.models[key]
            response = {"providers": session.get_providers()}
            for name, nodes in (("inputs", session.get_inputs()), ("outputs", session.get_outputs())):
                response[name] = [
                    {"name": node.name, "shape": node.shape, "type": node.type} for node in nodes
                ]
        else:
            self.send_error(404)
            return
        self.reply(json.dumps(response).encode(), "application/json")

    def do_POST(self):
        if not self.allowed():
            return
        prefix = "/v1/infer/"
        key = self.path.removeprefix(prefix)
        if not self.path.startswith(prefix) or key not in self.server.models:
            self.send_error(404)
            return
        if self.headers.get("Content-Type") != CONTENT_TYPE:
            self.send_error(415)
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if not 0 < content_length <= MAX_BYTES:
                raise ValueError("Invalid Content-Length.")
            message = self.rfile.read(content_length)
            if len(message) != content_length:
                raise ValueError("Truncated request.")
            inputs = decode(message)
        except (ValueError, OSError):
            self.send_error(400, "Invalid tensor request")
            return
        session = self.server.models[key]
        started = perf_counter()
        try:
            outputs = session.run(None, inputs)
            names = [output.name for output in session.get_outputs()]
            payload = encode(dict(zip(names, outputs, strict=True)))
        except (ValueError, RuntimeError, ort_errors.InvalidArgument, ort_errors.RuntimeException):
            self.send_error(422, "Inference failed")
            return
        self.log_message("Inference (%s): %.1f ms", key[:12], (perf_counter() - started) * 1000)
        self.reply(payload, CONTENT_TYPE)

    def log_request(self, code="-", size="-"):
        self.log_message("%s %s", self.command, code)


def apple_device_name():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    return subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()


def prepare_scratch(root: Path, address: IPv4Address, port: int) -> Path:
    scratch = root / f"{address}-{port}"
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    metadata = scratch.lstat()
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or metadata.st_uid != os.getuid()
        or metadata.st_mode & 0o077
    ):
        raise ValueError("The inference scratch directory must be private and owned by this user.")
    for entry in scratch.glob("session-*"):
        if stat.S_ISDIR(entry.lstat().st_mode):
            shutil.rmtree(entry)
    return scratch


def terminate(_signum, _frame):
    raise KeyboardInterrupt()


def main():
    parser = argparse.ArgumentParser(description="Serve allowlisted ONNX models with macOS Core ML.")
    parser.add_argument("--model", action="append", nargs=2, required=True, metavar=("ONNX", "SHAPE"),
                        help="Use a comma-delimited static shape, or '-' for the original graph.")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--bind", type=IPv4Address, default=IPv4Address("127.0.0.1"))
    parser.add_argument("--peer", type=IPv4Address, default=IPv4Address("127.0.0.1"))
    parser.add_argument("--port", type=int, default=7329)
    parser.add_argument("--compute-units", choices=COMPUTE_UNITS, default="CPUAndGPU")
    parser.add_argument("--compute-plan", action="store_true")
    parser.add_argument("--scratch-directory", type=Path)
    parser.add_argument("--tls-cert", type=Path)
    parser.add_argument("--tls-key", type=Path)
    args = parser.parse_args()
    if not args.bind.is_loopback and (
        not args.bind.is_private or args.bind.is_unspecified or not args.peer.is_private
        or args.peer.is_unspecified or args.peer.is_loopback
    ):
        parser.error("Use a specific private bind address and a private client IP for lab testing.")
    token = args.token_file.read_text().strip()
    if len(token) < 32 or not token.isascii() or not token.isalnum():
        parser.error("The token must have at least 32 ASCII letters or digits.")
    if bool(args.tls_cert) != bool(args.tls_key):
        parser.error("TLS requires both a server certificate and a private key.")
    tls = None
    if args.tls_cert:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        tls.load_cert_chain(args.tls_cert, args.tls_key)
    if args.compute_plan:
        ort.set_default_logger_severity(1)

    models = {}
    previous_handler = signal.signal(signal.SIGTERM, terminate)
    try:
        with InferenceServer(
            (str(args.bind), args.port), token, str(args.peer), models, args.compute_units, tls,
        ) as server:
            scratch = (
                prepare_scratch(args.scratch_directory, args.bind, server.server_port)
                if args.scratch_directory is not None
                else None
            )
            with TemporaryDirectory(prefix="session-", dir=scratch) as temp:
                for number, (filename, shape) in enumerate(args.model):
                    origin = Path(filename)
                    key = model_digest(origin)
                    path = origin
                    if shape != "-":
                        path = Path(temp) / f"model-{number}.onnx"
                        specialize_input(origin, tuple(map(int, shape.split(","))), path)
                    models[key] = create_session(path, args.compute_units, compute_plan=args.compute_plan)
                    print(f"Loaded {origin.name} ({key[:12]})", file=sys.stderr, flush=True)
                scheme = "https" if tls else "http"
                print(f"Listening on {scheme}://{args.bind}:{server.server_port}", file=sys.stderr, flush=True)
                server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


if __name__ == "__main__":
    main()
