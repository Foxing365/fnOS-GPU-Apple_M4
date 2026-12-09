"""Private, on-demand image encoder for fnOS Smart Recognition."""

import argparse
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import signal
import ssl
import struct
import subprocess
import sys
from time import monotonic

# Tensor-v1 protocol used by the fnOS client.
CONTENT_TYPE = "application/vnd.fnos-apple-accel.tensor-v1"
HEADER_LENGTH = struct.Struct("!I")
MAX_HEADER = 8 * 1024
from lazy_worker import MODEL_KEY as MODEL, ModelWorker


INPUT_SHAPE = [1, 3, 224, 224]
IMAGE_BYTES = 3 * 224 * 224 * 4
METADATA = {
    "providers": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    "inputs": [{"name": "image", "shape": INPUT_SHAPE, "type": "tensor(float)"}],
    "outputs": [{"name": "image_features", "shape": [1, 768], "type": "tensor(float)"}],
}


class SmartServer(ThreadingHTTPServer):
    def get_request(self):
        connection, address = super().get_request()
        try:
            if address[0] != self.peer:
                raise ConnectionAbortedError("Unexpected client")
            connection.settimeout(3)
            tls_connection = self.context.wrap_socket(connection, server_side=True)
        except OSError:
            connection.close()
            raise
        tls_connection.settimeout(15)
        return tls_connection, address

    def service_actions(self):
        self.worker.reap_idle()


class SmartHandler(BaseHTTPRequestHandler):
    def allowed(self):
        headers = self.headers.get_all("Authorization", [])
        if len(headers) == 1 and hmac.compare_digest(headers[0].encode(), self.server.token):
            return True
        self.send_error(403)
        return False

    def reply(self, data, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.allowed():
            return
        if self.path == "/v1/health":
            if monotonic() < self.server.unavailable_until:
                self.send_error(503, "Model worker unavailable")
                return
            value = {"device": self.server.device, "compute_units": "CPUAndGPU", "models": [MODEL]}
        elif self.path == "/v1/model/" + MODEL:
            value = METADATA
        else:
            self.send_error(404)
            return
        self.reply(json.dumps(value).encode(), "application/json")

    def read_image(self):
        # Check the fixed model's wire descriptor without loading NumPy or the model.
        sizes = self.headers.get_all("Content-Length", [])
        if len(sizes) != 1 or self.headers.get("Transfer-Encoding"):
            raise ValueError("A single content length is required")
        size = int(sizes[0])
        header_size = size - IMAGE_BYTES - HEADER_LENGTH.size
        if not 0 < header_size <= MAX_HEADER:
            raise ValueError("Unexpected image size")
        frame = self.rfile.read(size)
        if len(frame) != size or HEADER_LENGTH.unpack_from(frame)[0] != header_size:
            raise ValueError("Invalid frame")
        descriptor = json.loads(frame[HEADER_LENGTH.size:HEADER_LENGTH.size + header_size])
        if (descriptor != [["image", "<f4", INPUT_SHAPE]]
                or any(type(dim) is not int for dim in descriptor[0][2])):
            raise ValueError("Expected a single float32 image")
        return frame

    def do_POST(self):
        if not self.allowed():
            return
        if self.path != "/v1/infer/" + MODEL:
            self.send_error(404)
            return
        if self.headers.get("Content-Type") != CONTENT_TYPE:
            self.send_error(415)
            return
        try:
            frame = self.read_image()
        except (ValueError, OSError, RecursionError):
            self.send_error(400, "Invalid tensor request")
            return
        start = monotonic()
        try:
            result = self.server.worker.infer(frame)
        except (OSError, RuntimeError, EOFError) as error:
            self.server.unavailable_until = monotonic() + 10
            self.log_message("Model worker failed (%s)", type(error).__name__)
            self.send_error(503, "Model worker unavailable")
            return
        self.server.unavailable_until = 0.0
        self.log_message("Inference (%s): %.1f ms", MODEL[:12], 1000 * (monotonic() - start))
        self.reply(result, CONTENT_TYPE)

    def log_request(self, code="-", size="-"):
        self.log_message("%s %s", self.command, code)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", type=ipaddress.IPv4Address, required=True)
    parser.add_argument("--peer", type=ipaddress.IPv4Address, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--idle-seconds", type=int, default=180)
    parser.add_argument("--data-directory", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.idle_seconds < 1 or any(not addr.is_private or addr.is_unspecified or addr.is_loopback
                                   for addr in (args.bind, args.peer)):
        parser.error("A positive idle window and two specific private LAN addresses are required")
    os.umask(0o077)
    directory = args.data_directory.resolve(strict=True)
    with (directory / "img2vec.onnx").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODEL:
            raise RuntimeError("Unexpected model version")
    token = (directory.parent / "token").read_text().strip()
    if len(token) < 32 or not token.isascii() or not token.isalnum():
        raise RuntimeError("Invalid bridge token")
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    tls.load_cert_chain(directory.parent / "tls/host.crt", directory.parent / "tls/host.key")
    device = subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    with SmartServer((str(args.bind), args.port), SmartHandler) as server:
        server.token = ("Bearer " + token).encode()
        server.peer = str(args.peer)
        server.context = tls
        server.device = device
        server.worker = ModelWorker(directory, args.idle_seconds)
        server.unavailable_until = 0.0
        def stop(_signum, _frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        print(f"Listening for smart inference; model idle limit {args.idle_seconds}s", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.worker.close()


if __name__ == "__main__":
    main()
