"""Private HTTPS endpoint for two on-demand Swift/Core ML face workers."""
from __future__ import annotations

import argparse
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
import json
from math import prod
import os
from pathlib import Path
import signal
import socket
import ssl
import struct
import subprocess
import sys
from threading import Lock
from time import monotonic

# Tensor-v1 protocol used by the fnOS client.
CONTENT_TYPE = "application/vnd.fnos-apple-accel.tensor-v1"
HEADER_LENGTH = struct.Struct("!I")
MAX_BYTES = 16 * 1024 * 1024
MAX_HEADER = 8 * 1024

INSTALL = Path(__file__).resolve().parent
ROLES = {
    "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91": ("det", "FaceDetector"),
    "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43": ("rec", "FaceRecognizer"),
}
DEADLINE = 22


def read_exact(sock, size, deadline):
    buf = bytearray(size)
    view = memoryview(buf)
    while view:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Inference timed out")
        sock.settimeout(remaining)
        used = sock.recv_into(view)
        if not used:
            raise EOFError("Inference worker disconnected")
        view = view[used:]
    return buf


class FaceWorker:
    def __init__(self, role, data, idle_seconds, metadata):
        self.role, self.data = role, data
        self.idle_seconds = idle_seconds
        self.metadata = metadata
        self.input = metadata["inputs"][0]
        self.image_bytes = 4 * prod(self.input["shape"])
        self.output_bytes = 4 * sum(prod(node["shape"]) for node in metadata["outputs"])
        self.lock = Lock()
        self.last_result = 0.0
        self.unavailable_until = 0.0
        self.process = self.channel = None
        self.closed = False

    def _stop(self):
        if self.channel:
            self.channel.close()
            self.channel = None
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None

    def _start(self):
        self._stop()
        parent, child = socket.socketpair()
        try:
            self.process = subprocess.Popen(
                [str(INSTALL / "face-coreml"), str(self.data), self.role,
                 str(child.fileno()), str(os.getpid())],
                pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL,
            )
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.channel = parent
        print(f"Started Swift {self.role} worker pid={self.process.pid}", flush=True)

    def infer(self, frame):
        deadline = monotonic() + DEADLINE
        if not self.lock.acquire(timeout=DEADLINE):
            raise TimeoutError("Worker is busy")
        try:
            if self.closed or monotonic() >= deadline:
                raise TimeoutError("Request expired")
            if self.channel is None or self.process.poll() is not None:
                self._start()
            try:
                self.channel.settimeout(max(0.01, deadline - monotonic()))
                self.channel.sendall(HEADER_LENGTH.pack(len(frame)))
                self.channel.sendall(frame)
                size, = HEADER_LENGTH.unpack(read_exact(self.channel, HEADER_LENGTH.size, deadline))
                if not self.output_bytes + 4 < size <= self.output_bytes + 4 + MAX_HEADER:
                    raise ValueError("Unexpected worker output size")
                result = read_exact(self.channel, size, deadline)
            except (OSError, ValueError, EOFError):
                self.unavailable_until = monotonic() + 5
                self._stop()
                raise
            self.last_result = monotonic()
            self.unavailable_until = 0.0
            return result
        finally:
            self.lock.release()

    def reap(self):
        if not self.lock.acquire(blocking=False):
            return
        try:
            if self.process is None:
                return
            if self.process.poll() is not None:
                self._stop()
            elif monotonic() - self.last_result >= self.idle_seconds:
                # Keep the HTTPS accept loop responsive while the OS reaps GPU resources.
                if self.channel is not None:
                    self.channel.close()
                    self.channel = None
                    self.process.terminate()
                    print(f"Releasing idle {self.role} model", flush=True)
                elif monotonic() - self.last_result >= self.idle_seconds + 2:
                    self.process.kill()
        finally:
            self.lock.release()

    def close(self):
        with self.lock:
            self.closed = True
            self._stop()


class FaceServer(ThreadingHTTPServer):
    def get_request(self):
        connection, address = super().get_request()
        try:
            if address[0] != self.peer:
                raise ConnectionAbortedError("Unexpected client")
            connection.settimeout(3)
            connection = self.tls.wrap_socket(connection, server_side=True)
        except OSError:
            connection.close()
            raise
        connection.settimeout(15)
        return connection, address

    def service_actions(self):
        for worker in self.workers.values():
            worker.reap()


class FaceHandler(BaseHTTPRequestHandler):
    def allowed(self):
        values = self.headers.get_all("Authorization", [])
        if len(values) == 1 and hmac.compare_digest(values[0].encode(), self.server.token):
            return True
        self.send_error(403)
        return False

    def reply(self, payload, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if not self.allowed():
            return
        if self.path == "/v1/health":
            if any(w.unavailable_until > monotonic() for w in self.server.workers.values()):
                self.send_error(503, "Model worker unavailable")
                return
            data = {"device": self.server.device, "compute_units": "CPUAndGPU",
                    "models": list(self.server.workers)}
        else:
            key = self.path.removeprefix("/v1/model/")
            if self.path == key or key not in self.server.workers:
                self.send_error(404)
                return
            data = self.server.workers[key].metadata
        self.reply(json.dumps(data).encode(), "application/json")

    def read_input(self, worker):
        sizes = self.headers.get_all("Content-Length", [])
        if len(sizes) != 1 or self.headers.get("Transfer-Encoding"):
            raise ValueError("A single Content-Length is required")
        size = int(sizes[0])
        header_size = size - worker.image_bytes - HEADER_LENGTH.size
        if not 0 < header_size <= MAX_HEADER or size > MAX_BYTES:
            raise ValueError("Invalid image size")
        frame = self.rfile.read(size)
        if len(frame) != size or HEADER_LENGTH.unpack_from(frame)[0] != header_size:
            raise ValueError("Truncated or invalid tensor frame")
        descriptor = json.loads(frame[HEADER_LENGTH.size:HEADER_LENGTH.size + header_size])
        if (descriptor != [[worker.input["name"], "<f4", worker.input["shape"]]]
                or any(type(dim) is not int for dim in descriptor[0][2])):
            raise ValueError("Invalid input descriptor")
        return frame

    def do_POST(self):
        if not self.allowed():
            return
        key = self.path.removeprefix("/v1/infer/")
        if self.path == key or key not in self.server.workers:
            self.send_error(404)
            return
        if self.headers.get("Content-Type") != CONTENT_TYPE:
            self.send_error(415)
            return
        worker = self.server.workers[key]
        try:
            frame = self.read_input(worker)
        except (ValueError, OSError, RecursionError):
            self.send_error(400, "Invalid tensor request")
            return
        start = monotonic()
        try:
            result = worker.infer(frame)
        except (OSError, EOFError, ValueError) as error:
            self.log_message("Unavailable %s worker (%s)", worker.role, type(error).__name__)
            self.send_error(503, "Model worker unavailable")
            return
        self.log_message("Inference (%s): %.1f ms", key[:12], 1000 * (monotonic() - start))
        self.reply(result, CONTENT_TYPE)

    def log_request(self, code="-", size="-"):
        self.log_message("%s %s", self.command, code)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", type=IPv4Address, required=True)
    parser.add_argument("--peer", type=IPv4Address, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--data-directory", type=Path, required=True)
    parser.add_argument("--idle-seconds", type=int, default=180)
    args = parser.parse_args()
    if args.idle_seconds < 1 or any(not ip.is_private or ip.is_loopback or ip.is_unspecified
                                   for ip in (args.bind, args.peer)):
        parser.error("Specific private addresses and a positive idle window are required")
    os.umask(0o077)
    data = args.data_directory.resolve(strict=True)
    token = (data / "token").read_text().strip()
    if len(token) < 32 or not token.isascii() or not token.isalnum():
        raise ValueError("Invalid bridge token")
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    tls.load_cert_chain(data / "tls/host.crt", data / "tls/host.key")
    meta = json.loads((INSTALL / "metadata-live.json").read_text())
    if set(meta) != ROLES.keys() or not os.access(INSTALL / "face-coreml", os.X_OK):
        raise ValueError("Incomplete face installation")
    workers = {}
    for key, (role, bundle) in ROLES.items():
        with (data / f"{role}.onnx").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != key:
                raise ValueError("Unexpected face model")
        if not (INSTALL / "models" / (bundle + ".mlmodelc") / "model.mil").is_file():
            raise ValueError("Compiled model missing")
        workers[key] = FaceWorker(role, data, args.idle_seconds, meta[key])
    with FaceServer((str(args.bind), args.port), FaceHandler) as server:
        server.peer = str(args.peer)
        server.tls = tls
        server.token = ("Bearer " + token).encode()
        server.workers = workers
        server.device = subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        def stop(_signum, _frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        print(f"Listening for face inference; idle window {args.idle_seconds}s", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            for worker in workers.values():
                worker.close()


if __name__ == "__main__":
    main()
