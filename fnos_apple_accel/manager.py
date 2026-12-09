"""Experimental adapter at the fnOS Photos-to-ai_manager Unix socket boundary."""

import argparse
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import signal
import socket
from socketserver import ThreadingUnixStreamServer
import sys
from threading import Event, Lock, Thread

APPLE_ID = "apple-coreml"
GPUS = "/v1/setting/gpus"
DETAIL = "/v1/setting/detail"
SET_GPU = "/v1/setting/set-gpu"
VALIDATE_GPU = "/v1/setting/validate-gpu"
GPU_ROUTES = {GPUS, DETAIL, SET_GPU, VALIDATE_GPU}
MAX_BODY = 1024 * 1024
CONNECT_TIMEOUT = 8
AI_RESPONSE_TIMEOUT = 300
HOP_HEADERS = {
    "connection", "content-length", "keep-alive", "proxy-authenticate",
    "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade",
}


class HardwareAdapter:
    def __init__(self, remote, keys, selection_file, unsupported_code, unsupported_message):
        self.remote = remote
        self.keys = keys
        self.selection_file = selection_file
        self.unsupported_code = unsupported_code
        self.unsupported_message = unsupported_message
        self.lock = Lock()

    def available_device(self):
        try:
            host = self.remote.health()
        except (OSError, HTTPException, ValueError):
            return None
        if not isinstance(host, dict):
            return None
        name = host.get("device")
        models = host.get("models")
        if (
            isinstance(name, str)
            and name.startswith("Apple M")
            and host.get("compute_units") in {"CPUAndGPU", "ALL"}
            and isinstance(models, list)
            and all(isinstance(model, str) for model in models)
            and self.keys <= set(models)
        ):
            return {"id": APPLE_ID, "name": name}
        return None

    def apply(self, method, path, request, response):
        code = response.get("code")
        data = response.get("data")
        with self.lock:
            if method == "GET" and code == 0 and isinstance(data, dict):
                if path == GPUS and "list" in data and isinstance(data["list"], (list, type(None))):
                    device = self.available_device()
                    if device is not None:
                        return {**response, "data": {**data, "list": [*(data["list"] or []), device]}}
                if (
                    path == DETAIL
                    and "gpuId" in data
                    and self.selection_file.is_file()
                    and self.available_device() is not None
                ):
                    return {**response, "data": {**data, "gpuId": APPLE_ID}}
            if method not in {"POST", "PUT", "PATCH"} or path not in {SET_GPU, VALIDATE_GPU}:
                return response
            gpu_id = request.get("gpuId")
            if gpu_id == APPLE_ID:
                # Only the device rejection observed after the stock signature and
                # authorization checks is eligible. Other failures pass through.
                if (
                    self.unsupported_code is None
                    or code != self.unsupported_code
                    or response.get("msg") != self.unsupported_message
                    or self.available_device() is None
                ):
                    return response
                if path == SET_GPU:
                    self.selection_file.touch(mode=0o600, exist_ok=True)
                return {**response, "code": 0, "msg": "", "data": None}
            if path == SET_GPU and isinstance(gpu_id, str) and code == 0:
                self.selection_file.unlink(missing_ok=True)
            return response


class UnixHTTPConnection(HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=CONNECT_TIMEOUT)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)
        self.sock.settimeout(AI_RESPONSE_TIMEOUT)


class ManagerSocket(ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, address, upstream, adapter=None):
        self.upstream = upstream
        self.adapter = adapter
        super().__init__(str(address), ManagerHandler)


class ManagerHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def do_GET(self):
        self.relay()

    def do_POST(self):
        self.relay()

    do_PUT = do_POST
    do_PATCH = do_POST
    do_DELETE = do_POST

    def relay(self):
        try:
            body = self.read_body()
        except (ValueError, OSError):
            self.send_error(400, "Invalid request body")
            return
        headers = {key: value for key, value in self.headers.items() if key.lower() not in HOP_HEADERS}
        upstream = UnixHTTPConnection(self.server.upstream)
        try:
            upstream.request(self.command, self.path, body=body, headers=headers)
            response = upstream.getresponse()
            payload = response.read(MAX_BODY + 1)
        except TimeoutError:
            self.send_error(504, "Upstream ai_manager timed out")
            return
        except (OSError, HTTPException):
            self.send_error(502, "Upstream ai_manager unavailable")
            return
        finally:
            upstream.close()
        if len(payload) > MAX_BODY:
            self.send_error(502, "Upstream response too large")
            return

        if self.path.startswith(("/v1/setting/", "/v1/install/")):
            if response.status == 200:
                payload = self.on_hardware_response(body, payload)
            else:
                print(self.command, self.path.split("?")[0], f"upstream_http={response.status}", file=sys.stderr)
        self.send_response_only(response.status, response.reason)
        for key, value in response.getheaders():
            if key.lower() not in HOP_HEADERS:
                self.send_header(key, value)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        self.wfile.write(payload)

    def read_body(self):
        encoding = self.headers.get("Transfer-Encoding", "").lower()
        lengths = self.headers.get_all("Content-Length", [])
        if not encoding:
            if len(lengths) > 1:
                raise ValueError("Duplicate Content-Length.")
            length = int(lengths[0]) if lengths else 0
            if not 0 <= length <= MAX_BODY:
                raise ValueError("Invalid Content-Length.")
            body = self.rfile.read(length) if length else None
            if length and len(body) != length:
                raise ValueError("Truncated body.")
            return body
        if encoding != "chunked" or lengths:
            raise ValueError("Unsupported transfer encoding.")
        payload = bytearray()
        while True:
            line = self.rfile.readline(256)
            if not line.endswith(b"\r\n"):
                raise ValueError("Invalid chunk header.")
            size = int(line.split(b";", 1)[0], 16)
            if not 0 <= size <= MAX_BODY - len(payload):
                raise ValueError("Chunked request too large.")
            if size == 0:
                if self.rfile.readline(256) != b"\r\n":
                    raise ValueError("Chunked trailers are unsupported.")
                return bytes(payload)
            chunk = self.rfile.read(size)
            if len(chunk) != size or self.rfile.read(2) != b"\r\n":
                raise ValueError("Truncated chunk.")
            payload.extend(chunk)

    def on_hardware_response(self, body, payload):
        try:
            data = json.loads(payload)
            request = json.loads(body) if body else {}
        except (ValueError, UnicodeError):
            return payload
        if not isinstance(data, dict) or not isinstance(request, dict):
            return payload
        print(
            self.command, self.path.split("?")[0], f"upstream_code={data.get('code')}",
            file=sys.stderr, flush=True,
        )
        if self.server.adapter is None or self.path not in GPU_ROUTES:
            return payload
        updated = self.server.adapter.apply(self.command, self.path, request, data)
        return payload if updated is data else json.dumps(updated, ensure_ascii=False).encode()

    def log_message(self, _format, *_args):
        # Do not log signatures, request bodies, or setting response values.
        return


def main():
    parser = argparse.ArgumentParser(description="Observe or extend a lab ai_manager socket.")
    parser.add_argument("--listen", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--endpoint")
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--ca-file", type=Path)
    parser.add_argument("--model-key", action="append")
    parser.add_argument("--selection-file", type=Path)
    parser.add_argument("--verified-unsupported-code", type=int)
    parser.add_argument("--verified-unsupported-message")
    parser.add_argument("--recovery-directory", type=Path)
    parser.add_argument("--resume-command", type=Path)
    args = parser.parse_args()
    if args.recovery_directory or args.resume_command:
        if not args.endpoint or not args.recovery_directory or not args.resume_command:
            parser.error("Recovery requires device discovery, a state directory, and a resume command.")
        if (
            not args.recovery_directory.is_dir()
            or not args.resume_command.is_absolute()
            or not args.resume_command.is_file()
            or not os.access(args.resume_command, os.X_OK)
        ):
            parser.error("Recovery requires an existing state directory and an absolute executable.")
    adapter = None
    if args.endpoint:
        from .guest import RemoteInference

        if not all([args.token_file, args.model_key, args.selection_file]):
            parser.error("Device discovery requires model keys, a token, and a selection path.")
        if (args.verified_unsupported_code is None) != (args.verified_unsupported_message is None):
            parser.error("A verified device rejection needs both the code and message.")
        if args.verified_unsupported_code in {0, 5000} or args.verified_unsupported_message == "invalid sign":
            parser.error("Success and signature errors cannot be treated as unsupported hardware.")
        remote = RemoteInference(
            args.endpoint, args.token_file.read_text().strip(), ca_file=args.ca_file,
        )
        adapter = HardwareAdapter(
            remote, set(args.model_key), args.selection_file,
            args.verified_unsupported_code, args.verified_unsupported_message,
        )

    os.umask(0o077)
    with ManagerSocket(args.listen, args.upstream, adapter) as server:
        inode = args.listen.stat()
        stopped = Event()

        def terminate(_signum, _frame):
            raise KeyboardInterrupt()

        previous_handler = signal.signal(signal.SIGTERM, terminate)
        try:
            if args.recovery_directory:
                from .recovery import PendingFaces, reschedule_faces

                Thread(
                    target=reschedule_faces,
                    args=(
                        PendingFaces(args.recovery_directory), args.selection_file,
                        adapter.available_device, args.resume_command, stopped,
                    ),
                    daemon=True,
                ).start()
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stopped.set()
            signal.signal(signal.SIGTERM, previous_handler)
            try:
                current = args.listen.stat()
            except FileNotFoundError:
                pass
            else:
                if (current.st_dev, current.st_ino) == (inode.st_dev, inode.st_ino):
                    args.listen.unlink()


if __name__ == "__main__":
    main()
