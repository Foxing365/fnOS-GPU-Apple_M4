"""Experimental adapter at the fnOS Photos-to-ai_manager Unix socket boundary."""

import argparse
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import socket
from socketserver import ThreadingUnixStreamServer
import sys
from threading import Lock

from .guest import RemoteInference

APPLE_ID = "apple-coreml"
GPUS = "/v1/setting/gpus"
DETAIL = "/v1/setting/detail"
SET_GPU = "/v1/setting/set-gpu"
VALIDATE_GPU = "/v1/setting/validate-gpu"
GPU_ROUTES = {GPUS, DETAIL, SET_GPU, VALIDATE_GPU}
MAX_BODY = 1024 * 1024
HOP_HEADERS = {
    "connection", "content-length", "keep-alive", "proxy-authenticate",
    "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade",
}


class HardwareAdapter:
    def __init__(self, remote, keys, selection_file, unsupported_code):
        self.remote = remote
        self.keys = keys
        self.selection_file = selection_file
        self.unsupported_code = unsupported_code
        self.lock = Lock()

    def available_device(self):
        try:
            host = self.remote.health()
        except (OSError, ValueError):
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
                if path == DETAIL and "gpuId" in data and self.selection_file.is_file():
                    return {**response, "data": {**data, "gpuId": APPLE_ID}}
            if method != "POST" or path not in {SET_GPU, VALIDATE_GPU}:
                return response
            gpu_id = request.get("gpuId")
            if gpu_id == APPLE_ID:
                # Only the device rejection observed after the stock signature and
                # authorization checks is eligible. Other failures pass through.
                if code != self.unsupported_code or self.available_device() is None:
                    return response
                if path == SET_GPU:
                    self.selection_file.touch(mode=0o600, exist_ok=True)
                return {**response, "code": 0, "msg": "", "data": None}
            if path == SET_GPU and isinstance(gpu_id, str) and code == 0:
                self.selection_file.unlink(missing_ok=True)
            return response


class UnixHTTPConnection(HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=8)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


class ManagerSocket(ThreadingUnixStreamServer):
    def __init__(self, address, upstream, adapter=None):
        self.upstream = upstream
        self.adapter = adapter
        super().__init__(str(address), ManagerHandler)


class ManagerHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def do_GET(self):
        self.relay()

    def do_POST(self):
        self.relay()

    def relay(self):
        if self.headers.get("Transfer-Encoding"):
            self.send_error(501, "Chunked requests are not supported by the lab relay")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= MAX_BODY:
                raise ValueError()
        except ValueError:
            self.send_error(400, "Invalid request size")
            return

        body = self.rfile.read(length) if length else None
        if length and len(body) != length:
            self.send_error(400, "Incomplete request")
            return
        headers = {key: value for key, value in self.headers.items() if key.lower() not in HOP_HEADERS}
        upstream = UnixHTTPConnection(self.server.upstream)
        try:
            upstream.request(self.command, self.path, body=body, headers=headers)
            response = upstream.getresponse()
            payload = response.read(MAX_BODY + 1)
        except (OSError, HTTPException):
            self.send_error(502, "Upstream ai_manager unavailable")
            return
        finally:
            upstream.close()
        if len(payload) > MAX_BODY:
            self.send_error(502, "Upstream response too large")
            return

        if response.status == 200 and self.path in GPU_ROUTES:
            payload = self.on_hardware_response(body, payload)
        self.send_response_only(response.status, response.reason)
        for key, value in response.getheaders():
            if key.lower() not in HOP_HEADERS:
                self.send_header(key, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def on_hardware_response(self, body, payload):
        try:
            data = json.loads(payload)
            request = json.loads(body) if body else {}
        except (ValueError, UnicodeError):
            return payload
        if not isinstance(data, dict) or not isinstance(request, dict):
            return payload
        print(
            self.command, self.path, f"upstream_code={data.get('code')}",
            file=sys.stderr, flush=True,
        )
        if self.server.adapter is None:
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
    parser.add_argument("--model-key", action="append")
    parser.add_argument("--selection-file", type=Path)
    parser.add_argument("--verified-unsupported-code", type=int)
    args = parser.parse_args()
    adapter = None
    if args.endpoint:
        if not all([args.token_file, args.model_key, args.selection_file, args.verified_unsupported_code]):
            parser.error("Adapter mode requires model keys, a token, selection path and verified rejection code.")
        if not 20800 <= args.verified_unsupported_code <= 20899:
            parser.error("Expected a verified device rejection from the ai_manager hardware error range.")
        remote = RemoteInference(args.endpoint, args.token_file.read_text().strip())
        adapter = HardwareAdapter(remote, set(args.model_key), args.selection_file, args.verified_unsupported_code)

    os.umask(0o077)
    with ManagerSocket(args.listen, args.upstream, adapter) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            args.listen.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
