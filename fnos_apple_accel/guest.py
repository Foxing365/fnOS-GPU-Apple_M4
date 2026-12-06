import argparse
from hashlib import file_digest, sha256
from http.client import IncompleteRead
import json
from os import PathLike
from pathlib import Path
import ssl
import sys
from threading import Lock
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener

from .wire import CONTENT_TYPE, MAX_BYTES, decode, encode


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        raise HTTPError(request.full_url, code, "Inference redirects are disabled", headers, fp)


class RemoteInference:
    def __init__(self, endpoint: str, token: str, on_unavailable=None, *, ca_file: Path | None = None):
        parsed = urlsplit(endpoint)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.path.strip("/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Expected the URL of an inference host without a path or credentials.")
        if ca_file is not None and parsed.scheme != "https":
            raise ValueError("A configured inference CA requires an HTTPS endpoint.")
        self.endpoint = endpoint.rstrip("/")
        self.authorization = f"Bearer {token}"
        handlers = [ProxyHandler({}), NoRedirect()]
        if parsed.scheme == "https":
            tls = ssl.create_default_context(cafile=ca_file)
            tls.minimum_version = ssl.TLSVersion.TLSv1_2
            handlers.append(HTTPSHandler(context=tls))
        self.opener = build_opener(*handlers)
        self.on_unavailable = on_unavailable

    def request(self, path, body=None, content_type=None, *, timeout=15, inference=False):
        headers = {"Authorization": self.authorization}
        if body is not None:
            headers["Content-Type"] = CONTENT_TYPE
        request = Request(self.endpoint + path, data=body, headers=headers)
        try:
            with self.opener.open(request, timeout=timeout) as response:
                if response.headers.get("Content-Type") != content_type:
                    raise ValueError("Unexpected inference response content type.")
                payload = response.read(MAX_BYTES + 1)
        except HTTPError as error:
            if inference and error.code in {502, 503, 504}:
                self._record_outage()
            raise
        except (URLError, ConnectionError, TimeoutError, IncompleteRead):
            if inference:
                self._record_outage()
            raise
        if len(payload) > MAX_BYTES:
            raise ValueError("Inference response exceeds maximum size.")
        return payload

    def _record_outage(self):
        if self.on_unavailable is not None:
            try:
                self.on_unavailable()
            except OSError as error:
                print(f"Could not record inference outage ({type(error).__name__})", file=sys.stderr)

    def health(self):
        return json.loads(self.request("/v1/health", content_type="application/json", timeout=2))

    def model(self, model_key):
        return json.loads(self.request("/v1/model/" + model_key, content_type="application/json", inference=True))

    def run(self, model_key, feed):
        payload = self.request("/v1/infer/" + model_key, encode(feed), CONTENT_TYPE, inference=True)
        return decode(payload)


def install_session_bridge(
    onnxruntime, remote: RemoteInference, model_keys: set[str], selection_file: Path | None = None
) -> None:
    """Adapt selected ONNX sessions inside a single laboratory worker process."""
    original = onnxruntime.InferenceSession

    class RemoteSession(original):
        def __init__(self, path_or_bytes, *args, **kwargs):
            if isinstance(path_or_bytes, (str, PathLike)):
                with Path(path_or_bytes).open("rb") as model:
                    key = file_digest(model, "sha256").hexdigest()
            else:
                key = sha256(path_or_bytes).hexdigest()
            self.remote_key = key if key in model_keys else None
            self.remote_model = None
            self.local_session_args = (path_or_bytes, args, kwargs)
            self.initialization_lock = Lock()
            if self._use_remote():
                self._metadata()
            else:
                self._ensure_local()

        def _use_remote(self):
            return self.remote_key is not None and (selection_file is None or selection_file.is_file())

        def _ensure_local(self):
            with self.initialization_lock:
                if self.local_session_args is not None:
                    path_or_bytes, args, kwargs = self.local_session_args
                    super().__init__(path_or_bytes, *args, **kwargs)
                    self.local_session_args = None

        def _metadata(self):
            with self.initialization_lock:
                if self.remote_model is None:
                    self.remote_model = remote.model(self.remote_key)
                return self.remote_model

        def get_inputs(self):
            if self._use_remote():
                return [SimpleNamespace(**value) for value in self._metadata()["inputs"]]
            self._ensure_local()
            return super().get_inputs()

        def get_outputs(self):
            if self._use_remote():
                return [SimpleNamespace(**value) for value in self._metadata()["outputs"]]
            self._ensure_local()
            return super().get_outputs()

        def get_providers(self):
            if self._use_remote():
                return self._metadata()["providers"].copy()
            self._ensure_local()
            return super().get_providers()

        def set_providers(self, providers=None, provider_options=None):
            if not self._use_remote():
                self._ensure_local()
                return super().set_providers(providers, provider_options)
            if provider_options:
                raise ValueError("Configure remote provider options on the Mac.")

        def run(self, output_names, input_feed, run_options=None):
            if not self._use_remote():
                self._ensure_local()
                return super().run(output_names, input_feed, run_options)
            if run_options is not None:
                raise ValueError("The inference bridge does not support custom RunOptions.")
            arrays = remote.run(self.remote_key, input_feed)
            names = output_names or [output["name"] for output in self._metadata()["outputs"]]
            return [arrays[name].copy() for name in names]

    onnxruntime.InferenceSession = RemoteSession
    onnxruntime.capi.onnxruntime_inference_collection.InferenceSession = RemoteSession


def main():
    parser = argparse.ArgumentParser(description="Probe the Mac inference host using a synthetic tensor.")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--ca-file", type=Path)
    parser.add_argument("--model-key")
    parser.add_argument("--shape", type=lambda value: tuple(map(int, value.split(","))))
    parser.add_argument("--input-name", default="input.1")
    args = parser.parse_args()
    if bool(args.model_key) != bool(args.shape):
        parser.error("--model-key and --shape must be given together.")
    remote = RemoteInference(args.endpoint, args.token_file.read_text().strip(), ca_file=args.ca_file)
    print(json.dumps(remote.health()))
    if args.model_key:
        import numpy as np

        tensor = np.random.default_rng(0).normal(0, 0.5, args.shape).astype(np.float32)
        outputs = remote.run(args.model_key, {args.input_name: tensor})
        print(json.dumps({name: list(array.shape) for name, array in outputs.items()}))


if __name__ == "__main__":
    main()
