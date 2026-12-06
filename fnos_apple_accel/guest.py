import argparse
from hashlib import file_digest, sha256
import json
from os import PathLike
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import numpy as np

from .wire import CONTENT_TYPE, MAX_BYTES, decode, encode


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        raise HTTPError(request.full_url, code, "Inference redirects are disabled", headers, fp)


class RemoteInference:
    def __init__(self, endpoint: str, token: str):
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
        self.endpoint = endpoint.rstrip("/")
        self.authorization = f"Bearer {token}"
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(self, path, body=None, content_type=None):
        headers = {"Authorization": self.authorization}
        if body is not None:
            headers["Content-Type"] = CONTENT_TYPE
        request = Request(self.endpoint + path, data=body, headers=headers)
        with self.opener.open(request, timeout=15) as response:
            if response.headers.get("Content-Type") != content_type:
                raise ValueError("Unexpected inference response content type.")
            payload = response.read(MAX_BYTES + 1)
        if len(payload) > MAX_BYTES:
            raise ValueError("Inference response exceeds maximum size.")
        return payload

    def health(self):
        return json.loads(self.request("/v1/health", content_type="application/json"))

    def model(self, model_key):
        return json.loads(self.request("/v1/model/" + model_key, content_type="application/json"))

    def run(self, model_key, feed):
        payload = self.request("/v1/infer/" + model_key, encode(feed), CONTENT_TYPE)
        return decode(payload)


def install_session_bridge(onnxruntime, remote: RemoteInference, model_keys: set[str]) -> None:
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
            if self.remote_key is None:
                super().__init__(path_or_bytes, *args, **kwargs)
            else:
                self.remote_model = remote.model(key)

        def get_inputs(self):
            if self.remote_key is None:
                return super().get_inputs()
            return [SimpleNamespace(**value) for value in self.remote_model["inputs"]]

        def get_outputs(self):
            if self.remote_key is None:
                return super().get_outputs()
            return [SimpleNamespace(**value) for value in self.remote_model["outputs"]]

        def get_providers(self):
            if self.remote_key is None:
                return super().get_providers()
            return self.remote_model["providers"].copy()

        def set_providers(self, providers=None, provider_options=None):
            if self.remote_key is None:
                return super().set_providers(providers, provider_options)
            if provider_options:
                raise ValueError("Configure remote provider options on the Mac.")

        def run(self, output_names, input_feed, run_options=None):
            if self.remote_key is None:
                return super().run(output_names, input_feed, run_options)
            if run_options is not None:
                raise ValueError("The inference bridge does not support custom RunOptions.")
            arrays = remote.run(self.remote_key, input_feed)
            names = output_names or [output.name for output in self.get_outputs()]
            return [arrays[name].copy() for name in names]

    onnxruntime.InferenceSession = RemoteSession
    onnxruntime.capi.onnxruntime_inference_collection.InferenceSession = RemoteSession


def main():
    parser = argparse.ArgumentParser(description="Probe the Mac inference host using a synthetic tensor.")
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--model-key")
    parser.add_argument("--shape", type=lambda value: tuple(map(int, value.split(","))))
    parser.add_argument("--input-name", default="input.1")
    args = parser.parse_args()
    if bool(args.model_key) != bool(args.shape):
        parser.error("--model-key and --shape must be given together.")
    remote = RemoteInference(args.endpoint, args.token_file.read_text().strip())
    print(json.dumps(remote.health()))
    if args.model_key:
        tensor = np.random.default_rng(0).normal(0, 0.5, args.shape).astype(np.float32)
        outputs = remote.run(args.model_key, {args.input_name: tensor})
        print(json.dumps({name: list(array.shape) for name, array in outputs.items()}))


if __name__ == "__main__":
    main()
