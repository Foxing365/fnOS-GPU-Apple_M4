"""Transport policy for the optional fnOS Photos image encoder."""
from http.client import IncompleteRead
import sys
from time import monotonic
from urllib.error import URLError

from fnos_apple_accel.guest import RemoteInference


class SmartRemoteInference(RemoteInference):
    def request(self, path, body=None, content_type=None, *, timeout=15, inference=False):
        if body is not None and path.startswith("/v1/infer/"):
            timeout = 180
        return super().request(path, body, content_type, timeout=timeout, inference=inference)


def install_smart_fallback(onnxruntime):
    """Use the stock local session during a remote outage; retry after 45 seconds."""
    transport_errors = (URLError, TimeoutError, ConnectionError, IncompleteRead)

    class SmartPhotoSession(onnxruntime.InferenceSession):
        def __init__(self, *args, **kwargs):
            self._retry_at = 0
            try:
                super().__init__(*args, **kwargs)
            except transport_errors as error:
                self._back_off(error)
                self._ensure_local()

        def _use_remote(self):
            return monotonic() >= self._retry_at and super()._use_remote()

        def _back_off(self, error):
            self._retry_at = monotonic() + 45
            print(f"Smart Photos using native CPU for 45 seconds ({type(error).__name__}).",
                  file=sys.stderr, flush=True)

        def _with_fallback(self, method, *args):
            try:
                return method(*args)
            except transport_errors as error:
                self._back_off(error)
                return method(*args)

        def run(self, output_names, input_feed, run_options=None):
            return self._with_fallback(super().run, output_names, input_feed, run_options)

        def get_inputs(self):
            return self._with_fallback(super().get_inputs)

        def get_outputs(self):
            return self._with_fallback(super().get_outputs)

        def get_providers(self):
            return self._with_fallback(super().get_providers)

    onnxruntime.InferenceSession = SmartPhotoSession
    onnxruntime.capi.onnxruntime_inference_collection.InferenceSession = SmartPhotoSession
