"""A single, disposable Smart Recognition model process behind a bounded local socket."""
from __future__ import annotations

import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
from threading import Lock
from time import monotonic

MODEL_KEY = "73a177536d297a3e3767ee1cd55f4ab9045bd0c2a4ac9a584fb77eaf3b7e1988"
INPUT_SHAPE = (1, 3, 224, 224)
OUTPUT_SHAPE = (1, 768)
# Includes the existing tensor codec's maximum 8 KiB metadata and its length field.
MAX_INPUT = 4 * math.prod(INPUT_SHAPE) + 8196
MAX_OUTPUT = 4 * math.prod(OUTPUT_SHAPE) + 8196
CALL_TIMEOUT = 170.0
_U32 = struct.Struct("!I")


def _set_deadline(channel, deadline):
    if deadline is not None:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Smart model worker exceeded its request deadline")
        channel.settimeout(remaining)


def _read_exact(channel, length, deadline=None):
    out = bytearray(length)
    view = memoryview(out)
    while view:
        _set_deadline(channel, deadline)
        received = channel.recv_into(view)
        if not received:
            raise EOFError("Smart model worker channel closed")
        view = view[received:]
    return bytes(out)


def _read_frame(channel, limit, deadline=None):
    size, = _U32.unpack(_read_exact(channel, _U32.size, deadline))
    if not 0 < size <= limit:
        raise ValueError("Unexpected internal tensor frame size")
    return _read_exact(channel, size, deadline)


def _send_frame(channel, body, deadline=None):
    _set_deadline(channel, deadline)
    channel.sendall(_U32.pack(len(body)) + body)


class ModelWorker:
    def __init__(self, directory: Path, idle_seconds: float):
        if idle_seconds <= 0 or not math.isfinite(idle_seconds):
            raise ValueError("idle_seconds must be finite and positive")
        self._directory = Path(directory).resolve()
        self._idle_seconds = idle_seconds
        self._transaction = Lock()
        self._lifecycle = Lock()
        self._process = None
        self._channel = None
        self._closed = False
        self._last_used = monotonic()
        self._stop_started = None

    def _stop_locked(self, wait):
        if self._channel is not None:
            try:
                self._channel.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._channel.close()
            self._channel = None

        process = self._process
        if process is None:
            return
        if process.poll() is None:
            if self._stop_started is None:
                self._stop_started = monotonic()
                process.terminate()
            elif monotonic() - self._stop_started >= 2.0:
                process.kill()
        if wait:
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2.0)
        if process.poll() is not None:
            self._process = None
            self._stop_started = None

    def _channel_for_call(self):
        with self._lifecycle:
            if self._closed:
                raise RuntimeError("Smart model controller is closed")
            if self._channel is not None and self._process.poll() is None:
                return self._channel.dup()
            self._stop_locked(wait=True)
            parent, child = socket.socketpair()
            try:
                executable = Path(__file__).with_name("smart-coreml")
                args = [str(self._directory), str(child.fileno()), str(os.getpid())]
                print("Starting Swift Core ML smart image worker", file=sys.stderr, flush=True)
                self._process = subprocess.Popen(
                    [str(executable), *args],
                    stdin=subprocess.DEVNULL, pass_fds=(child.fileno(),),
                )
            except BaseException:
                parent.close()
                raise
            finally:
                child.close()
            self._channel = parent
            return parent.dup()

    def infer(self, message: bytes) -> bytes:
        if not isinstance(message, bytes) or not 0 < len(message) <= MAX_INPUT:
            raise ValueError("Unexpected smart image tensor size")
        deadline = monotonic() + CALL_TIMEOUT
        if not self._transaction.acquire(timeout=CALL_TIMEOUT):
            raise TimeoutError("Smart model worker is busy")
        try:
            if monotonic() >= deadline:
                raise TimeoutError("Smart model request expired in queue")
            channel = self._channel_for_call()
            try:
                # A concurrent close() shuts down the same socket without reusing the
                # descriptor while this thread is blocked inside the system poll.
                with channel:
                    _send_frame(channel, message, deadline)
                    output = _read_frame(channel, MAX_OUTPUT, deadline)
            except (OSError, EOFError, ValueError) as exc:
                with self._lifecycle:
                    self._stop_locked(wait=False)
                if isinstance(exc, TimeoutError):
                    raise TimeoutError("Smart model request timed out") from exc
                raise RuntimeError("Smart model request failed") from exc
            self._last_used = monotonic()
            return output
        finally:
            self._transaction.release()

    def reap_idle(self):
        if not self._transaction.acquire(blocking=False):
            return
        try:
            if self._lifecycle.acquire(blocking=False):
                try:
                    if self._process is not None and (
                        self._channel is None or self._process.poll() is not None
                        or monotonic() - self._last_used >= self._idle_seconds
                    ):
                        self._stop_locked(wait=False)
                finally:
                    self._lifecycle.release()
        finally:
            self._transaction.release()

    def close(self):
        # Closing the channel also wakes a caller blocked on a slow or stalled inference.
        with self._lifecycle:
            self._closed = True
            self._stop_locked(wait=True)
