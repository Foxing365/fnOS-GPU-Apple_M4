"""Remember failed Mac inference and wake the lab's native Photos scheduler."""

from contextlib import contextmanager
import fcntl
import os
import subprocess
import sys
import time


class PendingFaces:
    def __init__(self, directory):
        self.pending = directory / "pending"
        self.lock = directory / "lock"

    @contextmanager
    def _locked(self):
        with self.lock.open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def ticket(self):
        try:
            return self.pending.stat().st_mtime_ns
        except FileNotFoundError:
            return None

    def mark(self):
        with self._locked():
            latest = max(time.time_ns(), (self.ticket() or 0) + 1)
            self.pending.touch(mode=0o600, exist_ok=True)
            os.utime(self.pending, ns=(latest, latest))

    def acknowledge(self, ticket):
        with self._locked():
            if self.ticket() == ticket:
                self.pending.unlink()


def reschedule_faces(pending, selection_file, available_device, command, stopped):
    ready = False
    while not stopped.wait(5):
        ticket = pending.ticket()
        if ticket is None or not selection_file.is_file() or available_device() is None:
            ready = False
            continue
        if not ready:
            ready = True
            continue
        if not selection_file.is_file() or stopped.is_set():
            continue
        try:
            subprocess.run([str(command)], check=True, timeout=170)
        except (OSError, subprocess.SubprocessError) as error:
            print(f"Photos recovery trigger failed ({type(error).__name__})", file=sys.stderr, flush=True)
            stopped.wait(30)
        else:
            pending.acknowledge(ticket)
            print("Mac inference recovered; native Photos rescan confirmed", file=sys.stderr, flush=True)
        ready = False
