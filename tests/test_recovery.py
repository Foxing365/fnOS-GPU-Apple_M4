from http.client import RemoteDisconnected
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np

from fnos_apple_accel.guest import RemoteInference
from fnos_apple_accel.recovery import PendingFaces, reschedule_faces


class TestFaceRecovery(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.pending = PendingFaces(self.root)

    def test_only_transient_worker_requests_mark_pending(self):
        remote = RemoteInference("http://127.0.0.1:7329", "token", self.pending.mark)
        with patch.object(remote.opener, "open", side_effect=RemoteDisconnected):
            with self.assertRaises(RemoteDisconnected):
                remote.health()
            self.assertIsNone(self.pending.ticket())
            with self.assertRaises(RemoteDisconnected):
                remote.run("key", {"x": np.zeros(1, dtype=np.float32)})
        pending = self.pending.ticket()
        self.assertIsNotNone(pending)
        unauthorized = HTTPError(remote.endpoint, 403, "Forbidden", {}, None)
        with patch.object(remote.opener, "open", side_effect=unauthorized):
            with self.assertRaises(HTTPError):
                remote.model("key")
        self.assertEqual(pending, self.pending.ticket())

    def test_acknowledging_a_previous_scan_does_not_lose_a_new_failure(self):
        self.pending.mark()
        first = self.pending.ticket()
        self.pending.mark()
        second = self.pending.ticket()
        self.pending.acknowledge(first)
        self.assertEqual(second, self.pending.ticket())
        self.pending.acknowledge(second)
        self.assertIsNone(self.pending.ticket())

    def test_resume_waits_for_readiness_and_retries_a_failed_trigger(self):
        class StopAfterCycles:
            cycles = 0

            def wait(self, seconds):
                if seconds == 5:
                    self.cycles += 1
                return self.cycles > 5

            def is_set(self):
                return False

        class Device:
            attempts = []

            def __call__(self):
                self.attempts.append(True)
                return None if len(self.attempts) == 1 else "Apple M4"

        self.pending.mark()
        selection = self.root / "selected"
        selection.touch()
        command = self.root / "resume"
        device = Device()
        with patch("fnos_apple_accel.recovery.subprocess.run", side_effect=[
            CalledProcessError(1, str(command)), None,
        ]) as trigger:
            reschedule_faces(self.pending, selection, device, command, StopAfterCycles())
        self.assertEqual(len(device.attempts), 5)
        self.assertEqual(trigger.call_count, 2)
        self.assertIsNone(self.pending.ticket())
