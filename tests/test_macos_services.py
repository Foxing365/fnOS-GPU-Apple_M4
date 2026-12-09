"""Check migration compatibility with historical launchd plists, entirely in memory."""

import importlib.util
import io
from pathlib import Path
import plistlib
import sys
from types import SimpleNamespace
from unittest import TestCase, mock

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "macos-services.py"
spec = importlib.util.spec_from_file_location("macos_services", SCRIPT)
services = importlib.util.module_from_spec(spec)
spec.loader.exec_module(services)

ROOT = "/example/runtime"
PYTHON = "/example/bin/python3"
BIND, PEER = "192.0.2.10", "192.0.2.11"


def render(role, idle=180):
    account = SimpleNamespace(pw_dir="/example/home", pw_name="service-user", pw_gid=42)
    out = io.BytesIO()
    argv = [str(SCRIPT), "render", role, "--runtime-dir", ROOT, "--python", PYTHON,
            "--bind", BIND, "--peer", PEER, "--idle-seconds", str(idle)]
    with mock.patch.object(sys, "argv", argv), mock.patch.object(sys, "stdout", SimpleNamespace(buffer=out)), \
         mock.patch.object(services.os, "getuid", return_value=501), \
         mock.patch.object(services.pwd, "getpwuid", return_value=account), \
         mock.patch.object(services.grp, "getgrgid", return_value=SimpleNamespace(gr_name="service-group")):
        services.main()
    return plistlib.loads(out.getvalue())


def previous_job(role, expected):
    # Original face listener required its data directory. Smart defaulted to its script directory.
    script, port = ("face/serve_faces.py", "17329") if role == "face" else ("smart/serve.py", "17330")
    args = [PYTHON, "-ESB", f"{ROOT}/{script}", "--bind", BIND, "--peer", PEER, "--port", port]
    if role == "face":
        args += ["--data-directory", ROOT]
    return {**expected, "ProgramArguments": args}


class TestSystemServiceCompatibility(TestCase):
    def test_omitted_defaults_match_public_render(self):
        for role in ("face", "smart"):
            with self.subTest(role=role):
                expected = render(role)
                old = previous_job(role, expected)
                self.assertTrue(services.equivalent_job(old, expected, role))
                self.assertFalse(services.equivalent_job(old, render(role, idle=90), role))

    def test_different_settings_do_not_match(self):
        for role in ("face", "smart"):
            expected = render(role)
            args = expected["ProgramArguments"]
            for flag, value in (("--data-directory", "/example/other"), ("--idle-seconds", "90")):
                with self.subTest(role=role, flag=flag):
                    changed = args.copy()
                    changed[changed.index(flag) + 1] = value
                    self.assertFalse(services.equivalent_job({**expected, "ProgramArguments": changed}, expected, role))
            for change in ({"UserName": "another-user"}, {"ProgramArguments": args + ["--unexpected"]}):
                with self.subTest(role=role, field=next(iter(change))):
                    self.assertFalse(services.equivalent_job({**expected, **change}, expected, role))

    def test_face_never_omits_its_required_data_directory(self):
        expected = render("face")
        old = previous_job("face", expected)
        old["ProgramArguments"] = old["ProgramArguments"][:-2]
        self.assertFalse(services.equivalent_job(old, expected, "face"))
