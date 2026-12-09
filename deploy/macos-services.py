#!/usr/bin/env python3
"""Manage the two macOS listeners as system launch daemons running as the invoking user.

Run with a trusted Python 3.11+ as the account that owns the prepared runtime:
  python3 -I deploy/macos-services.py check face --bind "$MAC_IP" --peer "$FNOS_IP"
  python3 -I deploy/macos-services.py render face --bind "$MAC_IP" --peer "$FNOS_IP"

To migrate, check both roles first, then for EACH role (face or smart):
  1. If a same-label LaunchAgent exists, run legacy-stop ROLE from its logged-in session.
     This retains the original plist with the suffix .before-system.
  2. Run install ROLE with the same arguments as check. Run one inference from fnOS.
  3. To roll back, run uninstall ROLE with the original install arguments, then
     legacy-restore ROLE in the owner's logged-in session. Check that the old
     listener answers a request. A failed install may be retried or rolled back.

Use --runtime-dir for a non-default runtime. Use --python for a stable, absolute
path to the trusted service interpreter. render writes a plist to stdout. check
validates the local runtime without installing, stopping, or starting services.
Install/uninstall request administrator authorization through the system sudo
prompt. Do not invoke this script under sudo. FileVault must unlock the volume
before system services and models on that volume become available.
"""
from __future__ import annotations

import argparse
import fcntl
import grp
import ipaddress
import os
from pathlib import Path
import plistlib
import pwd
import re
import ssl
import stat
import subprocess
import sys
import time

LABELS = {"face": "local.fnos-photo-apple-accel", "smart": "local.fnos-photo-apple-smart"}
PLISTS = Path("/Library/LaunchDaemons")
LOGS = Path("/Library/Logs/FnOSAppleAccel")
LAUNCHCTL = "/bin/launchctl"
SUDO = "/usr/bin/sudo"


def address(value):
    ip = ipaddress.IPv4Address(value)
    if not ip.is_private or ip.is_loopback or ip.is_unspecified:
        raise argparse.ArgumentTypeError("use a specific private LAN IPv4 address")
    return str(ip)


def make_job(args, account):
    role = args.role
    root = args.runtime_dir
    home = account.pw_dir
    listener = root / role / ("serve_faces.py" if role == "face" else "serve.py")
    data = root if role == "face" else root / "smart"
    program = [str(args.python), "-ESB", str(listener), "--bind", args.bind, "--peer", args.peer,
               "--port", str(args.port), "--data-directory", str(data), "--idle-seconds", str(args.idle_seconds)]
    log = str(LOGS / (role + ".log"))
    return {
        "Label": LABELS[role], "UserName": account.pw_name, "GroupName": grp.getgrgid(account.pw_gid).gr_name,
        "EnvironmentVariables": {"HOME": home}, "ProgramArguments": program,
        "WorkingDirectory": str(data), "RunAtLoad": True, "KeepAlive": True,
        "ThrottleInterval": 10 if role == "face" else 30, "Umask": 0o077,
        "StandardOutPath": log, "StandardErrorPath": log,
    }


def equivalent_job(installed, expected, role):
    if not isinstance(installed, dict) or not isinstance(installed.get("ProgramArguments"), list):
        return False
    wanted = expected["ProgramArguments"]
    if {**installed, "ProgramArguments": wanted} != expected:
        return False
    # Older published listeners omitted only their CLI defaults. Compare exact
    # argument sequences so extra flags, interpreters and security settings still fail.
    assert wanted[-4] == "--data-directory" and wanted[-2] == "--idle-seconds"
    stem, data, idle = wanted[:-4], wanted[-4:-2], wanted[-2:]
    data_choices = [data]
    if role == "smart" and Path(wanted[2]).parent == Path(data[1]):
        data_choices.append([])
    idle_choices = [idle, []] if idle[1] == "180" else [idle]
    return any(installed["ProgramArguments"] == stem + d + i for d in data_choices for i in idle_choices)


def check_tls(root, address):
    # A memory-only handshake verifies the private key, pinned CA, certificate
    # lifetime and LAN IP SAN, even before either listener has started.
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(root / "tls/host.crt", root / "tls/host.key", password=lambda: "")
    client = ssl.create_default_context(cafile=str(root / "tls/ca.crt"))
    client_in, client_out, server_in, server_out = (ssl.MemoryBIO() for _ in range(4))
    remote = client.wrap_bio(client_in, client_out, server_hostname=address)
    local = server.wrap_bio(server_in, server_out, server_side=True)
    finished = set()
    for _ in range(16):
        for conn, outgoing, incoming in ((remote, client_out, server_in), (local, server_out, client_in)):
            try:
                conn.do_handshake()
                finished.add(conn)
            except ssl.SSLWantReadError:
                pass
            if outgoing.pending:
                incoming.write(outgoing.read())
        if len(finished) == 2:
            return
    raise ValueError("the pinned TLS handshake did not complete")


def validate_runtime(args):
    root = args.runtime_dir
    role = args.role
    common = ("token", "tls/host.crt", "tls/host.key", "tls/ca.crt")
    face = ("det.onnx", "rec.onnx", "face/serve_faces.py", "face/face-coreml", "face/metadata-live.json",
            "face/models/FaceDetector.mlmodelc/model.mil", "face/models/FaceRecognizer.mlmodelc/model.mil")
    smart = ("smart/serve.py", "smart/lazy_worker.py", "smart/smart-coreml", "smart/img2vec.onnx",
             "smart/SmartImage.mlmodelc/model.mil")
    for name in (*common, *(face if role == "face" else smart)):
        p = root / name
        if not p.is_file() or not os.access(p, os.R_OK):
            raise ValueError(f"runtime file missing or unreadable: {name}")
    for name in ("token", "tls/host.key"):
        p = root / name
        if not stat.S_ISREG(p.lstat().st_mode) or p.stat().st_mode & 0o077:
            raise ValueError(f"{name} must be a private regular file (0600 or 0400)")
    token = (root / "token").read_text().strip()
    if len(token) < 32 or not token.isascii() or not token.isalnum():
        raise ValueError("invalid token format")
    check_tls(root, args.bind)
    executable = root / role / (role + "-coreml")
    if not os.access(executable, os.X_OK):
        raise ValueError(f"worker is not executable: {executable.name}")
    subprocess.run([str(args.python), "-ISB", "-c",
                    "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"], check=True)


def launch_state(target):
    out = subprocess.run([LAUNCHCTL, "print", target], capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else None


def legacy(action, account, label):
    gui = f"gui/{account.pw_uid}"
    target = f"{gui}/{label}"
    active = Path(account.pw_dir) / "Library/LaunchAgents" / (label + ".plist")
    saved = active.with_suffix(".plist.before-system")
    if launch_state(gui) is None:
        raise ValueError("log in to the service owner's GUI session to migrate or restore its LaunchAgent")
    if action == "legacy-stop":
        if saved.is_file() and not saved.is_symlink() and not os.path.lexists(active):
            if plistlib.loads(saved.read_bytes()).get("Label") == label:
                if launch_state(target) is not None:
                    subprocess.run([LAUNCHCTL, "bootout", target], check=True)
                print(f"Previous LaunchAgent saved to {saved}")
                return
        if saved.exists() or not active.is_file():
            raise ValueError("expected the original LaunchAgent plist and no existing .before-system backup")
        content = plistlib.loads(active.read_bytes())
        if active.is_symlink() or content.get("Label") != label:
            raise ValueError("unexpected LaunchAgent plist")
        # link() refuses to overwrite an unrelated backup; both names are on the same volume.
        os.link(active, saved)
        try:
            active.unlink()
            if launch_state(target) is not None:
                subprocess.run([LAUNCHCTL, "bootout", target], check=True)
        except BaseException:
            if not active.exists():
                os.link(saved, active)
            if active.samefile(saved):
                saved.unlink()
            raise
        print(f"Saved previous LaunchAgent to {saved}")
    else:
        if (PLISTS / (label + ".plist")).exists() or launch_state("system/" + label) is not None:
            raise ValueError("uninstall the system service before restoring the LaunchAgent")
        if not saved.is_file() or saved.is_symlink() or plistlib.loads(saved.read_bytes()).get("Label") != label:
            raise ValueError("missing or unexpected .before-system backup")
        # If bootstrap previously failed, retry with the already-restored original.
        if not active.exists():
            os.link(saved, active)
        elif not active.samefile(saved):
            raise ValueError("a different LaunchAgent plist already exists")
        if launch_state(target) is None:
            subprocess.run([LAUNCHCTL, "bootstrap", gui, str(active)], check=True)
        saved.unlink()
        print(f"Restored {target}")


def admin(*cmd, **kwargs):
    return subprocess.run([SUDO, "--", *map(str, cmd)], check=True, **kwargs)


def bootout_system(target):
    if launch_state(target) is None:
        return
    try:
        admin(LAUNCHCTL, "bootout", target)
    except subprocess.CalledProcessError:
        if launch_state(target) is not None:
            raise
    deadline = time.monotonic() + 15
    while launch_state(target) is not None:
        if time.monotonic() >= deadline:
            raise ValueError(f"{target} is still registered; its plist was retained. Retry uninstall.")
        time.sleep(0.2)


def protected(path, directory):
    attrs = path.lstat()
    correct = stat.S_ISDIR(attrs.st_mode) if directory else stat.S_ISREG(attrs.st_mode)
    if not correct or attrs.st_uid != 0 or attrs.st_mode & 0o022:
        raise ValueError(f"expected a protected root-owned {'directory' if directory else 'file'}: {path}")


def ensure_logs(role, account):
    protected(LOGS.parent, True)
    if not os.path.lexists(LOGS):
        admin("/usr/bin/install", "-d", "-o", "root", "-g", "wheel", "-m", "0755", LOGS)
    protected(LOGS, True)
    log = LOGS / (role + ".log")
    if not os.path.lexists(log):
        admin("/usr/bin/install", "-o", account.pw_name, "-g", grp.getgrgid(account.pw_gid).gr_name,
              "-m", "0600", "/dev/null", log)
    info = log.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != account.pw_uid
            or stat.S_IMODE(info.st_mode) != 0o600):
        raise ValueError(f"existing log must be a private regular file owned by {account.pw_name}: {log}")


def publish(destination, job):
    # macOS system programs receive plist data, never a user-provided script run as root.
    # The destination directory is root-owned, so an unprivileged process cannot substitute a link.
    temp = Path(admin("/usr/bin/mktemp", str(PLISTS / ".fnos-XXXXXXXX"), capture_output=True, text=True).stdout.strip())
    try:
        admin("/usr/bin/tee", temp, input=plistlib.dumps(job), stdout=subprocess.DEVNULL)
        admin("/usr/bin/plutil", "-lint", temp, stdout=subprocess.DEVNULL)
        admin("/bin/chmod", "0644", temp)
        # Atomic no-clobber publication. launchd sees the final plist only once it is complete.
        admin("/bin/ln", temp, destination)
    finally:
        admin("/bin/unlink", temp)


def wait_for_listener(job, bind, port):
    deadline = time.monotonic() + 65
    target = "system/" + job["Label"]
    while time.monotonic() < deadline:
        report = launch_state(target)
        pid = re.search(r"(?m)^\s*pid = ([1-9]\d*)$", report or "")
        if pid:
            found = subprocess.run(["/usr/sbin/lsof", "-nP", "-a", "-p", pid[1], "-iTCP",
                                    "-sTCP:LISTEN", "-Fn"], text=True, capture_output=True)
            if f"n{bind}:{port}" in found.stdout.splitlines():
                return
        time.sleep(0.5)
    raise ValueError(f"{target} did not listen on the configured address; inspect {job['StandardErrorPath']}")


def manage(args, account, job):
    protected(PLISTS, True)
    target = "system/" + job["Label"]
    dest = PLISTS / (job["Label"] + ".plist")
    present = os.path.lexists(dest)
    if present:
        protected(dest, False)
        if not equivalent_job(plistlib.loads(dest.read_bytes()), job, args.role):
            raise ValueError("existing plist differs; inspect it and supply the original settings before removal")
    if args.action == "uninstall":
        if not present:
            if launch_state(target) is not None:
                raise ValueError(f"service already exists without a matching installed plist: {target}")
            print(f"Already uninstalled: {target}")
            return
        bootout_system(target)
        admin("/bin/unlink", dest)
        print(f"Uninstalled {target}. Existing runtime, logs and any saved LaunchAgent are available.")
        return
    validate_runtime(args)
    old = Path(account.pw_dir) / "Library/LaunchAgents" / (job["Label"] + ".plist")
    if os.path.lexists(old) or launch_state(f"gui/{account.pw_uid}/{job['Label']}") is not None:
        raise ValueError(f"run legacy-stop {args.role} first to avoid competing listeners")
    loaded = launch_state(target) is not None
    if loaded and not present:
        raise ValueError(f"a different job already occupies {target}")
    ensure_logs(args.role, account)
    if not present:
        publish(dest, job)
    try:
        if not loaded:
            admin(LAUNCHCTL, "bootstrap", "system", dest)
        wait_for_listener(job, args.bind, args.port)
    except BaseException:
        # launchctl can register a service even when interrupted before it reports success.
        # If bootout itself fails, leave the plist in place so uninstall can retry.
        if not loaded:
            bootout_system(target)
        if not present:
            admin("/bin/unlink", dest)
        raise
    print(f"{target} is listening. Verify pinned TLS and a real inference request from the configured guest.")


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("action", choices=("render", "check", "install", "uninstall", "legacy-stop", "legacy-restore"))
    cli.add_argument("role", choices=LABELS)
    cli.add_argument("--runtime-dir", type=Path)
    cli.add_argument("--python", type=Path, default=Path(sys.executable))
    cli.add_argument("--bind", type=address)
    cli.add_argument("--peer", type=address)
    cli.add_argument("--port", type=int)
    cli.add_argument("--idle-seconds", type=int, default=180)
    args = cli.parse_args()
    if os.getuid() == 0:
        cli.error("run as the unprivileged service owner; only system installation commands request sudo")
    account = pwd.getpwuid(os.getuid())
    args.runtime_dir = (args.runtime_dir or Path(account.pw_dir) / "Library/Application Support/FnOS Apple Accel").absolute()
    args.python = args.python.expanduser()
    args.port = args.port if args.port is not None else (17329 if args.role == "face" else 17330)
    if not args.action.startswith("legacy-") and (
        not args.bind or not args.peer or args.bind == args.peer or not 1024 <= args.port <= 65535
        or args.idle_seconds < 1 or not args.python.is_absolute()
    ):
        cli.error("specify distinct --bind and --peer LAN addresses, a port in 1024–65535, a positive idle window and an absolute Python path")
    if args.action == "render":
        sys.stdout.buffer.write(plistlib.dumps(make_job(args, account)))
        return
    if sys.platform != "darwin":
        cli.error("this operation requires macOS")
    if args.action == "check":
        validate_runtime(args)
        print(f"Validated {args.role} runtime, TLS key pair, CA and interpreter.")
        return
    # Serialize concurrent operations by this owner without creating a lock file.
    with_dir = os.open(account.pw_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(with_dir, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action.startswith("legacy-"):
            legacy(args.action, account, LABELS[args.role])
        else:
            manage(args, account, make_job(args, account))
    finally:
        os.close(with_dir)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, plistlib.InvalidFileException, subprocess.CalledProcessError) as exc:
        sys.exit(f"Service setup failed: {exc}")
