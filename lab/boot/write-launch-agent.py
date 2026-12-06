"""Write the Apple inference LaunchAgent for a private network."""

import argparse
from pathlib import Path
import plistlib
import sys

LABEL = "local.fnos-photo-apple-accel.lab"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state_directory", type=Path)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--peer", required=True)
    parser.add_argument("--port", default=17329, type=int)
    parser.add_argument("--label", default=LABEL, choices=(LABEL, "local.fnos-photo-apple-accel"))
    parser.add_argument("--tls", action="store_true")
    args = parser.parse_args()
    state = args.state_directory.resolve()
    for filename in ("det.onnx", "rec.onnx", "token"):
        if not (state / filename).is_file():
            parser.error(f"Missing {state / filename}")
    tls = []
    if args.tls:
        for option, filename in (("--tls-cert", "host.crt"), ("--tls-key", "host.key")):
            certificate_file = state / "tls" / filename
            if not certificate_file.is_file():
                parser.error(f"Missing {certificate_file}")
            tls.extend((option, str(certificate_file)))
    services = Path.home() / "Library" / "LaunchAgents"
    services.mkdir(exist_ok=True)
    plist = services / f"{args.label}.plist"
    settings = {
        "Label": args.label,
        "ProgramArguments": [
            sys.executable, "-m", "fnos_apple_accel.host",
            "--bind", args.bind, "--peer", args.peer, "--port", str(args.port),
            "--token-file", str(state / "token"), "--compute-plan",
            "--scratch-directory", str(state / "scratch"),
            "--model", str(state / "det.onnx"), "1,3,640,640",
            "--model", str(state / "rec.onnx"), "1,3,112,112",
            *tls,
        ],
        "WorkingDirectory": str(state),
        "StandardOutPath": str(state / "inference.log"),
        "StandardErrorPath": str(state / "inference.log"),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 10,
        "Umask": 0o077,
    }
    with plist.open("wb") as output:
        plistlib.dump(settings, output)
    print(plist)


if __name__ == "__main__":
    main()
