#!/usr/bin/python3
"""Wake the stock Photos timer through a transient, lab-owned image."""

from contextlib import closing
import json
import os
from pathlib import Path
import signal
import socket
import sqlite3
import struct
from tempfile import NamedTemporaryFile
import time
import zlib


BASE = Path(os.environ.get("FNOS_APPLE_BASE", "/root/fnos-apple-lab"))
PHOTOS = Path("/var/apps/trim.photos/var")


def blank_png():
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return b"\x89PNG\r\n\x1a\n" + b"".join((
        chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 0, 0, 0, 0)),
        chunk(b"IDAT", zlib.compress((b"\x00" + b"\x6e" * 64) * 64)),
        chunk(b"IEND", b""),
    ))


def index_marker(directory, database, user_id):
    owner = directory.stat()
    with NamedTemporaryFile(prefix="fnos-m4-resume-", suffix=".png", dir=directory, delete=False) as image:
        temporary = Path(image.name)
        try:
            os.fchown(image.fileno(), owner.st_uid, owner.st_gid)
            image.write(blank_png())
            image.close()
            timeout = time.monotonic() + 12
            while time.monotonic() < timeout:
                indexed = database.execute(
                    "SELECT 1 FROM photo JOIN user_photo ON user_photo.photo_id = photo.id "
                    "WHERE photo.file_path = ? AND user_photo.user_id = ? LIMIT 1",
                    (str(temporary), user_id),
                ).fetchone()
                if indexed:
                    return
                time.sleep(0.5)
            raise TimeoutError("Photos did not index the recovery marker.")
        finally:
            temporary.unlink(missing_ok=True)


def main():
    config = json.loads((BASE / "recovery-photos.json").read_text())
    if socket.gethostname() != config["hostname"]:
        raise SystemExit("Use the recovery trigger on its assigned test machine.")
    directory = Path(config["directory"]).resolve(strict=True)
    user_id = config["photo_user"]
    if not directory.is_dir() or type(user_id) is not int or user_id < 1:
        raise SystemExit("Expected an indexed photo directory and its fnOS Photos user ID.")

    def stop(_signal, _frame):
        raise SystemExit(1)

    signal.signal(signal.SIGTERM, stop)
    with (PHOTOS / "log/info.log").open() as log:
        log.seek(0, os.SEEK_END)
        database_uri = (PHOTOS / "db/photo.db").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(database_uri, uri=True, timeout=2)) as database:
            index_marker(directory, database, user_id)
        scheduled = f'msg="Run Face {user_id} mode: autoRemain"'
        timeout = time.monotonic() + 145
        while time.monotonic() < timeout:
            if scheduled in log.read():
                return
            time.sleep(1)
    raise TimeoutError("Photos did not start the scheduled rescan.")


if __name__ == "__main__":
    main()
