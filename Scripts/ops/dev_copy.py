"""Refresh the Mac's development copy of platform.db from the server's nightly copy (tracker D115, server-move task 4;
compressed copies since D149 task 1).

    python -m Scripts.ops.dev_copy --from ubuntu@<server>

After the switch the Mac's ``Index/platform.db`` is a copy, at most a day old. This fetches the server's newest
``Index/backups/platform-YYYY-MM-DD.db.zst`` (about 1 GB) with rsync, reading it as spix since the copies are 600,
unpacks it into ``Index/platform.db.incoming`` beside the old copy, checks it with ``PRAGMA quick_check``, and renames
it into place in one step, inside the data gate as a writer, so no gated job is writing at that moment. A reader that
has the old file open keeps reading it, and a half-written or failed copy is never put in place. Before fetching it
checks the Mac has room for the ``.zst``, the unpacked copy and a 5 GB margin, and again from the ``.zst``'s own size
field before unpacking; short of room, it stops and changes nothing. A plain ``.db`` copy (from before D149) is still
fetched as before: the incoming file starts as an APFS clone of the current copy, so rsync sends only the changed
blocks. It refuses while a ``platform.db-journal`` sits beside the file (a writer's unfinished transaction would be
applied to the new file).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Iterable

from Scripts.ops.odds_archive import ROOT
from Scripts.ops.platform_backup import GB, find_zstd, quick_check

TARGET = ROOT / "Index" / "platform.db"
REMOTE_FOLDER = "/srv/spix/Index/backups"
NIGHTLY = re.compile(r"^platform-\d{4}-\d{2}-\d{2}\.db(\.zst)?$")
MARGIN = 5 * GB
# Options macOS's own rsync 2.6.9 (protocol 29) understands: no --info. --no-whole-file keeps the delta transfer on.
RSYNC_OPTIONS = ("-a", "--inplace", "--no-whole-file", "--progress")
AS_SPIX = "sudo -n -u spix"  # the copies are 600; the ubuntu user may run commands as spix
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


class NoCopy(RuntimeError):
    pass


class NoRoom(OSError):
    pass


def newest(names: Iterable[str]) -> str:
    copies = sorted(name for name in names if NIGHTLY.match(name))
    if not copies:
        raise NoCopy("no nightly copy on the server yet")
    return copies[-1]


def parse_listing(text: str) -> dict[str, int]:
    """``find -printf '%f %s'`` lines into {name: size}."""
    sizes = {}
    for line in text.splitlines():
        name, _, size = line.rpartition(" ")
        if name and size.isdigit():
            sizes[name] = int(size)
    return sizes


def frame_content_size(path: Path) -> int | None:
    """The unpacked size a zstd frame header records (zstd writes it when it compresses a file), or None."""
    with path.open("rb") as handle:
        head = handle.read(18)
    if head[:4] != ZSTD_MAGIC or len(head) < 6:
        raise ValueError("not a zstd file")
    descriptor = head[4]
    single_segment = descriptor >> 5 & 1
    width = (1 if single_segment else 0, 2, 4, 8)[descriptor >> 6]
    if not width:
        return None
    start = 5 + (0 if single_segment else 1) + (0, 1, 2, 4)[descriptor & 3]
    value = int.from_bytes(head[start:start + width], "little")
    return value + 256 if width == 2 else value


def _need(folder: Path, needed: int, free_bytes: Callable[[Path], int], what: str) -> None:
    free = free_bytes(folder)
    if free < needed:
        raise NoRoom(f"{what} needs {needed / GB:.1f} GB free on the Mac, and {free / GB:.1f} GB is")


def refresh_copy(target: Path, *, pull: Callable[[Path], None], gate) -> dict:
    from Scripts.data_platform.services.refresh_coordination import RefreshBusy

    incoming = target.with_name(target.name + ".incoming")
    try:
        pull(incoming)
        result = quick_check(incoming)
    except NoRoom as error:
        incoming.unlink(missing_ok=True)
        return {"status": "no_room", "detail": str(error)}
    except Exception as error:  # noqa: BLE001 - any failure leaves the old copy in place
        incoming.unlink(missing_ok=True)
        return {"status": "check_failed", "check": type(error).__name__}
    if result != "ok":
        incoming.unlink(missing_ok=True)
        return {"status": "check_failed", "check": result[:200]}
    if target.with_name(target.name + "-journal").exists():
        incoming.unlink(missing_ok=True)
        return {"status": "journal_present"}
    try:
        with gate(writer=True, wait_seconds=60):
            os.replace(incoming, target)
    except RefreshBusy:
        incoming.unlink(missing_ok=True)
        return {"status": "busy"}
    return {"status": "ok", "size_gb": round(target.stat().st_size / GB, 1)}


def rsync_pull(host: str, folder: str, target: Path, *, run=subprocess.run,
               free_bytes: Callable[[Path], int] = lambda path: shutil.disk_usage(path).free,
               zstd: str | None = None) -> Callable[[Path], None]:
    def pull(incoming: Path) -> None:
        listing = run(["ssh", host, f"{AS_SPIX} find {folder} -maxdepth 1 -name 'platform-*' -printf '%f %s\\n'"],
                      capture_output=True, text=True, check=True)
        sizes = parse_listing(listing.stdout)
        name = newest(sizes)
        print(f"Fetching {name} from {host}", flush=True)
        incoming.unlink(missing_ok=True)
        source = f"{host}:{folder}/{name}"
        if name.endswith(".zst"):
            unpacker = zstd or find_zstd()
            if unpacker is None:
                raise FileNotFoundError("zstd is not installed on the Mac")
            guess = target.stat().st_size if target.exists() else 0
            _need(target.parent, sizes[name] + guess + MARGIN, free_bytes, "Fetching the copy")
            packed = target.with_name(target.name + ".zst.incoming")
            try:
                run(["rsync", "-a", "--progress", f"--rsync-path={AS_SPIX} rsync", source, str(packed)], check=True)
                unpacked = frame_content_size(packed)
                if unpacked is None:
                    raise ValueError("the copy does not record its unpacked size")
                _need(target.parent, unpacked + MARGIN, free_bytes, "Unpacking the copy")
                subprocess.run([unpacker, "-d", "-q", "-f", "-o", str(incoming), str(packed)], check=True)
            finally:
                packed.unlink(missing_ok=True)
            return
        if sys.platform == "darwin" and target.exists():
            subprocess.run(["cp", "-c", str(target), str(incoming)], check=True)  # APFS clone: the delta basis
        _need(target.parent, (0 if incoming.exists() else target.stat().st_size if target.exists() else 0) + MARGIN,
              free_bytes, "The incoming copy")
        run(["rsync", *RSYNC_OPTIONS, f"--rsync-path={AS_SPIX} rsync", source, str(incoming)], check=True)
    return pull


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="host", required=True, help="ssh destination of the server, e.g. ubuntu@spix")
    parser.add_argument("--folder", default=REMOTE_FOLDER, help="the nightly copies' folder on the server")
    args = parser.parse_args(argv)
    from Scripts.data_platform.services.refresh_coordination import data_access
    result = refresh_copy(TARGET, pull=rsync_pull(args.host, args.folder, TARGET), gate=data_access)
    print(json.dumps(result), flush=True)
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
