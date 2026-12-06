"""Refresh the Mac's development copy of platform.db from the server's nightly copy (tracker D115, server-move task 4).

    python -m Scripts.ops.dev_copy --from ubuntu@<server>

After the switch the Mac's ``Index/platform.db`` is a copy, at most a day old. This fetches the server's newest
``Index/backups/platform-YYYY-MM-DD.db`` with rsync into ``Index/platform.db.incoming`` beside it, checks it with
``PRAGMA quick_check``, and renames it into place in one step, inside the data gate as a writer, so no gated job is
writing at that moment. A reader that has the old file open keeps reading it, and a half-written or failed copy is
never put in place. On a Mac the incoming file starts as a clone of the current copy (APFS, no extra space), so rsync
sends only the changed blocks. It refuses while a ``platform.db-journal`` sits beside the file (a writer's unfinished
transaction would be applied to the new file).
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
from Scripts.ops.platform_backup import GB, quick_check

TARGET = ROOT / "Index" / "platform.db"
REMOTE_FOLDER = "/srv/spix/Index/backups"
NIGHTLY = re.compile(r"^platform-\d{4}-\d{2}-\d{2}\.db$")
MARGIN = 5 * GB
# Options macOS's own rsync 2.6.9 (protocol 29) understands: no --info. --no-whole-file keeps the delta transfer on.
RSYNC_OPTIONS = ("-a", "--inplace", "--no-whole-file", "--progress")


class NoCopy(RuntimeError):
    pass


def newest(names: Iterable[str]) -> str:
    copies = sorted(name for name in names if NIGHTLY.match(name))
    if not copies:
        raise NoCopy("no nightly copy on the server yet")
    return copies[-1]


def refresh_copy(target: Path, *, pull: Callable[[Path], None], gate) -> dict:
    from Scripts.data_platform.services.refresh_coordination import RefreshBusy

    incoming = target.with_name(target.name + ".incoming")
    try:
        pull(incoming)
        result = quick_check(incoming)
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


def rsync_pull(host: str, folder: str, target: Path) -> Callable[[Path], None]:
    def pull(incoming: Path) -> None:
        listing = subprocess.run(["ssh", host, f"ls -1 {folder}"], capture_output=True, text=True, check=True)
        name = newest(listing.stdout.split())
        print(f"Fetching {name} from {host}", flush=True)
        incoming.unlink(missing_ok=True)
        if sys.platform == "darwin" and target.exists():
            subprocess.run(["cp", "-c", str(target), str(incoming)], check=True)  # APFS clone: the delta basis
        needed = (0 if incoming.exists() else target.stat().st_size if target.exists() else 0) + MARGIN
        if shutil.disk_usage(target.parent).free < needed:
            raise OSError("not enough free disk for the incoming copy")
        subprocess.run(["rsync", *RSYNC_OPTIONS, f"{host}:{folder}/{name}", str(incoming)], check=True)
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
