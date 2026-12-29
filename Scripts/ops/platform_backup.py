"""The nightly copy of platform.db on the server (tracker D115, server-move task 4; compressed since D149 task 1).

    python -m Scripts.ops.platform_backup [--folder Index/backups]

Run by ``spix-backup.timer`` at 04:30 Bucharest time. It copies ``Index/platform.db`` with SQLite's backup API inside
the data gate (a reader's gate, so the board keeps working) into a ``.partial`` file, checks it with
``PRAGMA quick_check``, compresses it with zstd into ``Index/backups/platform-YYYY-MM-DD.db.zst`` (about 1 GB for
16 GB), and tests that with ``zstd -t``. Only then does the older copy go: the newest two are kept, plain ``.db``
copies from before D149 counted with them. Copies are 600, so only spix reads members' rows. It stands down while the
refresh holds the gate (the timer tries again the next night), and refuses with an alert to the owner's chat when the
copy would leave less free than the larger of 15 GB and the database size plus 2 GB (room to unpack a copy for a
restore), when either check fails, or when zstd is missing. Restore with ``zstd -d``. The Mac fetches the newest copy
with ``Scripts.ops.dev_copy``.

First it copies the mixed parlays' record, ``Index/mixed_parlays.sqlite3`` (D171), to
``Index/backups/mixed_parlays-YYYY-MM-DD.sqlite3``: small, plain, checked the same way, the newest seven kept. What was
picked each day cannot be worked out again. It needs no gate, so it runs even when the big copy stands down.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Callable

from Scripts.ops.odds_archive import ROOT

SOURCE = ROOT / "Index" / "platform.db"
RECORD = ROOT / "Index" / "mixed_parlays.sqlite3"
FOLDER = ROOT / "Index" / "backups"
KEEP, KEEP_RECORDS = 2, 7
GB = 1024 ** 3
MIN_FREE = 15 * GB
RESTORE_ROOM = 2 * GB
COPY = re.compile(r"^platform-\d{4}-\d{2}-\d{2}\.db(\.zst)?$")
PARTIAL = "platform-????-??-??.db*.partial"
ZSTD_PLACES = ("/usr/bin", "/opt/homebrew/bin", "/usr/local/bin")  # launchd's PATH lacks Homebrew's


def find_zstd() -> str | None:
    return shutil.which("zstd", path=os.pathsep.join([os.environ.get("PATH", ""), *ZSTD_PLACES]))


def min_free(size: int) -> int:
    """The free space a copy must leave: 15 GB, or enough to unpack a copy of this size for a restore."""
    return max(MIN_FREE, size + RESTORE_ROOM)


def quick_check(path: Path) -> str:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return "\n".join(row[0] for row in conn.execute("PRAGMA quick_check"))
    finally:
        conn.close()


def _copies(folder: Path):
    return sorted((path for path in folder.iterdir() if COPY.match(path.name)), key=lambda path: path.name)


def _private_file(path: Path):
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb")


def backup(source: Path, folder: Path, *, today: date, gate, free_bytes: Callable[[Path], int],
           alert: Callable[[str], object], zstd: str | None) -> dict:
    from Scripts.data_platform.services.refresh_coordination import RefreshBusy

    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"platform-{today.isoformat()}.db.zst"
    partial = folder / f"platform-{today.isoformat()}.db.partial"
    packed = folder / f"{target.name}.partial"
    for leftover in folder.glob(PARTIAL):
        leftover.unlink()  # a crashed night's partials
    if zstd is None:
        alert("Spix nightly copy refused: zstd is missing on the server. The previous copy is kept.")
        return {"status": "no_zstd"}
    for old in [path for path in _copies(folder) if path != target][:-(KEEP - 1) or None]:
        old.unlink()  # room for tonight's copy: the newest older copy stays until tonight's passes both checks
    size = source.stat().st_size
    free = free_bytes(folder)
    line = min_free(size)
    if free - size < line:
        alert(f"Spix nightly copy refused: it would leave {(free - size) / GB:.1f} GB free on the server, under "
              f"{line / GB:.0f} GB (room to unpack a copy). Free some space or resize the disk.")
        return {"status": "low_disk", "free_gb": round(free / GB, 1), "size_gb": round(size / GB, 1)}
    try:
        with gate():
            _private_file(partial).close()  # SQLite keeps the mode of a file that exists; its journal follows it
            src = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
            dst = sqlite3.connect(partial)
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()
    except RefreshBusy:
        partial.unlink(missing_ok=True)
        return {"status": "refresh_running"}
    result = quick_check(partial)
    if result != "ok":
        partial.unlink(missing_ok=True)
        alert(f"Spix nightly copy failed its check ({result.splitlines()[0][:80]}). The previous copy is kept.")
        return {"status": "check_failed", "check": result[:200]}
    with _private_file(packed) as out:
        compressed = subprocess.run([zstd, "-3", "-T2", "-q", "-c", str(partial)], stdout=out,
                                    stderr=subprocess.PIPE, text=True)
    tested = compressed.returncode == 0 and subprocess.run(
        [zstd, "-t", "-q", str(packed)], capture_output=True, text=True).returncode == 0
    partial.unlink(missing_ok=True)
    if not tested:
        packed.unlink(missing_ok=True)
        alert("Spix nightly copy failed its zstd test. The previous copy is kept.")
        return {"status": "zstd_test_failed"}
    os.replace(packed, target)
    for old in _copies(folder)[:-KEEP]:
        old.unlink()
    return {"status": "ok", "path": str(target), "size_gb": round(size / GB, 1),
            "packed_gb": round(target.stat().st_size / GB, 2), "kept": [path.name for path in _copies(folder)]}


def backup_record(source: Path, folder: Path, *, today: date, alert: Callable[[str], object]) -> dict:
    """The mixed parlays' record, copied whole and checked before it takes its name."""
    if not source.exists():
        return {"status": "none"}
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{source.stem}-{today.isoformat()}{source.suffix}"
    partial = folder / f"{target.name}.partial"
    try:
        _private_file(partial).close()
        with closing(sqlite3.connect(f"file:{source}?mode=ro", uri=True, timeout=5)) as src, \
                closing(sqlite3.connect(partial)) as dst:
            src.backup(dst)
        if quick_check(partial) != "ok":
            raise sqlite3.DatabaseError("quick_check")
    except sqlite3.Error as exc:
        partial.unlink(missing_ok=True)
        alert(f"Spix nightly copy of the parlays record failed ({type(exc).__name__}). The previous copy is kept.")
        return {"status": "failed"}
    os.replace(partial, target)
    copies = sorted(folder.glob(f"{source.stem}-????-??-??{source.suffix}"))
    for old in copies[:-KEEP_RECORDS]:
        old.unlink()
    return {"status": "ok", "kept": len(copies[-KEEP_RECORDS:])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    args = parser.parse_args(argv)
    from Scripts.data_platform.services import ops_alerts
    from Scripts.data_platform.services.refresh_coordination import data_access
    record = backup_record(RECORD, args.folder, today=date.today(), alert=ops_alerts.notify)
    result = backup(SOURCE, args.folder, today=date.today(), gate=data_access,
                    free_bytes=lambda path: shutil.disk_usage(path).free, alert=ops_alerts.notify,
                    zstd=find_zstd())
    print(json.dumps({**result, "record": record}), flush=True)
    return 0 if result["status"] in ("ok", "refresh_running") and record["status"] != "failed" else 1


if __name__ == "__main__":
    sys.exit(main())
