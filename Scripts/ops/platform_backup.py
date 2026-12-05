"""The nightly copy of platform.db on the server (tracker D115, server-move task 4).

    python -m Scripts.ops.platform_backup [--folder Index/backups]

Run by ``spix-backup.timer`` at 04:30 Bucharest time. It copies ``Index/platform.db`` with SQLite's backup API inside
the data gate (a reader's gate, so the board keeps working), into ``Index/backups/platform-YYYY-MM-DD.db`` through a
``.partial`` name, checks the copy with ``PRAGMA quick_check``, and keeps the newest two. It stands down while the
refresh holds the gate (the timer tries again the next night), and refuses with an alert to the owner's chat when the
copy would leave under 15 GB free or fails its check. The Mac fetches the newest copy with ``Scripts.ops.dev_copy``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
from datetime import date
from pathlib import Path
from typing import Callable

from Scripts.ops.odds_archive import ROOT

SOURCE = ROOT / "Index" / "platform.db"
FOLDER = ROOT / "Index" / "backups"
KEEP = 2
MIN_FREE = 15 * 1024 ** 3
GB = 1024 ** 3


def quick_check(path: Path) -> str:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return "\n".join(row[0] for row in conn.execute("PRAGMA quick_check"))
    finally:
        conn.close()


def _copies(folder: Path):
    return sorted(folder.glob("platform-????-??-??.db"))


def backup(source: Path, folder: Path, *, today: date, gate, free_bytes: Callable[[Path], int],
           alert: Callable[[str], object]) -> dict:
    from Scripts.data_platform.services.refresh_coordination import RefreshBusy

    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"platform-{today.isoformat()}.db"
    partial = folder / f"{target.name}.partial"
    partial.unlink(missing_ok=True)
    for old in [path for path in _copies(folder) if path != target][:-(KEEP - 1) or None]:
        old.unlink()  # room for tonight's copy: the newest older copy stays until it is checked
    size = source.stat().st_size
    free = free_bytes(folder)
    if free - size < MIN_FREE:
        alert(f"Spix nightly copy refused: it would leave {(free - size) / GB:.1f} GB free on the server, under "
              f"15 GB. Free some space or resize the disk.")
        return {"status": "low_disk", "free_gb": round(free / GB, 1), "size_gb": round(size / GB, 1)}
    try:
        with gate():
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
    os.replace(partial, target)
    for old in _copies(folder)[:-KEEP]:
        old.unlink()
    return {"status": "ok", "path": str(target), "size_gb": round(size / GB, 1),
            "kept": [path.name for path in _copies(folder)]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    args = parser.parse_args(argv)
    from Scripts.data_platform.services import ops_alerts
    from Scripts.data_platform.services.refresh_coordination import data_access
    result = backup(SOURCE, args.folder, today=date.today(), gate=data_access,
                    free_bytes=lambda path: shutil.disk_usage(path).free, alert=ops_alerts.notify)
    print(json.dumps(result), flush=True)
    return 0 if result["status"] in ("ok", "refresh_running") else 1


if __name__ == "__main__":
    sys.exit(main())
