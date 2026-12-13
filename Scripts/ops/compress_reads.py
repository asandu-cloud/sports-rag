"""The one-off rewrite of stored Match Reads into the packed form (tracker D149, task 2).

    python -m Scripts.ops.compress_reads --source <a database> --out <the slim file> [--unpack]
    python -m Scripts.ops.compress_reads --newest 20


It never writes to the source: it opens it read-only and copies it (SQLite's backup) into ``<out>.work``, packs every
plain ``match_reads.read_json`` there (``--unpack`` does the reverse, for going back to code that reads only plain
text), and makes the slim file with ``VACUUM INTO`` as ``<out>.partial``. It then compares the slim file with the
source before naming it ``<out>``: the schema, ``user_version``, every table's row count, and every read, row by row:
the same rowids and columns, and the same JSON text once unpacked. Any difference deletes the partial and stops.

Run it on a copy first (deploy/README.md, section 10), then in the window with the jobs and the website stopped. It
refuses while the refresh's gate marker sits beside the source, and without room for the copy and the slim file. It
prints counts and sizes only. The work and partial files are 600 while they're made; the slim file is 640, like the
live one.

``--newest N`` counts how many of the live database's newest N reads are packed and how many plain, inside the
refresh gate, to see after the window that new reads are written packed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Callable

from Scripts.data_platform import read_json_codec
from Scripts.data_platform.services.refresh_coordination import data_access
from Scripts.ops.platform_backup import quick_check

GB = 1024 ** 3
MARGIN = 2 * GB
BATCH = 100


def _new_private(path: Path) -> None:
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))


def _remove(*paths: Path) -> None:
    for path in paths:
        for name in (path.name, f"{path.name}-journal", f"{path.name}-wal", f"{path.name}-shm"):
            path.with_name(name).unlink(missing_ok=True)


def _rows(db, batch: int):
    last = 0
    while chunk := db.execute("SELECT rowid, read_json FROM match_reads WHERE rowid > ? ORDER BY rowid LIMIT ?",
                              (last, batch)).fetchall():
        yield chunk
        last = chunk[-1][0]


def _rewrite(work: Path, *, unpack: bool, batch: int) -> dict:
    counts = {"rows": 0, "changed": 0, "json_bytes_before": 0, "json_bytes_after": 0}
    with closing(sqlite3.connect(work)) as db:
        for chunk in _rows(db, batch):
            changes = []
            for rowid, raw in chunk:
                counts["rows"] += 1
                new = raw
                if unpack and read_json_codec.is_packed(raw):
                    new = read_json_codec.text(raw)
                elif not unpack and not read_json_codec.is_packed(raw):
                    new = read_json_codec.pack_text(read_json_codec.text(raw))
                counts["json_bytes_before"] += len(raw)
                counts["json_bytes_after"] += len(new)
                if new is not raw:
                    changes.append((new, rowid))
            with db:
                db.executemany("UPDATE match_reads SET read_json = ? WHERE rowid = ?", changes)
            counts["changed"] += len(changes)
    return counts


def differences(source: Path, out: Path, *, packed: bool, batch: int = BATCH) -> list[str]:
    """What differs between the source and the rewritten file, beyond the stored form of the reads."""
    problems = []
    check = quick_check(out)
    if check != "ok":
        problems.append(f"quick_check: {check.splitlines()[0]}")
    with closing(sqlite3.connect(f"file:{source}?mode=ro", uri=True)) as old, \
            closing(sqlite3.connect(f"file:{out}?mode=ro", uri=True)) as new:
        schema = "SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name"
        if old.execute(schema).fetchall() != new.execute(schema).fetchall():
            problems.append("the schema differs")
        if old.execute("PRAGMA user_version").fetchone() != new.execute("PRAGMA user_version").fetchone():
            problems.append("user_version differs")
        for (table,) in old.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"):
            count = f'SELECT count(*) FROM "{table}"'
            try:
                if old.execute(count).fetchone() != new.execute(count).fetchone():
                    problems.append(f"{table}: a different number of rows")
            except sqlite3.Error as error:
                problems.append(f"{table}: {error}")
        columns = [row[1] for row in old.execute("PRAGMA table_info(match_reads)") if row[1] != "read_json"]
        others = f"SELECT rowid, {', '.join(columns)} FROM match_reads WHERE rowid > ? ORDER BY rowid LIMIT ?"
        last = 0
        while True:
            left = old.execute(others, (last, batch)).fetchall()
            right = new.execute(others, (last, batch)).fetchall()
            if left != right:
                problems.append(f"match_reads: rows or columns differ after rowid {last}")
                break
            if not left:
                break
            ids = [row[0] for row in left]
            marks = ", ".join("?" * len(ids))
            reads = f"SELECT rowid, read_json FROM match_reads WHERE rowid IN ({marks}) ORDER BY rowid"
            for (rowid, was), (_, now) in zip(old.execute(reads, ids), new.execute(reads, ids)):
                if read_json_codec.is_packed(now) != packed:
                    problems.append(f"match_reads rowid {rowid}: not in the {'packed' if packed else 'plain'} form")
                elif read_json_codec.text(now) != read_json_codec.text(was):
                    problems.append(f"match_reads rowid {rowid}: the JSON text differs")
            if len(problems) > 20:
                break
            last = ids[-1]
    return problems


def convert(source: Path, out: Path, *, unpack: bool = False, batch: int = BATCH,
            free_bytes: Callable[[Path], int] = lambda folder: shutil.disk_usage(folder).free) -> dict:
    source, out = Path(source), Path(out)
    work, partial = out.with_name(out.name + ".work"), out.with_name(out.name + ".partial")
    if out.exists():
        return {"status": "out_exists"}
    if source.with_name(source.name + ".refresh-incomplete").exists():
        return {"status": "gate_closed"}
    needed = 2 * source.stat().st_size + MARGIN  # the work copy, and at most as much again for the slim file
    if free_bytes(out.parent) < needed:
        return {"status": "no_room", "needed_gb": round(needed / GB, 1)}
    started = time.monotonic()
    _remove(work, partial)
    try:
        _new_private(work)
        with closing(sqlite3.connect(f"file:{source}?mode=ro", uri=True)) as old, closing(sqlite3.connect(work)) as copy:
            old.backup(copy)
        counts = _rewrite(work, unpack=unpack, batch=batch)
        _new_private(partial)
        with closing(sqlite3.connect(work)) as db:
            db.execute("VACUUM INTO ?", (str(partial),))
        _remove(work)
        problems = differences(source, partial, packed=not unpack, batch=batch)
        if problems:
            _remove(partial)
            return {"status": "mismatch", "problems": problems[:20], **counts}
        os.chmod(partial, 0o640)
        os.replace(partial, out)
    except BaseException:
        _remove(work, partial)
        raise
    return {"status": "ok", **counts, "source_gb": round(source.stat().st_size / GB, 2),
            "out_gb": round(out.stat().st_size / GB, 2), "minutes": round((time.monotonic() - started) / 60, 1)}


def newest(path: Path, count: int) -> dict:
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        forms = [read_json_codec.is_packed(raw) for (raw,) in db.execute(
            "SELECT substr(read_json, 1, 2) FROM match_reads ORDER BY rowid DESC LIMIT ?", (count,))]
    return {"packed": sum(forms), "plain": len(forms) - sum(forms)}


def _live_database() -> Path:
    from Scripts.data_platform import config
    return Path(config.SETTINGS.database_url.split("sqlite:///", 1)[1])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--unpack", action="store_true", help="the reverse: every read back to plain JSON text")
    parser.add_argument("--newest", type=int, metavar="N", help="the form of the live database's newest N reads")
    args = parser.parse_args(argv)
    if args.newest:
        with data_access():  # never read while refresh-season writes
            print(json.dumps(newest(_live_database(), args.newest)), flush=True)
        return 0
    if not (args.source and args.out):
        parser.error("--source and --out, or --newest")
    result = convert(args.source, args.out, unpack=args.unpack)
    print(json.dumps(result), flush=True)
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
