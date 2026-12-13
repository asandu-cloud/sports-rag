"""Rebuild the staging site's database and data every night (tracker D149, task 5), in three steps and with no root.

    python -m Scripts.ops.staging_refresh release      as spix-staging, from /srv/spix-staging (04:20)
    python -m Scripts.ops.staging_refresh export       as spix, from /srv/spix
    python -m Scripts.ops.staging_refresh pull         as spix-staging, from /srv/spix-staging
    python -m Scripts.ops.staging_refresh alert STEP   as spix: a step's unit failed

The units chain them (``OnSuccess=``) and stop and start the staging website themselves. Each user runs only code it
owns, and the trust only goes downward: spix reads nothing that staging wrote.
1. **release** (spix-staging): save its own test accounts (``app_users`` of its copy, or the saved file when a failed
   night left no copy) to ``Index/staging_accounts.json`` (600), then delete the copy, so the 04:30 nightly copy has
   its room.
2. **export** (spix): wait for tonight's nightly copy (up to 90 minutes), or take the newest. Unpack and check it in
   ``/srv/spix-handoff/work`` (spix's alone, 700), scrub it with ``secure_delete`` on (the six member tables emptied,
   every count checked to be 0), copy the website's other data there by allow-list, and give it all group spix-feed.
   Only then move it into ``/srv/spix-handoff/copy`` (spix:spix-feed 2770), by rename only, ``READY`` last. Staging
   can write in ``copy/``, so spix treats it as hostile: it never opens, copies into or follows anything there; it only
   removes last night's leftovers without following links and renames its own files in.
3. **pull** (spix-staging): rename the database into its own folder (the same disk, so no second copy), put back its
   saved accounts and check them, take the data across with ``rsync --remove-source-files`` (the files become its own),
   and empty the hand-off.

The database in ``/srv/spix-staging/Index`` stays owned by spix (660, group spix-feed). That is safe only while
``/srv/spix-staging`` is 750 spix-staging and never opened to spix: spix can't reach it to open the file again.
On any failure the staging site stays down and an alert goes to the owner's chat, with fixed words only. It logs counts
only, never an address.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable

from Scripts.ops.platform_backup import COPY, find_zstd, quick_check

LIVE = Path("/srv/spix")
STAGING = Path("/srv/spix-staging")
HANDOFF = Path("/srv/spix-handoff")
FEED_GROUP = "spix-feed"
# Deleted in this order; checked as CHECKED_TABLES.
MEMBER_TABLES = ("app_subscription_events", "app_referrals", "trial_parlays", "trial_users", "parlay_sessions",
                 "app_users")
CHECKED_TABLES = ("app_subscription_events", "app_referrals", "trial_parlays", "trial_users", "parlay_sessions",
                  "app_users")
# The website's other data, by allow-list. Member files (bet_tracker.db, telegram_bot.db, live_feed.db,
# predictions.db, stats_questions/log.db) and production's own (owner_dashboard.db, ops-alerts, logs, backups) never go.
INDEX_FILES = ("documents.sqlite3", "football_data.sqlite3", "game_read_history.sqlite3", "game_read_stats.sqlite3",
               "normalized_*.json", "elo_ratings.json", "fixture_referee_detail.json", "fixture_referee_map.json",
               "referee_profiles.json", "home_wins.json", "league_logos.json", "team_logos.json",
               "variable_dictionary.txt", "graph_epl.pkl", "weight_sweep_results.json", "stats_questions/stats.db")
INDEX_FOLDERS = ("ml_models", "odds_archive", "bookmaker_coverage")
WAIT_SECONDS = 90 * 60
POLL = 60
DATA = re.compile(r"^data-\d{4}-\d{2}-\d{2}$")
STEPS = ("release", "export", "pull")


def _private_write(path: Path, text: str) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.unlink(missing_ok=True)
    with os.fdopen(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as handle:
        handle.write(text)
    os.replace(partial, path)


def _saved(accounts_file: Path) -> dict:
    try:
        return json.loads(accounts_file.read_text())
    except (FileNotFoundError, ValueError):
        return {}


def stagings_accounts(database: Path, accounts_file: Path) -> list[dict]:
    """The staging copy's own accounts, or the ones a failed night saved."""
    if not database.exists():
        return list(_saved(accounts_file).get("accounts", []))
    conn = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute("SELECT * FROM app_users ORDER BY id")]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def _remove_database(path: Path) -> None:
    for name in (path.name, f"{path.name}-journal", f"{path.name}-wal", f"{path.name}-shm"):
        path.with_name(name).unlink(missing_ok=True)


def _copy_for(folder: Path, today: date, *, wait_seconds: int, poll: int, sleep) -> Path | None:
    waited = 0
    while True:
        copies = sorted(path for path in folder.glob("platform-*") if COPY.match(path.name))
        if copies and copies[-1].name.startswith(f"platform-{today.isoformat()}."):
            return copies[-1]
        if waited >= wait_seconds:
            return copies[-1] if copies else None
        sleep(poll)
        waited += poll


def scrub(database: Path) -> None:
    conn = sqlite3.connect(database, isolation_level=None)
    try:
        conn.execute("PRAGMA secure_delete=ON")  # deleted rows are overwritten, not left on free pages
        conn.execute("PRAGMA foreign_keys=OFF")
        present = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        conn.execute("BEGIN IMMEDIATE")
        for table in MEMBER_TABLES:
            if table in present:
                conn.execute(f"DELETE FROM {table}")
        conn.execute("COMMIT")
        if conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal":
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()


def restore(database: Path, accounts: list[dict]) -> None:
    """Staging's own accounts back in, scalar values in real columns only."""
    conn = sqlite3.connect(database, isolation_level=None)
    try:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(app_users)")]
        if not columns:
            return
        conn.execute("BEGIN IMMEDIATE")
        for account in accounts:
            names = [name for name in columns
                     if name in account and isinstance(account[name], (str, int, float, type(None)))]
            conn.execute(f"INSERT INTO app_users ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
                         [account[name] for name in names])
        conn.execute("COMMIT")
    finally:
        conn.close()


def wrong_counts(database: Path, accounts: list[dict]) -> list[str]:
    conn = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        present = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        wrong = []
        for table in CHECKED_TABLES:
            if table not in present:
                continue
            if table == "app_users":
                ids = [row[0] for row in conn.execute("SELECT id FROM app_users ORDER BY id")]
                if ids != sorted(account["id"] for account in accounts):
                    wrong.append(table)
            elif conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]:
                wrong.append(table)
        return wrong
    finally:
        conn.close()


def _data_copies(live: Path, target: Path) -> list[list[str]]:
    # -rt, never -a: no links, owners or modes come across; _seal sets the modes.
    index = live / "Index"
    # "/./" marks where --relative starts the path on the receiving side (pathlib would drop the dot).
    sources = sorted({f"{index}/./{path.relative_to(index)}"
                      for pattern in INDEX_FILES for path in index.glob(pattern) if path.is_file()})
    sources += [f"{index}/./{name}" for name in INDEX_FOLDERS if (index / name).is_dir()]
    commands = []
    if sources:
        commands.append(["rsync", "-rt", "--relative", *sources, f"{target}/Index/"])
    if (live / "Output").is_dir():
        commands.append(["rsync", "-rt", f"{live}/Output/", f"{target}/Output/"])
    return commands


def _seal(path: Path, gid: int, mode: int) -> None:
    os.chown(path, -1, gid, follow_symlinks=False)  # group first: a change of group may clear the setgid bit
    os.chmod(path, mode)


def _seal_tree(folder: Path, gid: int) -> None:
    for path in [folder, *folder.rglob("*")]:
        if path.is_symlink():
            path.unlink()
        else:
            _seal(path, gid, 0o2770 if path.is_dir() else 0o640)


def _empty(folder: Path) -> None:
    """Remove everything in a folder another user can write to, never following a link."""
    if not shutil.rmtree.avoids_symlink_attacks:
        raise RuntimeError("this platform's rmtree can follow links")
    for entry in os.scandir(folder):
        if entry.is_dir(follow_symlinks=False):
            shutil.rmtree(entry.path)
        else:
            os.unlink(entry.path)


def _is_folder(path: Path) -> bool:
    return stat.S_ISDIR(path.lstat().st_mode)


def _same_disk(one: Path, two: Path) -> bool:
    return one.lstat().st_dev == two.lstat().st_dev


def release(*, staging: Path) -> dict:
    index = staging / "Index"
    database, accounts_file = index / "platform.db", index / "staging_accounts.json"
    accounts = stagings_accounts(database, accounts_file)
    _private_write(accounts_file, json.dumps({"rebuilt_at": _saved(accounts_file).get("rebuilt_at"),
                                              "accounts": accounts}, default=str))
    _remove_database(database)  # the 04:30 nightly copy needs the room
    return {"status": "ok", "accounts": len(accounts)}


def export(*, live: Path, handoff: Path, today: date, zstd: str | None, alert: Callable[[str], object],
           sleep: Callable[[float], object], run, feed_gid: int, wait_seconds: int = WAIT_SECONDS,
           poll: int = POLL) -> dict:
    work, copy = handoff / "work", handoff / "copy"
    data_name = f"data-{today.isoformat()}"
    unpacked, data = work / "platform.db", work / data_name

    def fail(status: str, why: str, **extra) -> dict:
        _empty(work)
        alert(f"Spix staging rebuild stopped: {why}. The staging site stays down until the next night's rebuild.")
        return {"status": status, **extra}

    if not (_is_folder(work) and _is_folder(copy)) or not _same_disk(work, copy):
        return fail("not_same_disk", "the hand-off folders are missing or not on one disk")
    if any(path.exists() and path.lstat().st_gid == feed_gid
           for path in (live, live / "Index", live / "Index" / "platform.db", live / "Index" / "backups")):
        return fail("live_side_open", f"a live folder has group {FEED_GROUP}, which staging is in")
    _empty(work)
    _empty(copy)  # last night's leftovers, or anything staging put there

    backup = _copy_for(live / "Index" / "backups", today, wait_seconds=wait_seconds, poll=poll, sleep=sleep)
    if backup is None:
        return fail("no_copy", "there is no nightly copy")
    if backup.name.endswith(".zst"):
        unpacking = subprocess.run([zstd or "zstd", "-d", "-q", "-f", "-o", str(unpacked), str(backup)],
                                   capture_output=True, text=True)
        if unpacking.returncode != 0:
            return fail("unpack_failed", f"{backup.name} would not unpack")
    else:
        shutil.copyfile(backup, unpacked)
    os.chmod(unpacked, 0o600)
    if quick_check(unpacked) != "ok":
        return fail("check_failed", f"{backup.name} failed its check")
    scrub(unpacked)
    wrong = wrong_counts(unpacked, [])
    if wrong:
        return fail("counts_wrong", f"the member tables aren't empty ({', '.join(wrong)})", tables=wrong)

    data.mkdir()
    copied = all(run(command).returncode == 0 for command in _data_copies(live, data))
    if not copied:
        alert("Spix staging rebuild: the website's other data did not all copy. The site starts on what it has.")
    _seal_tree(data, feed_gid)
    _seal(unpacked, feed_gid, 0o660)
    ready = work / "READY"
    _private_write(ready, json.dumps({"data": data_name, "copy": backup.name}))
    _seal(ready, feed_gid, 0o640)
    # Into copy/ by rename only: a rename replaces a link at its destination instead of following it. Something
    # staging put in the way makes it fail, never follow; READY goes last, so pull never takes a half hand-over.
    try:
        os.replace(unpacked, copy / "platform.db")
        os.rename(data, copy / data_name)
        os.replace(ready, copy / "READY")
    except OSError:
        return fail("handover_failed", "something in the hand-off folder was in the way")
    return {"status": "ok", "copy": backup.name, "data_copied": copied}


def pull(*, staging: Path, handoff: Path, run) -> dict:
    copy, index = handoff / "copy", staging / "Index"
    ready, handed = copy / "READY", copy / "platform.db"
    if not (ready.exists() and stat.S_ISREG(ready.lstat().st_mode)
            and handed.exists() and stat.S_ISREG(handed.lstat().st_mode)):
        return {"status": "nothing_ready"}
    data_name = json.loads(ready.read_text()).get("data", "")
    if not DATA.match(data_name):
        return {"status": "nothing_ready"}
    database, accounts_file = index / "platform.db", index / "staging_accounts.json"
    accounts = list(_saved(accounts_file).get("accounts", []))
    _remove_database(database)
    os.replace(handed, database)
    restore(database, accounts)
    wrong = wrong_counts(database, accounts)
    if wrong:
        _remove_database(database)
        return {"status": "counts_wrong", "tables": wrong}
    _private_write(accounts_file, json.dumps({"rebuilt_at": datetime.now(timezone.utc).isoformat(),
                                              "accounts": accounts}, default=str))
    data = copy / data_name
    copied = True
    if (data / "Index").is_dir():
        copied &= run(["rsync", "-rt", "--remove-source-files", f"{data}/Index/", f"{index}/"]).returncode == 0
    if (data / "Output").is_dir():
        copied &= run(["rsync", "-rt", "--delete", "--remove-source-files", f"{data}/Output/",
                       f"{staging}/Output/"]).returncode == 0
    _empty(copy)
    return {"status": "ok", "accounts": len(accounts), "data_copied": copied}


def alert_step(step: str, notify: Callable[[str], object]) -> int:
    if step not in STEPS:
        return 2
    notify(f"Spix staging: the nightly {step} step failed. The staging site stays down until the next night.")
    return 0


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    step = args[0] if args else ""
    if os.geteuid() == 0:
        print("Never as root: each step runs as its own user (D149).", file=sys.stderr)
        return 1
    run = lambda command: subprocess.run(command, capture_output=True, text=True)  # noqa: E731
    if step == "release":
        result = release(staging=STAGING)
    elif step == "pull":
        result = pull(staging=STAGING, handoff=HANDOFF, run=run)
    elif step in ("export", "alert"):
        import grp
        from Scripts.data_platform.services import ops_alerts
        if step == "alert":
            return alert_step(args[1] if len(args) > 1 else "", ops_alerts.notify)
        result = export(live=LIVE, handoff=HANDOFF, today=date.today(), zstd=find_zstd(), alert=ops_alerts.notify,
                        sleep=time.sleep, run=run, feed_gid=grp.getgrnam(FEED_GROUP).gr_gid)
    else:
        print("Usage: python -m Scripts.ops.staging_refresh release|export|pull|alert STEP", file=sys.stderr)
        return 2
    print(json.dumps(result), flush=True)
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
