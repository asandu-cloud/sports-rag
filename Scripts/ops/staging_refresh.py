"""Rebuild the staging site's database and data every night (tracker D149, task 5).

    sudo /srv/spix/.venv/bin/python -B -m Scripts.ops.staging_refresh

Run by ``spix-staging-refresh.timer`` at 04:20 as root, from production's code in ``/srv/spix``: root never runs the
staging branch's unreleased code. Staging never holds an unscrubbed byte:
1. stop the staging website; save its own test accounts (the ``app_users`` rows of the old staging copy, or the saved
   file when a failed night left no copy) to ``Index/staging_accounts.json`` (600, owned by spix-staging), then delete
   the old copy, so the 04:30 nightly copy has its room;
2. wait for tonight's nightly copy (up to 90 minutes), or take the newest one if the backup refused;
3. unpack it into a folder only root can open, and run ``quick_check``;
4. scrub it on one connection with ``secure_delete`` on: empty the six member tables, then put back only the saved
   accounts;
5. check each of the six tables holds exactly that, and stop with an alert if not;
6. only then hand the file to spix-staging, move it into place, copy the website's other data by allow-list, and
   start the website.
On any failure the staging site stays down, the work folder is emptied, and an alert goes to the owner's chat. It logs
counts only, never an address.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable

from Scripts.ops.platform_backup import COPY, find_zstd, quick_check

LIVE = Path("/srv/spix")
STAGING = Path("/srv/spix-staging")
WORK = Path("/srv/spix-staging-work")
USER = "spix-staging"
WEBSITE = "spix-staging-website"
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
    """The old staging copy's own accounts, or the ones a failed night saved."""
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


def scrub(database: Path, accounts: list[dict]) -> None:
    conn = sqlite3.connect(database, isolation_level=None)
    try:
        conn.execute("PRAGMA secure_delete=ON")  # deleted rows are overwritten, not left on free pages
        conn.execute("PRAGMA foreign_keys=OFF")
        present = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        conn.execute("BEGIN IMMEDIATE")
        for table in MEMBER_TABLES:
            if table in present:
                conn.execute(f"DELETE FROM {table}")
        if accounts and "app_users" in present:
            columns = [row[1] for row in conn.execute("PRAGMA table_info(app_users)")]
            for account in accounts:
                names = [name for name in columns if name in account]
                conn.execute(f"INSERT INTO app_users ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
                             [account[name] for name in names])
        conn.execute("COMMIT")
        if conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal":
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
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


def _data_copies(live: Path, staging: Path) -> list[list[str]]:
    index = live / "Index"
    # "/./" marks where --relative starts the path on the staging side (pathlib would drop the dot).
    sources = sorted({f"{index}/./{path.relative_to(index)}"
                      for pattern in INDEX_FILES for path in index.glob(pattern) if path.is_file()})
    sources += [f"{index}/./{name}" for name in INDEX_FOLDERS if (index / name).is_dir()]
    owner = [f"--chown={USER}:{USER}", "--chmod=D750,F640"]
    commands = []
    if sources:
        commands.append(["rsync", "-a", "--relative", *owner, *sources, f"{staging}/Index/"])
    if (live / "Output").is_dir():
        commands.append(["rsync", "-a", "--delete", *owner, f"{live}/Output/", f"{staging}/Output/"])
    return commands


def rebuild(*, live: Path, staging: Path, work: Path, today: date, run, zstd: str | None,
            chown: Callable[[Path], object], alert: Callable[[str], object], sleep: Callable[[float], object],
            wait_seconds: int = WAIT_SECONDS, poll: int = POLL) -> dict:
    index = staging / "Index"
    database, accounts_file, unpacked = index / "platform.db", index / "staging_accounts.json", work / "platform.db"

    def fail(status: str, why: str, **extra) -> dict:
        _remove_database(unpacked)
        alert(f"Spix staging rebuild stopped: {why}. The staging site stays down until the next night's rebuild.")
        return {"status": status, **extra}

    run(["systemctl", "stop", WEBSITE])
    index.mkdir(parents=True, exist_ok=True)
    accounts = stagings_accounts(database, accounts_file)
    _private_write(accounts_file, json.dumps({"rebuilt_at": _saved(accounts_file).get("rebuilt_at"),
                                              "accounts": accounts}, default=str))
    chown(accounts_file)
    _remove_database(database)  # the 04:30 nightly copy needs the room
    _remove_database(unpacked)

    copy = _copy_for(live / "Index" / "backups", today, wait_seconds=wait_seconds, poll=poll, sleep=sleep)
    if copy is None:
        return fail("no_copy", "there is no nightly copy")
    if copy.name.endswith(".zst"):
        unpacking = subprocess.run([zstd or "zstd", "-d", "-q", "-f", "-o", str(unpacked), str(copy)],
                                   capture_output=True, text=True)
        if unpacking.returncode != 0:
            return fail("unpack_failed", f"{copy.name} would not unpack")
    else:
        shutil.copyfile(copy, unpacked)
    os.chmod(unpacked, 0o600)
    check = quick_check(unpacked)
    if check != "ok":
        return fail("check_failed", f"{copy.name} failed its check")
    scrub(unpacked, accounts)
    wrong = wrong_counts(unpacked, accounts)
    if wrong:
        return fail("counts_wrong", f"the member tables don't hold what they should ({', '.join(wrong)})",
                    tables=wrong)

    os.replace(unpacked, database)
    chown(database)
    _private_write(accounts_file, json.dumps({"rebuilt_at": datetime.now(timezone.utc).isoformat(),
                                              "accounts": accounts}, default=str))
    chown(accounts_file)
    copied = all(run(command).returncode == 0 for command in _data_copies(live, staging))
    if not copied:
        alert("Spix staging rebuild: the website's other data did not all copy. The site starts on what it has.")
    run(["systemctl", "start", WEBSITE])
    return {"status": "ok", "copy": copy.name, "accounts": len(accounts), "data_copied": copied}


def main() -> int:
    if os.geteuid() != 0:
        print("Run it as root (the spix-staging-refresh unit does).", file=sys.stderr)
        return 1
    from Scripts.data_platform.services import ops_alerts
    result = rebuild(live=LIVE, staging=STAGING, work=WORK, today=date.today(),
                     run=lambda args: subprocess.run(args, capture_output=True, text=True), zstd=find_zstd(),
                     chown=lambda path: shutil.chown(path, USER, USER), alert=ops_alerts.notify, sleep=time.sleep)
    print(json.dumps(result), flush=True)
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
