"""The staging site's nightly rebuild (tracker D149, task 5): a scrubbed copy of last night's database."""
import json
import os
import sqlite3
import stat
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from Scripts.ops import platform_backup, staging_guard, staging_refresh

ZSTD = platform_backup.find_zstd()
pytestmark = pytest.mark.skipif(ZSTD is None, reason="no zstd")
TONIGHT = date(2026, 12, 14)
MEMBER = "member@production.test"
STAGING_ACCOUNTS = [(1, "owner-test@example.test", "hash-one"), (2, "owner-two@example.test", "hash-two")]


def schema(conn):
    conn.executescript("""
        CREATE TABLE app_users (id INTEGER PRIMARY KEY, email TEXT, password_hash TEXT, created_at DATETIME);
        CREATE TABLE app_subscription_events (id INTEGER PRIMARY KEY, user_id INTEGER, raw_json TEXT);
        CREATE TABLE app_referrals (id INTEGER PRIMARY KEY, referrer_id INTEGER);
        CREATE TABLE trial_users (id INTEGER PRIMARY KEY, discord_id TEXT);
        CREATE TABLE trial_parlays (id INTEGER PRIMARY KEY, discord_id TEXT);
        CREATE TABLE parlay_sessions (id INTEGER PRIMARY KEY, thread_id TEXT);
        CREATE TABLE match_reads (id INTEGER PRIMARY KEY, read_json TEXT);
    """)


def production_copy(live: Path, day: date, *, reads=3) -> Path:
    plain = live / "work.db"
    conn = sqlite3.connect(plain)
    schema(conn)
    conn.executemany("INSERT INTO app_users VALUES (?, ?, ?, '2026-10-01 10:00:00')",
                     [(1, MEMBER, "member-hash"), (5, "second@production.test", "hash5")])
    conn.execute(f"INSERT INTO app_subscription_events VALUES (1, 1, '{{\"email\": \"{MEMBER}\"}}')")
    conn.execute("INSERT INTO app_referrals VALUES (1, 1)")
    conn.execute("INSERT INTO trial_users VALUES (1, 'discord-member-id')")
    conn.execute("INSERT INTO trial_parlays VALUES (1, 'discord-member-id')")
    conn.execute("INSERT INTO parlay_sessions VALUES (1, 'thread-of-member')")
    conn.executemany("INSERT INTO match_reads VALUES (?, ?)", [(n, '{"read": %d}' % n) for n in range(reads)])
    conn.commit()
    conn.close()
    folder = live / "Index" / "backups"
    folder.mkdir(parents=True, exist_ok=True)
    packed = folder / f"platform-{day.isoformat()}.db.zst"
    with packed.open("wb") as out:
        subprocess.run([ZSTD, "-q", "-c", str(plain)], stdout=out, check=True)
    plain.unlink()
    return packed


def old_staging_copy(staging: Path) -> Path:
    path = staging / "Index" / "platform.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    schema(conn)
    conn.executemany("INSERT INTO app_users VALUES (?, ?, ?, '2026-12-13 12:00:00')", STAGING_ACCOUNTS)
    conn.commit()
    conn.close()
    return path


class Recorder:
    def __init__(self, staging: Path):
        self.staging, self.calls, self.seen_old_copy_while_waiting = staging, [], []

    def run(self, args, **kwargs):
        self.calls.append(list(args))
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    def sleep(self, seconds):
        self.seen_old_copy_while_waiting.append((self.staging / "Index" / "platform.db").exists())


@pytest.fixture
def site(tmp_path):
    live, staging, work = tmp_path / "spix", tmp_path / "spix-staging", tmp_path / "spix-staging-work"
    (live / "Index").mkdir(parents=True)
    staging.mkdir()
    work.mkdir(mode=0o700)
    return {"live": live, "staging": staging, "work": work, "recorder": Recorder(staging), "alerts": [],
            "chowned": []}


def rebuild(site, **changes):
    recorder = site["recorder"]
    args = dict(live=site["live"], staging=site["staging"], work=site["work"], today=TONIGHT, run=recorder.run,
                zstd=ZSTD, chown=site["chowned"].append, alert=site["alerts"].append, sleep=recorder.sleep,
                wait_seconds=180, poll=60)
    args.update(changes)
    return staging_refresh.rebuild(**args)


def rows(path, table):
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return conn.execute(f"SELECT * FROM {table} ORDER BY id").fetchall()
    finally:
        conn.close()


def test_members_are_scrubbed_and_only_stagings_own_accounts_come_back(site, capsys):
    production_copy(site["live"], TONIGHT)
    old_staging_copy(site["staging"])
    result = rebuild(site)
    assert result["status"] == "ok", result
    database = site["staging"] / "Index" / "platform.db"
    assert [(row[0], row[1], row[2]) for row in rows(database, "app_users")] == STAGING_ACCOUNTS
    for table in ("app_subscription_events", "app_referrals", "trial_users", "trial_parlays", "parlay_sessions"):
        assert rows(database, table) == []
    assert len(rows(database, "match_reads")) == 3  # everything else is production's
    raw = database.read_bytes()
    for trace in (MEMBER.encode(), b"discord-member-id", b"thread-of-member", b"member-hash"):
        assert trace not in raw  # secure_delete: no deleted row lingers on a free page
    assert database in site["chowned"] and stat.S_IMODE(database.stat().st_mode) == 0o600
    assert not list(site["work"].iterdir())  # nothing unscrubbed is left behind
    printed = capsys.readouterr()
    assert "owner-test@example.test" not in printed.out + printed.err and MEMBER not in printed.out + printed.err


def test_the_accounts_file_names_what_was_restored_and_the_guard_accepts_the_site(site):
    production_copy(site["live"], TONIGHT)
    old_staging_copy(site["staging"])
    assert rebuild(site)["status"] == "ok"
    accounts = site["staging"] / "Index" / "staging_accounts.json"
    saved = json.loads(accounts.read_text())
    assert [(row["id"], row["email"]) for row in saved["accounts"]] == [(1, "owner-test@example.test"),
                                                                       (2, "owner-two@example.test")]
    assert datetime.fromisoformat(saved["rebuilt_at"]).tzinfo is not None
    assert stat.S_IMODE(accounts.stat().st_mode) == 0o600 and accounts in site["chowned"]
    assert staging_guard._account_problems(site["staging"] / "Index" / "platform.db", accounts) == []


def test_the_website_is_stopped_first_and_started_last(site):
    production_copy(site["live"], TONIGHT)
    old_staging_copy(site["staging"])
    rebuild(site)
    calls = site["recorder"].calls
    assert calls[0] == ["systemctl", "stop", "spix-staging-website"]
    assert calls[-1] == ["systemctl", "start", "spix-staging-website"]


def test_the_old_copy_is_gone_before_it_waits_for_tonights(site):
    production_copy(site["live"], date(2026, 12, 13))  # tonight's isn't there yet
    old_staging_copy(site["staging"])
    result = rebuild(site, wait_seconds=120, poll=60)
    assert site["recorder"].seen_old_copy_while_waiting == [False, False]  # the 04:30 copy has room
    assert result["status"] == "ok" and result["copy"] == "platform-2026-12-13.db.zst"  # the backup refused: newest


def test_tonights_copy_is_taken_as_soon_as_it_lands(site):
    production_copy(site["live"], date(2026, 12, 13))
    recorder = site["recorder"]

    def sleep(seconds):
        recorder.sleep(seconds)
        production_copy(site["live"], TONIGHT, reads=5)

    result = rebuild(site, sleep=sleep)
    assert result["copy"] == "platform-2026-12-14.db.zst" and len(recorder.seen_old_copy_while_waiting) == 1
    assert len(rows(site["staging"] / "Index" / "platform.db", "match_reads")) == 5


def test_accounts_saved_on_a_failed_night_come_back_the_next(site):
    production_copy(site["live"], TONIGHT)
    old_staging_copy(site["staging"])
    (site["live"] / "Index" / "backups" / f"platform-{TONIGHT.isoformat()}.db.zst").write_bytes(b"broken")
    assert rebuild(site)["status"] == "unpack_failed"
    assert not (site["staging"] / "Index" / "platform.db").exists()
    production_copy(site["live"], TONIGHT)
    assert rebuild(site)["status"] == "ok"
    assert [row[0] for row in rows(site["staging"] / "Index" / "platform.db", "app_users")] == [1, 2]


def test_a_copy_that_fails_its_check_leaves_staging_down_and_alerts(site, monkeypatch):
    production_copy(site["live"], TONIGHT)
    old_staging_copy(site["staging"])
    monkeypatch.setattr(staging_refresh, "quick_check", lambda path: "*** in database main ***")
    result = rebuild(site)
    assert result["status"] == "check_failed" and len(site["alerts"]) == 1 and "staging" in site["alerts"][0]
    assert ["systemctl", "start", "spix-staging-website"] not in site["recorder"].calls
    assert not (site["staging"] / "Index" / "platform.db").exists() and not list(site["work"].iterdir())


def test_counts_that_dont_match_stop_the_hand_over(site, monkeypatch):
    production_copy(site["live"], TONIGHT)
    old_staging_copy(site["staging"])
    monkeypatch.setattr(staging_refresh, "MEMBER_TABLES", staging_refresh.MEMBER_TABLES[1:])  # one table missed
    result = rebuild(site)
    assert result["status"] == "counts_wrong" and "app_subscription_events" in result["tables"]
    assert len(site["alerts"]) == 1 and ["systemctl", "start", "spix-staging-website"] not in site["recorder"].calls
    assert not (site["staging"] / "Index" / "platform.db").exists() and not list(site["work"].iterdir())


def test_no_copy_at_all_alerts(site):
    old_staging_copy(site["staging"])
    result = rebuild(site, wait_seconds=60)
    assert result["status"] == "no_copy" and len(site["alerts"]) == 1


def test_the_websites_other_data_is_copied_by_allow_list(site):
    index = site["live"] / "Index"
    for name in ("documents.sqlite3", "normalized_EPL_2026_27.json", "home_wins.json", "bet_tracker.db",
                 "telegram_bot.db", "predictions.db", "owner_dashboard.db"):
        (index / name).write_text("x")
    (index / "stats_questions").mkdir()
    (index / "stats_questions" / "stats.db").write_text("x")
    (index / "stats_questions" / "log.db").write_text("x")
    production_copy(site["live"], TONIGHT)
    old_staging_copy(site["staging"])
    assert rebuild(site)["status"] == "ok"
    rsyncs = [call for call in site["recorder"].calls if call[0] == "rsync"]
    assert rsyncs and all("--chown=spix-staging:spix-staging" in call for call in rsyncs)
    sources = " ".join(" ".join(call) for call in rsyncs)
    for name in ("documents.sqlite3", "normalized_EPL_2026_27.json", "home_wins.json", "stats_questions/stats.db"):
        assert f"Index/./{name}" in sources
    for name in ("bet_tracker.db", "telegram_bot.db", "predictions.db", "owner_dashboard.db", "log.db", "backups",
                 "platform.db"):
        assert name not in sources


def test_no_member_file_is_on_the_allow_list():
    listed = " ".join([*staging_refresh.INDEX_FILES, *staging_refresh.INDEX_FOLDERS])
    for name in ("platform", "bet_tracker", "telegram_bot", "live_feed", "predictions.db", "log.db",
                 "owner_dashboard", "ops-alerts", "logs", "backups", "raw_archive", "runner-host", "live.db"):
        assert name not in listed
