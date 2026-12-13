"""The staging site's nightly rebuild (tracker D149, task 5): three steps, no root, a scrubbed copy handed over."""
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
        if args[0] == "rsync":  # copy as rsync would, so the pull step sees the files
            *_, source, target = args
            source, target = Path(source.rstrip("/")), Path(target.rstrip("/"))
            if "--relative" in args:
                for item in args[args.index("--relative") + 1:-1]:
                    if item.startswith("--"):
                        continue
                    base, rel = item.split("/./")
                    _copy(Path(base) / rel, target / rel)
            else:
                _copy(source, target)
                if "--remove-source-files" in args:
                    for path in sorted(source.rglob("*"), reverse=True):
                        if path.is_file():
                            path.unlink()
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    def sleep(self, seconds):
        self.seen_old_copy_while_waiting.append((self.staging / "Index" / "platform.db").exists())


def _copy(source: Path, target: Path):
    if source.is_dir():
        for path in source.rglob("*"):
            if path.is_file():
                _copy(path, target / path.relative_to(source))
    elif source.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())


@pytest.fixture
def site(tmp_path):
    live, staging, handoff = tmp_path / "spix", tmp_path / "spix-staging", tmp_path / "spix-handoff"
    (live / "Index").mkdir(parents=True)
    (staging / "Index").mkdir(parents=True)
    (handoff / "work").mkdir(parents=True)
    (handoff / "copy").mkdir()
    feed = next((gid for gid in os.getgroups() if gid != os.getgid()), None)  # stands in for spix-feed
    if feed is None:
        pytest.skip("needs a second group to stand in for spix-feed")
    return {"live": live, "staging": staging, "handoff": handoff, "recorder": Recorder(staging), "alerts": [],
            "feed": feed}


def release(site):
    return staging_refresh.release(staging=site["staging"])


def export(site, **changes):
    recorder = site["recorder"]
    args = dict(live=site["live"], handoff=site["handoff"], today=TONIGHT, zstd=ZSTD, alert=site["alerts"].append,
                sleep=recorder.sleep, wait_seconds=180, poll=60, run=recorder.run, feed_gid=site["feed"])
    args.update(changes)
    return staging_refresh.export(**args)


def pull(site):
    return staging_refresh.pull(staging=site["staging"], handoff=site["handoff"], run=site["recorder"].run)


def night(site, **changes):
    assert release(site)["status"] == "ok"
    result = export(site, **changes)
    if result["status"] != "ok":
        return result
    return pull(site)


def rows(path, table):
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return conn.execute(f"SELECT * FROM {table} ORDER BY id").fetchall()
    finally:
        conn.close()


def test_members_are_scrubbed_and_only_stagings_own_accounts_come_back(site, capsys):
    production_copy(site["live"], TONIGHT)
    old_staging_copy(site["staging"])
    result = night(site)
    assert result["status"] == "ok", result
    database = site["staging"] / "Index" / "platform.db"
    assert [(row[0], row[1], row[2]) for row in rows(database, "app_users")] == STAGING_ACCOUNTS
    for table in ("app_subscription_events", "app_referrals", "trial_users", "trial_parlays", "parlay_sessions"):
        assert rows(database, table) == []
    assert len(rows(database, "match_reads")) == 3  # everything else is production's
    raw = database.read_bytes()
    for trace in (MEMBER.encode(), b"discord-member-id", b"thread-of-member", b"member-hash"):
        assert trace not in raw  # secure_delete: no deleted row lingers on a free page
    assert stat.S_IMODE(database.stat().st_mode) == 0o660  # spix's file; staging writes through the feed group
    assert database.stat().st_gid == site["feed"]
    assert not list((site["handoff"] / "work").iterdir())
    assert not list((site["handoff"] / "copy").iterdir())  # nothing waits in the hand-off
    printed = capsys.readouterr()
    assert "owner-test@example.test" not in printed.out + printed.err and MEMBER not in printed.out + printed.err


def test_the_accounts_file_names_what_was_restored_and_the_guard_accepts_the_site(site):
    production_copy(site["live"], TONIGHT)
    old_staging_copy(site["staging"])
    assert night(site)["status"] == "ok"
    accounts = site["staging"] / "Index" / "staging_accounts.json"
    saved = json.loads(accounts.read_text())
    assert [(row["id"], row["email"]) for row in saved["accounts"]] == [(1, "owner-test@example.test"),
                                                                       (2, "owner-two@example.test")]
    assert datetime.fromisoformat(saved["rebuilt_at"]).tzinfo is not None
    assert stat.S_IMODE(accounts.stat().st_mode) == 0o600
    assert staging_guard._account_problems(site["staging"] / "Index" / "platform.db", accounts) == []


def test_the_old_copy_is_gone_before_it_waits_for_tonights(site):
    production_copy(site["live"], date(2026, 12, 13))  # tonight's isn't there yet
    old_staging_copy(site["staging"])
    assert release(site)["status"] == "ok"
    result = export(site, wait_seconds=120, poll=60)
    assert site["recorder"].seen_old_copy_while_waiting == [False, False]  # the 04:30 copy has room
    assert result["status"] == "ok" and result["copy"] == "platform-2026-12-13.db.zst"  # the backup refused: newest


def test_tonights_copy_is_taken_as_soon_as_it_lands(site):
    production_copy(site["live"], date(2026, 12, 13))
    recorder = site["recorder"]

    def sleep(seconds):
        recorder.sleep(seconds)
        production_copy(site["live"], TONIGHT, reads=5)

    result = night(site, sleep=sleep)
    assert result["status"] == "ok" and len(recorder.seen_old_copy_while_waiting) == 1
    assert len(rows(site["staging"] / "Index" / "platform.db", "match_reads")) == 5


def test_accounts_saved_on_a_failed_night_come_back_the_next(site):
    production_copy(site["live"], TONIGHT)
    old_staging_copy(site["staging"])
    (site["live"] / "Index" / "backups" / f"platform-{TONIGHT.isoformat()}.db.zst").write_bytes(b"broken")
    assert night(site)["status"] == "unpack_failed"
    assert not (site["staging"] / "Index" / "platform.db").exists()
    production_copy(site["live"], TONIGHT)
    assert night(site)["status"] == "ok"
    assert [row[0] for row in rows(site["staging"] / "Index" / "platform.db", "app_users")] == [1, 2]


def test_a_copy_that_fails_its_check_leaves_staging_down_and_alerts(site, monkeypatch):
    production_copy(site["live"], TONIGHT)
    old_staging_copy(site["staging"])
    monkeypatch.setattr(staging_refresh, "quick_check", lambda path: "*** in database main ***")
    result = night(site)
    assert result["status"] == "check_failed" and len(site["alerts"]) == 1 and "staging" in site["alerts"][0]
    assert not (site["staging"] / "Index" / "platform.db").exists()
    assert not list((site["handoff"] / "copy").iterdir())
    assert pull(site)["status"] == "nothing_ready"  # the chain stops; a pull by hand changes nothing


def test_counts_that_dont_match_stop_the_hand_over(site, monkeypatch):
    production_copy(site["live"], TONIGHT)
    old_staging_copy(site["staging"])
    monkeypatch.setattr(staging_refresh, "MEMBER_TABLES", staging_refresh.MEMBER_TABLES[1:])  # one table missed
    result = night(site)
    assert result["status"] == "counts_wrong" and "app_subscription_events" in result["tables"]
    assert len(site["alerts"]) == 1 and not list((site["handoff"] / "copy").iterdir())


def test_no_copy_at_all_alerts(site):
    old_staging_copy(site["staging"])
    result = night(site, wait_seconds=60)
    assert result["status"] == "no_copy" and len(site["alerts"]) == 1


def _tree(folder: Path) -> dict:
    return {str(path): (path.lstat().st_ino, path.lstat().st_size, path.lstat().st_mtime_ns, path.lstat().st_mode)
            for path in [folder, *folder.rglob("*")]}


def test_links_staging_plants_in_the_hand_off_never_reach_productions_files(site):
    # Orchestrator and cyber: copy/ is writable by staging, so spix treats it as hostile and only renames into it.
    production_copy(site["live"], TONIGHT)
    stand_in = site["live"] / "Index" / "platform.db"
    stand_in.write_bytes(b"the live database " * 100)
    (site["live"] / "Index" / "documents.sqlite3").write_text("x")
    before, inode = stand_in.read_bytes(), stand_in.stat().st_ino
    copy = site["handoff"] / "copy"
    for name in ("platform.db", "READY"):
        (copy / name).symlink_to(stand_in)
    (copy / f"data-{TONIGHT.isoformat()}").symlink_to(site["live"] / "Index", target_is_directory=True)
    (copy / "data-2026-12-13").mkdir()
    (copy / "data-2026-12-13" / "platform.db").symlink_to(stand_in)
    live_tree = _tree(site["live"])
    assert release(site)["status"] == "ok"
    assert export(site)["status"] == "ok"
    assert stand_in.read_bytes() == before and stand_in.stat().st_ino == inode
    assert _tree(site["live"]) == live_tree  # nothing in the live tree written, moved or re-moded
    assert not (copy / "platform.db").is_symlink() and not (copy / "READY").is_symlink()
    assert (copy / f"data-{TONIGHT.isoformat()}").is_dir() and not (copy / f"data-{TONIGHT.isoformat()}").is_symlink()
    assert not (copy / "data-2026-12-13").exists()
    assert pull(site)["status"] == "ok" and stand_in.read_bytes() == before


def test_the_hand_off_must_sit_on_the_same_disk(site, monkeypatch):
    production_copy(site["live"], TONIGHT)
    monkeypatch.setattr(staging_refresh, "_same_disk", lambda one, two: False)
    assert release(site)["status"] == "ok"
    result = export(site)
    assert result["status"] == "not_same_disk" and len(site["alerts"]) == 1


def test_a_live_folder_in_the_feed_group_stops_the_export(site):
    production_copy(site["live"], TONIGHT)
    assert release(site)["status"] == "ok"
    result = export(site, feed_gid=(site["live"] / "Index").stat().st_gid)  # as if Index had group spix-feed
    assert result["status"] == "live_side_open" and len(site["alerts"]) == 1
    assert not list((site["handoff"] / "copy").iterdir())


def test_a_hand_over_that_staging_blocks_is_cleaned_up_and_alerted(site, monkeypatch):
    # Cyber: staging can plant a non-empty data-<tonight> between the clean-up and the rename; export must still
    # empty its work folder and alert, not stop with an exception.
    production_copy(site["live"], TONIGHT)
    assert release(site)["status"] == "ok"
    real_rename = os.rename

    def blocked(source, target):
        raise OSError(66, "Directory not empty")

    monkeypatch.setattr(staging_refresh.os, "rename", blocked)
    result = export(site)
    monkeypatch.setattr(staging_refresh.os, "rename", real_rename)
    assert result["status"] == "handover_failed" and len(site["alerts"]) == 1
    assert not list((site["handoff"] / "work").iterdir())
    assert not (site["handoff"] / "copy" / "READY").exists()  # pull won't take a half hand-over


def test_pull_refuses_a_hand_off_whose_counts_are_wrong(site):
    production_copy(site["live"], TONIGHT)
    old_staging_copy(site["staging"])
    assert release(site)["status"] == "ok"
    assert export(site)["status"] == "ok"
    conn = sqlite3.connect(site["handoff"] / "copy" / "platform.db")
    conn.execute("INSERT INTO trial_users VALUES (7, 'someone')")
    conn.commit()
    conn.close()
    result = pull(site)
    assert result["status"] == "counts_wrong" and result["tables"] == ["trial_users"]
    assert not (site["staging"] / "Index" / "platform.db").exists()


def test_the_alert_step_sends_fixed_words_only():
    sent = []
    assert staging_refresh.alert_step("pull", sent.append) == 0
    assert sent == ["Spix staging: the nightly pull step failed. The staging site stays down until the next night."]
    assert staging_refresh.alert_step("anything else; rm", sent.append) == 2 and len(sent) == 1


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
    assert night(site)["status"] == "ok"
    staged = site["staging"] / "Index"
    for name in ("documents.sqlite3", "normalized_EPL_2026_27.json", "home_wins.json", "stats_questions/stats.db"):
        assert (staged / name).exists(), name
    for name in ("bet_tracker.db", "telegram_bot.db", "predictions.db", "owner_dashboard.db",
                 "stats_questions/log.db", "backups"):
        assert not (staged / name).exists(), name
    sources = " ".join(" ".join(call) for call in site["recorder"].calls if call[0] == "rsync")
    assert "--chown" not in sources  # nobody here may give files away
    assert all("-l" not in call and "-a" not in call for call in site["recorder"].calls if call[0] == "rsync")


def test_no_member_file_is_on_the_allow_list():
    listed = " ".join([*staging_refresh.INDEX_FILES, *staging_refresh.INDEX_FOLDERS])
    for name in ("platform", "bet_tracker", "telegram_bot", "live_feed", "predictions.db", "log.db",
                 "owner_dashboard", "ops-alerts", "logs", "backups", "raw_archive", "runner-host", "live.db"):
        assert name not in listed
