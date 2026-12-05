"""The nightly copy of platform.db on the server and the Mac's copy for development (tracker D115, server-move task 4)."""
import sqlite3
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import pytest

from Scripts.data_platform.services.refresh_coordination import RefreshBusy
from Scripts.ops import dev_copy, platform_backup

GB = 1024 ** 3


def database(path: Path, rows=3) -> Path:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE IF NOT EXISTS t (n INTEGER)")
    conn.execute("DELETE FROM t")
    conn.executemany("INSERT INTO t VALUES (?)", [(n,) for n in range(rows)])
    conn.commit()
    conn.close()
    return path


def count(path: Path) -> int:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return conn.execute("SELECT COUNT(*) FROM t").fetchone()[0]
    finally:
        conn.close()


class Gate:
    def __init__(self, busy=False):
        self.busy, self.entered, self.inside = busy, [], False

    @contextmanager
    def __call__(self, **kwargs):
        if self.busy:
            raise RefreshBusy("refresh running")
        self.entered.append(kwargs)
        self.inside = True
        try:
            yield
        finally:
            self.inside = False


def run_backup(source, folder, *, day, gate=None, free=100 * GB, alerts=None):
    return platform_backup.backup(source, folder, today=day, gate=gate or Gate(), free_bytes=lambda path: free,
                                  alert=(alerts if alerts is not None else []).append)


def test_backup_runs_inside_the_gate_and_refuses_while_the_refresh_runs(tmp_path):
    source, folder = database(tmp_path / "platform.db"), tmp_path / "backups"
    gate = Gate()
    result = run_backup(source, folder, day=date(2026, 12, 7), gate=gate)
    assert result["status"] == "ok" and gate.entered == [{}]  # a reader's gate: the board keeps working
    assert count(folder / "platform-2026-12-07.db") == 3
    alerts = []
    busy = run_backup(source, folder, day=date(2026, 12, 8), gate=Gate(busy=True), alerts=alerts)
    assert busy["status"] == "refresh_running" and not (folder / "platform-2026-12-08.db").exists()
    assert alerts == []  # the timer tries again tomorrow; a refresh at 04:30 is not news
    assert not list(folder.glob("*.partial"))


def test_backup_keeps_the_newest_two_and_checks_each_copy(tmp_path, monkeypatch):
    source, folder = database(tmp_path / "platform.db"), tmp_path / "backups"
    for day in (date(2026, 12, 5), date(2026, 12, 6), date(2026, 12, 7)):
        assert run_backup(source, folder, day=day)["status"] == "ok"
    assert sorted(path.name for path in folder.iterdir()) == ["platform-2026-12-06.db", "platform-2026-12-07.db"]
    monkeypatch.setattr(platform_backup, "quick_check", lambda path: "*** in database main ***\nPage 7 never used")
    alerts = []
    result = run_backup(source, folder, day=date(2026, 12, 8), alerts=alerts)
    assert result["status"] == "check_failed" and len(alerts) == 1 and "check" in alerts[0]
    assert sorted(path.name for path in folder.iterdir()) == ["platform-2026-12-07.db"]  # the bad copy is gone


def test_backup_refuses_and_alerts_when_the_disk_would_fall_below_15_gb(tmp_path):
    source, folder = database(tmp_path / "platform.db"), tmp_path / "backups"
    size = source.stat().st_size
    alerts = []
    result = run_backup(source, folder, day=date(2026, 12, 7), free=15 * GB + size - 1, alerts=alerts)
    assert result["status"] == "low_disk" and (not folder.exists() or not list(folder.iterdir()))
    assert len(alerts) == 1 and "15 GB" in alerts[0]
    assert run_backup(source, folder, day=date(2026, 12, 7), free=15 * GB + size + 1)["status"] == "ok"


def test_dev_copy_swaps_in_one_rename_and_leaves_readers_working(tmp_path):
    target = database(tmp_path / "platform.db", rows=3)
    reader = sqlite3.connect(f"file:{target}?mode=ro", uri=True)
    reader.execute("BEGIN")
    assert reader.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 3
    fresh = database(tmp_path / "fresh.db", rows=5)
    gate = Gate()

    def pull(incoming):
        assert gate.inside is False  # the long download runs outside the gate
        incoming.write_bytes(fresh.read_bytes())

    result = dev_copy.refresh_copy(target, pull=pull, gate=gate)
    assert result["status"] == "ok" and gate.entered == [{"writer": True, "wait_seconds": 60}]
    assert count(target) == 5
    assert reader.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 3  # the open reader keeps the old file
    reader.close()
    assert not (tmp_path / "platform.db.incoming").exists()


def test_a_failed_check_leaves_the_old_copy_in_place(tmp_path):
    target = database(tmp_path / "platform.db", rows=3)
    before = target.read_bytes()
    result = dev_copy.refresh_copy(target, pull=lambda incoming: incoming.write_bytes(b"not a database" * 100),
                                   gate=Gate())
    assert result["status"] == "check_failed" and target.read_bytes() == before
    assert not (tmp_path / "platform.db.incoming").exists()


def test_dev_copy_never_swaps_over_a_hot_journal_or_while_a_writer_is_busy(tmp_path):
    target = database(tmp_path / "platform.db", rows=3)
    fresh = database(tmp_path / "fresh.db", rows=5)
    pull = lambda incoming: incoming.write_bytes(fresh.read_bytes())  # noqa: E731
    (tmp_path / "platform.db-journal").write_bytes(b"x")
    assert dev_copy.refresh_copy(target, pull=pull, gate=Gate())["status"] == "journal_present"
    (tmp_path / "platform.db-journal").unlink()
    assert dev_copy.refresh_copy(target, pull=pull, gate=Gate(busy=True))["status"] == "busy"
    assert count(target) == 3 and not (tmp_path / "platform.db.incoming").exists()


def test_dev_copy_picks_the_newest_nightly_copy():
    names = ["platform-2026-12-06.db", "platform-2026-12-07.db", "platform-2026-12-07.db.partial", "notes.txt"]
    assert dev_copy.newest(names) == "platform-2026-12-07.db"
    with pytest.raises(dev_copy.NoCopy):
        dev_copy.newest(["platform-2026-12-07.db.partial"])
