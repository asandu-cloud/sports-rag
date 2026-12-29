"""The nightly copy of platform.db on the server and the Mac's copy for development (tracker D115, server-move task 4)."""
import os
import sqlite3
import subprocess
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import pytest

from Scripts.data_platform.services.refresh_coordination import RefreshBusy
from Scripts.ops import dev_copy, platform_backup

GB = 1024 ** 3
ZSTD = platform_backup.find_zstd()
needs_zstd = pytest.mark.skipif(ZSTD is None, reason="no zstd")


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


def run_backup(source, folder, *, day, gate=None, free=100 * GB, alerts=None, zstd=None):
    return platform_backup.backup(source, folder, today=day, gate=gate or Gate(), free_bytes=lambda path: free,
                                  alert=(alerts if alerts is not None else []).append, zstd=zstd or ZSTD)


def unpack(packed: Path, out: Path) -> Path:
    subprocess.run([ZSTD, "-d", "-q", "-f", "-o", str(out), str(packed)], check=True)
    return out


def fake_zstd(tmp_path, *, fail_test=False, log=None) -> str:
    """A zstd that calls the real one, records the folder at its test step, and can fail that step."""
    script = tmp_path / "fake-zstd"
    lines = ["#!/bin/sh", 'for arg in "$@"; do if [ "$arg" = "-t" ]; then']
    if log:
        lines.append(f'  ls "{log[0]}" >> "{log[1]}"')
    if fail_test:
        lines.append("  exit 1")
    lines += ["fi; done", f'exec "{ZSTD}" "$@"']
    script.write_text("\n".join(lines) + "\n")
    script.chmod(0o755)
    return str(script)


@needs_zstd
def test_backup_runs_inside_the_gate_and_refuses_while_the_refresh_runs(tmp_path):
    source, folder = database(tmp_path / "platform.db"), tmp_path / "backups"
    gate = Gate()
    result = run_backup(source, folder, day=date(2026, 12, 7), gate=gate)
    assert result["status"] == "ok" and gate.entered == [{}]  # a reader's gate: the board keeps working
    assert count(unpack(folder / "platform-2026-12-07.db.zst", tmp_path / "restored.db")) == 3
    alerts = []
    busy = run_backup(source, folder, day=date(2026, 12, 8), gate=Gate(busy=True), alerts=alerts)
    assert busy["status"] == "refresh_running" and not list(folder.glob("platform-2026-12-08*"))
    assert alerts == []  # the timer tries again tomorrow; a refresh at 04:30 is not news
    assert not list(folder.glob("*.partial"))


@needs_zstd
def test_tonights_copy_is_compressed_and_passes_both_checks_before_the_older_one_goes(tmp_path):
    source, folder = database(tmp_path / "platform.db"), tmp_path / "backups"
    folder.mkdir()
    for day in ("05", "06"):  # plain copies made before compression
        database(folder / f"platform-2026-12-{day}.db")
    log = tmp_path / "seen-at-zstd-test.txt"
    zstd = fake_zstd(tmp_path, log=(folder, log))
    assert run_backup(source, folder, day=date(2026, 12, 7), zstd=zstd)["status"] == "ok"
    assert "platform-2026-12-06.db" in log.read_text()  # the older copy was still there while tonight's was tested
    assert sorted(path.name for path in folder.iterdir()) == ["platform-2026-12-06.db", "platform-2026-12-07.db.zst"]
    assert run_backup(source, folder, day=date(2026, 12, 8))["status"] == "ok"
    result = run_backup(source, folder, day=date(2026, 12, 9))
    assert sorted(path.name for path in folder.iterdir()) == ["platform-2026-12-08.db.zst",
                                                              "platform-2026-12-09.db.zst"]
    assert result["kept"] == ["platform-2026-12-08.db.zst", "platform-2026-12-09.db.zst"]


@needs_zstd
def test_a_copy_that_fails_either_check_is_dropped_and_the_older_one_kept(tmp_path, monkeypatch):
    source, folder = database(tmp_path / "platform.db"), tmp_path / "backups"
    assert run_backup(source, folder, day=date(2026, 12, 7))["status"] == "ok"
    alerts = []
    result = run_backup(source, folder, day=date(2026, 12, 8), alerts=alerts, zstd=fake_zstd(tmp_path, fail_test=True))
    assert result["status"] == "zstd_test_failed" and len(alerts) == 1 and "previous copy is kept" in alerts[0]
    assert sorted(path.name for path in folder.iterdir()) == ["platform-2026-12-07.db.zst"]
    monkeypatch.setattr(platform_backup, "quick_check", lambda path: "*** in database main ***\nPage 7 never used")
    alerts = []
    result = run_backup(source, folder, day=date(2026, 12, 8), alerts=alerts)
    assert result["status"] == "check_failed" and len(alerts) == 1 and "check" in alerts[0]
    assert sorted(path.name for path in folder.iterdir()) == ["platform-2026-12-07.db.zst"]


@needs_zstd
def test_copies_are_readable_by_spix_alone(tmp_path):
    source, folder = database(tmp_path / "platform.db"), tmp_path / "backups"
    old = os.umask(0o022)
    try:
        assert run_backup(source, folder, day=date(2026, 12, 7))["status"] == "ok"
    finally:
        os.umask(old)
    assert (folder / "platform-2026-12-07.db.zst").stat().st_mode & 0o777 == 0o600


@needs_zstd
def test_partials_left_by_a_crashed_night_are_cleared(tmp_path):
    source, folder = database(tmp_path / "platform.db"), tmp_path / "backups"
    folder.mkdir()
    for name in ("platform-2026-12-05.db.partial", "platform-2026-12-05.db.zst.partial"):
        (folder / name).write_bytes(b"x" * 100)
    assert run_backup(source, folder, day=date(2026, 12, 7))["status"] == "ok"
    assert sorted(path.name for path in folder.iterdir()) == ["platform-2026-12-07.db.zst"]


def test_the_alert_line_follows_the_database_size():
    assert platform_backup.min_free(1) == 15 * GB
    assert platform_backup.min_free(13 * GB) == 15 * GB
    assert platform_backup.min_free(14 * GB) == 16 * GB  # room to unpack a copy for a restore
    assert platform_backup.min_free(40 * GB) == 42 * GB


def test_backup_refuses_and_alerts_when_the_disk_would_fall_below_the_line(tmp_path):
    source, folder = database(tmp_path / "platform.db"), tmp_path / "backups"
    size = source.stat().st_size
    alerts = []
    result = run_backup(source, folder, day=date(2026, 12, 7), free=15 * GB + size - 1, alerts=alerts)
    assert result["status"] == "low_disk" and (not folder.exists() or not list(folder.iterdir()))
    assert len(alerts) == 1 and "15 GB" in alerts[0]
    big = tmp_path / "big.db"
    with big.open("wb") as handle:
        handle.truncate(30 * GB)  # sparse: only its size is read before the refusal
    alerts = []
    result = run_backup(big, folder, day=date(2026, 12, 7), free=30 * GB + 32 * GB - 1, alerts=alerts)
    assert result["status"] == "low_disk" and len(alerts) == 1 and "32 GB" in alerts[0]


@needs_zstd
def test_the_backup_passes_the_line_with_room_to_spare(tmp_path):
    source, folder = database(tmp_path / "platform.db"), tmp_path / "backups"
    size = source.stat().st_size
    assert run_backup(source, folder, day=date(2026, 12, 7), free=15 * GB + size + 1)["status"] == "ok"


def test_no_zstd_means_no_copy_and_an_alert(tmp_path):
    source, folder = database(tmp_path / "platform.db"), tmp_path / "backups"
    alerts = []
    result = platform_backup.backup(source, folder, today=date(2026, 12, 7), gate=Gate(),
                                    free_bytes=lambda path: 100 * GB, alert=alerts.append, zstd=None)
    assert result["status"] == "no_zstd" and len(alerts) == 1 and "zstd" in alerts[0]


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
    names = ["platform-2026-12-12.db", "platform-2026-12-13.db.zst", "platform-2026-12-14.db.zst.partial"]
    assert dev_copy.newest(names) == "platform-2026-12-13.db.zst"
    with pytest.raises(dev_copy.NoCopy):
        dev_copy.newest(["platform-2026-12-07.db.partial", "platform-2026-12-07.db.zst.partial"])


def test_dev_copy_reads_the_servers_listing_with_sizes():
    text = "platform-2026-12-12.db 17000000000\nplatform-2026-12-13.db.zst 1030000000\n"
    assert dev_copy.parse_listing(text) == {"platform-2026-12-12.db": 17_000_000_000,
                                            "platform-2026-12-13.db.zst": 1_030_000_000}


@needs_zstd
def test_the_copys_own_header_says_how_big_it_unpacks(tmp_path):
    source = database(tmp_path / "platform.db", rows=500)
    packed = tmp_path / "platform.db.zst"
    with packed.open("wb") as out:
        subprocess.run([ZSTD, "-3", "-T2", "-q", "-c", str(source)], stdout=out, check=True)
    assert dev_copy.frame_content_size(packed) == source.stat().st_size


class Remote:
    """Stands in for ssh and rsync: lists the server's folder as spix and copies the named file."""

    def __init__(self, folder: Path):
        self.folder, self.calls = folder, []

    def __call__(self, args, **kwargs):
        self.calls.append(args)
        if args[0] == "ssh":
            assert "sudo -n -u spix" in args[-1]  # the copies are 600 and owned by spix
            text = "".join(f"{p.name} {p.stat().st_size}\n" for p in sorted(self.folder.iterdir()))
            return subprocess.CompletedProcess(args, 0, stdout=text, stderr="")
        assert args[0] == "rsync" and "--rsync-path=sudo -n -u spix rsync" in args
        Path(args[-1]).write_bytes((self.folder / args[-2].rsplit("/", 1)[1]).read_bytes())
        return subprocess.CompletedProcess(args, 0)


@needs_zstd
def test_dev_copy_fetches_the_compressed_copy_and_unpacks_it_beside_the_old_one(tmp_path):
    server = tmp_path / "server"
    assert run_backup(database(tmp_path / "live.db", rows=9), server, day=date(2026, 12, 13))["status"] == "ok"
    (tmp_path / "Index").mkdir()
    target = database(tmp_path / "Index" / "platform.db", rows=3)
    remote = Remote(server)
    pull = dev_copy.rsync_pull("ubuntu@spix", str(server), target, run=remote, free_bytes=lambda path: 100 * GB,
                               zstd=ZSTD)
    result = dev_copy.refresh_copy(target, pull=pull, gate=Gate())
    assert result["status"] == "ok" and count(target) == 9
    assert sorted(path.name for path in target.parent.iterdir()) == ["platform.db"]  # nothing left beside it


@needs_zstd
@pytest.mark.parametrize("when", ["before_fetching", "after_fetching"])
def test_dev_copy_refuses_cleanly_when_the_mac_lacks_room(tmp_path, when):
    server = tmp_path / "server"
    assert run_backup(database(tmp_path / "live.db", rows=20000), server, day=date(2026, 12, 13))["status"] == "ok"
    (packed,) = server.iterdir()
    (tmp_path / "Index").mkdir()
    target = database(tmp_path / "Index" / "platform.db", rows=3)
    before = target.read_bytes()
    # Before fetching it needs the .zst, the unpacked copy (guessed from the Mac's copy) and the margin; after,
    # the size the .zst's header gives.
    guess = packed.stat().st_size + target.stat().st_size + dev_copy.MARGIN
    assert dev_copy.frame_content_size(packed) + dev_copy.MARGIN > guess
    free = guess - 1 if when == "before_fetching" else guess
    remote = Remote(server)
    pull = dev_copy.rsync_pull("ubuntu@spix", str(server), target, run=remote, free_bytes=lambda path: free,
                               zstd=ZSTD)
    result = dev_copy.refresh_copy(target, pull=pull, gate=Gate())
    assert result["status"] == "no_room" and target.read_bytes() == before
    assert sorted(path.name for path in target.parent.iterdir()) == ["platform.db"]
    assert [call[0] for call in remote.calls] == (["ssh"] if when == "before_fetching" else ["ssh", "rsync"])


@pytest.mark.skipif(not Path("/usr/bin/rsync").exists(), reason="no system rsync")
def test_dev_copy_rsync_options_work_with_the_macs_old_rsync(tmp_path):
    # macOS ships rsync 2.6.9 (protocol 29): no --info, so --info=progress2 failed the seed (6 Dec).
    source = database(tmp_path / "source.db", rows=7)
    target = database(tmp_path / "target.db", rows=2)
    os.utime(source, (1_700_000_000, 1_700_000_000))  # rsync skips a file whose size and time match
    result = subprocess.run(["/usr/bin/rsync", *dev_copy.RSYNC_OPTIONS, str(source), str(target)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert count(target) == 7


def test_the_runbook_uses_no_rsync_option_the_macs_rsync_lacks():
    lines = (Path(__file__).resolve().parents[2] / "deploy" / "README.md").read_text().splitlines()
    commands = [line for line in lines if line.strip().startswith("rsync ")]
    assert len(commands) >= 7
    assert not [line for line in commands if "--info" in line or "--append-verify" in line]


# The mixed parlays' record (D171): what was picked cannot be rebuilt, so it is copied every night too.
def test_the_parlays_record_is_copied_checked_and_kept_a_week(tmp_path):
    source, folder, alerts = database(tmp_path / "mixed_parlays.sqlite3"), tmp_path / "backups", []
    for day in range(1, 10):
        found = platform_backup.backup_record(source, folder, today=date(2027, 1, day), alert=alerts.append)
    assert found == {"status": "ok", "kept": 7} and alerts == []
    names = sorted(path.name for path in folder.iterdir())
    assert names[0] == "mixed_parlays-2027-01-03.sqlite3" and names[-1] == "mixed_parlays-2027-01-09.sqlite3"
    assert len(names) == 7 and count(folder / names[-1]) == 3
    assert (folder / names[-1]).stat().st_mode & 0o777 == 0o600


def test_no_parlays_record_yet_is_not_a_problem(tmp_path):
    alerts = []
    assert platform_backup.backup_record(tmp_path / "none.sqlite3", tmp_path / "b", today=date(2027, 1, 1),
                                         alert=alerts.append) == {"status": "none"} and alerts == []


def test_a_broken_parlays_record_alerts_and_keeps_the_older_copy(tmp_path):
    source, folder, alerts = database(tmp_path / "mixed_parlays.sqlite3"), tmp_path / "backups", []
    platform_backup.backup_record(source, folder, today=date(2027, 1, 1), alert=alerts.append)
    source.write_bytes(b"not a database, but long enough to look at" * 40)
    assert platform_backup.backup_record(source, folder, today=date(2027, 1, 2), alert=alerts.append)["status"] == "failed"
    assert [path.name for path in folder.iterdir()] == ["mixed_parlays-2027-01-01.sqlite3"] and len(alerts) == 1


def test_the_nightly_run_copies_the_record_even_when_the_big_copy_stands_down(tmp_path, monkeypatch, capsys):
    from Scripts.data_platform.services import ops_alerts

    record = database(tmp_path / "mixed_parlays.sqlite3")
    monkeypatch.setattr(platform_backup, "RECORD", record)
    monkeypatch.setattr(platform_backup, "backup", lambda *a, **k: {"status": "refresh_running"})
    monkeypatch.setattr(ops_alerts, "notify", lambda text: pytest.fail(text))
    assert platform_backup.main(["--folder", str(tmp_path / "b")]) == 0
    assert '"record": {"status": "ok", "kept": 1}' in capsys.readouterr().out
