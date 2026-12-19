"""Spix's picks phase 0, task 1 (D156): the live job keeps every named line-up, with when it was seen, in its own
file. No extra request: the answers are the ones the job already asks for."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from Scripts.tests.data_platform.test_live_feed import KICKOFF, answer

BEFORE = KICKOFF - timedelta(minutes=40)


def named(event_id="100", status="NS", bench_extra=None, coach="Moyes"):
    row = answer(event_id, status=status, minute=None, lineups=True)
    for side in row["lineups"]:
        side["formation"] = "4-4-2"
        side["coach"] = {"name": coach}
        side["substitutes"] = [{"player": {"id": 50, "name": "S50"}}] + (bench_extra or [])
    return row


def archive(tmp_path):
    from data_platform.services.lineup_archive import LineupArchive

    return LineupArchive(tmp_path / "lineups.sqlite3")


def test_first_named_elevens_are_version_one(tmp_path):
    store = archive(tmp_path)
    assert store.record([named()], BEFORE) == 1
    [found] = store.versions("100")
    assert found["version"] == 1 and found["seen_at"] == BEFORE.isoformat()
    assert found["kickoff_utc"] == KICKOFF.isoformat() and found["status_short"] == "NS"
    assert (found["home_team_id"], found["away_team_id"]) == (1, 2)
    assert len(found["sides"]["home"]["start_xi"]) == 11 and found["sides"]["away"]["coach"] == "Moyes"


def test_same_elevens_are_not_stored_twice(tmp_path):
    store = archive(tmp_path)
    store.record([named()], BEFORE)
    assert store.record([named(status="1H")], KICKOFF + timedelta(minutes=5)) == 0
    assert len(store.versions("100")) == 1


def test_a_changed_eleven_is_a_new_version(tmp_path):
    store = archive(tmp_path)
    store.record([named()], BEFORE)
    late = named()
    late["lineups"][0]["startXI"][3] = {"player": {"id": 99, "name": "P99"}}
    assert store.record([late], BEFORE + timedelta(minutes=15)) == 1
    first, second = store.versions("100")
    assert (first["version"], second["version"]) == (1, 2)
    assert 99 in [p["api_player_id"] for p in second["sides"]["home"]["start_xi"]]
    assert 99 not in [p["api_player_id"] for p in first["sides"]["home"]["start_xi"]]


def test_same_players_in_another_order_are_not_a_new_version(tmp_path):
    store = archive(tmp_path)
    store.record([named(bench_extra=[{"player": {"id": 51, "name": "S51"}}])], BEFORE)
    shuffled = named(bench_extra=[{"player": {"id": 51, "name": "S51"}}])
    for side in shuffled["lineups"]:
        side["startXI"].reverse()
        side["substitutes"].reverse()
    assert store.record([shuffled], BEFORE + timedelta(minutes=10)) == 0
    assert len(store.versions("100")) == 1


def test_no_new_version_once_the_match_has_started(tmp_path):
    store = archive(tmp_path)
    store.record([named()], BEFORE)
    played = named(status="1H")
    played["lineups"][0]["startXI"][3] = {"player": {"id": 99, "name": "P99"}}
    assert store.record([played], KICKOFF + timedelta(minutes=20)) == 0
    assert len(store.versions("100")) == 1


def test_elevens_first_seen_after_kickoff_are_kept(tmp_path):
    store = archive(tmp_path)
    assert store.record([named(status="1H")], KICKOFF + timedelta(minutes=3)) == 1
    [found] = store.versions("100")
    assert found["status_short"] == "1H"


def test_half_named_is_not_stored(tmp_path):
    store = archive(tmp_path)
    row = named()
    row["lineups"] = row["lineups"][:1]
    assert store.record([row, answer("101", status="NS")], BEFORE) == 0
    assert store.versions("100") == [] and store.versions("101") == []


def test_archive_failure_never_stops_the_poller(tmp_path):
    from data_platform.services.live_feed import Feed

    class Broken:
        def record(self, rows, now):
            raise RuntimeError("disk full")

    feed = Feed(tmp_path / "live.db", archive=Broken())
    feed.save([named()], BEFORE)
    assert feed.latest(["100"])["100"]["row"]["lineups_confirmed"] is True
    feed.close()


def test_the_feed_hands_answers_to_the_archive(tmp_path):
    from data_platform.services.live_feed import Feed

    store = archive(tmp_path)
    feed = Feed(tmp_path / "live.db", archive=store)
    feed.save([named()], BEFORE)
    assert len(store.versions("100")) == 1
    feed.close()


def test_kill_switch(monkeypatch):
    from data_platform.services import lineup_archive

    monkeypatch.delenv("SPIX_LINEUPS_ARCHIVE", raising=False)
    assert lineup_archive.enabled()
    for value in ("off", " OFF "):
        monkeypatch.setenv("SPIX_LINEUPS_ARCHIVE", value)
        assert not lineup_archive.enabled()


def test_the_job_builds_its_feed_with_the_archive_unless_switched_off(monkeypatch, tmp_path):
    from data_platform.services import lineup_archive, live_feed

    monkeypatch.setenv("SPIX_LIVE_FEED_DB", str(tmp_path / "live.db"))
    monkeypatch.setenv("SPIX_LINEUPS_DB", str(tmp_path / "lineups.sqlite3"))
    monkeypatch.delenv("SPIX_LINEUPS_ARCHIVE", raising=False)
    feed = live_feed.job_feed()
    assert isinstance(feed.archive, lineup_archive.LineupArchive)
    assert feed.archive.path == tmp_path / "lineups.sqlite3"
    feed.close()
    monkeypatch.setenv("SPIX_LINEUPS_ARCHIVE", "off")
    feed = live_feed.job_feed()
    assert feed.archive is None
    feed.close()
