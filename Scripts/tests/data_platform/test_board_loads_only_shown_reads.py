"""The board unpacks only the reads it can show, and answers exactly as before (tracker D148).

The worker keeps every version of a read (about 13 a match by kickoff, each about 0.9 MB of JSON). The board shows one
per match now and one as it stood at kickoff, so loading the rest only cost time and memory.
"""
from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from Scripts.tests.data_platform.test_match_read_api import _client, _market_result, _release, _save, _service

NOW = datetime(2026, 9, 6, 12, 30, tzinfo=timezone.utc)
DAY = date(2026, 9, 6)


def _stored(service, fixture_id, versions, *, kickoff="2026-09-06T15:00:00Z", league="EPL"):
    """Save and release one read per (stage, evaluated_at[, kickoff]); return their ids in order."""
    ids = []
    for version in versions:
        stage, evaluated_at, *moved = version
        result = _market_result(fixture_id=fixture_id, kickoff=moved[0] if moved else kickoff, league=league)
        saved = _save(service, result, thesis=f"{fixture_id} {stage} {evaluated_at}", stage=stage,
                      evaluated_at=evaluated_at)
        _release(service, saved)
        ids.append(saved["id"])
    return ids


@pytest.fixture
def board(settings, engine, session_factory, monkeypatch):
    """Three matches: one to come with many versions, one started, and one moved to a later kickoff."""
    monkeypatch.setenv("SPIX_BEFORE_KICKOFF", "on")
    monkeypatch.delenv("SPIX_LIVE_STATUS", raising=False)
    service = _service(session_factory)
    later = _stored(service, "fixture-later", [("pre_match", f"2026-09-06T{h}:00:00Z") for h in ("09", "10", "11")]
                    + [("confirmed_lineups", "2026-09-06T12:00:00Z"), ("confirmed_lineups", "2026-09-06T12:15:00Z")])
    started = _stored(service, "fixture-started", [
        ("pre_match", "2026-09-06T09:30:00Z"), ("pre_match", "2026-09-06T10:15:00Z"),
        ("confirmed_lineups", "2026-09-06T10:40:00Z"), ("confirmed_lineups", "2026-09-06T11:20:00Z"),
    ], kickoff="2026-09-06T11:00:00Z")
    moved = _stored(service, "fixture-moved", [
        ("pre_match", "2026-09-06T08:00:00Z", "2026-09-06T10:00:00Z"),
        ("pre_match", "2026-09-06T09:00:00Z", "2026-09-06T17:00:00Z"),
        ("pre_match", "2026-09-06T12:00:00Z", "2026-09-06T17:00:00Z"),
    ])
    _stored(service, "fixture-laliga", [("pre_match", "2026-09-06T11:45:00Z"), ("pre_match", "2026-09-06T12:10:00Z")],
            league="LaLiga")
    return {"service": service, "later": later, "started": started, "moved": moved, "client": _client(monkeypatch, service)}


@pytest.fixture
def unpacked(monkeypatch):
    """The ids of every read unpacked whole (its JSON, picks and packages)."""
    from data_platform.repositories import match_reads as repo

    ids, real = [], repo._read_to_dict
    monkeypatch.setattr(repo, "_read_to_dict", lambda session, read: ids.append(int(read.id)) or real(session, read))
    return ids


def _every_version(service, *, league, target_date):
    return service.list_delivered_for_matchday(league=league, target_date=target_date, surface="website")


def test_a_league_board_unpacks_only_the_reads_it_can_show(board, unpacked):
    from web_app.routers import match_reads as router

    reads = router._load_matchday_reads(board["service"], league="EPL", target_date=DAY)

    later, started, moved = board["later"], board["started"], board["moved"]
    assert sorted(unpacked) == sorted(read["id"] for read in reads)
    assert {i for i in unpacked if i in later} == {later[-1]}  # the newest confirmed line-ups read
    assert {i for i in unpacked if i in started} == {started[-1], started[2]}  # newest, and newest before 11:00
    # Moved from 10:00 to 17:00: the first version alone carries the kickoff the store lists the match under.
    assert {moved[-1], moved[0]} <= set(unpacked)
    assert len(unpacked) < len(later + started + moved)


def test_the_kept_reads_come_in_the_order_the_store_lists_them(board):
    from web_app.routers import match_reads as router

    reads = router._load_matchday_reads(board["service"], league="EPL", target_date=DAY)
    every = [read["id"] for read in _every_version(board["service"], league="EPL", target_date=DAY)]
    assert [read["id"] for read in reads] == [i for i in every if i in {read["id"] for read in reads}]


def test_a_kept_read_is_the_same_whole_read_as_before(board):
    from web_app.routers import match_reads as router

    every = {read["id"]: read for read in _every_version(board["service"], league="EPL", target_date=DAY)}
    for read in router._load_matchday_reads(board["service"], league="EPL", target_date=DAY):
        assert read == every[read["id"]]


@pytest.mark.parametrize("path", ["/api/match-reads/EPL/2026-09-06", "/api/match-reads/LaLiga/2026-09-06",
                                  "/api/match-reads/best/2026-09-06"])
def test_the_board_answers_exactly_as_when_it_loaded_every_version(board, monkeypatch, path):
    from web_app.routers import match_reads as router

    monkeypatch.setattr(router, "_utc_now", lambda: NOW)
    now = board["client"].get(path)
    monkeypatch.setattr(router, "_load_matchday_reads", _every_version)
    before = board["client"].get(path)

    assert now.status_code == before.status_code == 200
    assert now.json() == before.json()
    assert now.json().get("cards") or now.json().get("before_kickoff") or path.endswith("best/2026-09-06")


@pytest.mark.parametrize("at", ["2026-09-06T10:30:00Z", "2026-09-06T12:30:00Z", "2026-09-06T18:00:00Z"])
def test_what_shows_now_and_at_kickoff_is_unchanged(board, at):
    """The Fixtures tab, the home page's wins and the margins study read these two lists."""
    from web_app.routers import match_reads as router

    now = datetime.fromisoformat(at.replace("Z", "+00:00"))
    kept = router._load_matchday_reads(board["service"], league="EPL", target_date=DAY)
    every = _every_version(board["service"], league="EPL", target_date=DAY)

    assert ([(f, r["id"]) for f, r in router._current_reads(kept, now=now)]
            == [(f, r["id"]) for f, r in router._current_reads(every, now=now)])
    assert ([(r["id"], t) for r, t in router._shown_at_kickoff(kept, now=now)]
            == [(r["id"], t) for r, t in router._shown_at_kickoff(every, now=now)])
    if at != "2026-09-06T10:30:00Z":
        assert router._shown_at_kickoff(kept, now=now)
