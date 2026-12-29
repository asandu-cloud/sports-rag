"""``GET /api/parlays`` (D171): the day's mixed parlays as the tab and the match cards show them."""
from __future__ import annotations

from datetime import timedelta

import pytest

from data_platform.services import mixed_parlays_store as store
from data_platform.services import mixed_parlays_view as view
from Scripts.tests.data_platform.test_mixed_parlays_store import (KICKOFF, NINE, archived, bookings, goals,  # noqa: F401
                                                                  loader, picks, played, run, settle)

MATCHES = {501: {"home": "Alpha", "away": "Beta", "home_logo": "a.png", "away_logo": None, "league": "EPL",
                 "kickoff": KICKOFF},
           502: {"home": "Gamma", "away": "Delta", "home_logo": None, "away_logo": None, "league": "EPL",
                 "kickoff": KICKOFF + timedelta(hours=2)}}
ODDS = {501: [bookings(1.5)], 502: [goals(2.4, 1.5)]}


def shown(run, now=NINE + timedelta(minutes=5), matches=None, **asked):
    return view.answer(run.path, now=now, archive=run.archive,
                       facts=lambda ids: {i: (matches or MATCHES)[i] for i in ids}, **asked)


def test_a_published_day(run):
    run()
    found = shown(run)
    assert {k: found[k] for k in ("schema_version", "date", "day_status", "published_at", "cards_count", "previous",
                                  "next")} == {
        "schema_version": "parlays.v1", "date": "2026-12-26", "day_status": "published",
        "published_at": NINE.isoformat(), "cards_count": {"yellow": 1, "red": 2, "most": 3}, "previous": None,
        "next": None}
    [parlay] = found["parlays"]
    bets = parlay.pop("bets")
    assert parlay == {"id": 1, "kind": "mixed_double", "status": "open", "typical_odds": 2.25, "typical_now": 2.25,
                      "odds_seen_at": (NINE - timedelta(hours=1)).isoformat(), "good_at": 2.09, "chance": 0.49,
                      "settled_odds": None}
    assert bets[0] == {"event_id": "501", "league": "EPL", "kickoff": KICKOFF.isoformat(), "home": "Alpha",
                       "away": "Beta", "home_logo": "a.png", "away_logo": None, "market": "cards", "side": "over",
                       "line": 3.5, "label": "Over 3.5 cards", "typical_odds": 1.5, "result": None, "also_in": [],
                       "reason": {"kind": "x"}}
    assert (bets[1]["market"], bets[1]["side"], bets[1]["line"], bets[1]["label"]) == ("goals", "under", 2.5,
                                                                                      "Under 2.5 goals")


def test_days_without_parlays_say_why(run, monkeypatch):
    early = NINE - timedelta(hours=1)
    assert shown(run, early)["day_status"] == "not_yet" and shown(run, early)["parlays"] == []
    assert shown(run, NINE + timedelta(minutes=5))["day_status"] == "not_yet"  # the run is a few minutes off
    assert shown(run, NINE + timedelta(hours=4))["day_status"] == "missed"
    monkeypatch.setattr(store.rules, "parlays", lambda *a: [])
    run()
    assert shown(run)["day_status"] == "nothing"
    assert shown(run, day="2026-12-20")["day_status"] == "no_record"


def test_the_odds_move_after_publishing(run, tmp_path):
    later = NINE + timedelta(hours=1)
    run()
    run.archive = archived(tmp_path / "a.sqlite3", [(NINE - timedelta(hours=1), ODDS),
                                                    (later, {501: [bookings(1.3)], 502: [goals(2.4, 1.5)]})])
    [parlay] = shown(run, later + timedelta(minutes=5))["parlays"]
    assert (parlay["status"], parlay["typical_odds"], parlay["typical_now"], parlay["odds_seen_at"]) == (
        "odds_dropped", 2.25, 1.95, later.isoformat())  # good at 2.09
    run.archive = archived(tmp_path / "b.sqlite3", [(later, {501: [bookings(1.5, line=4.5)], 502: [goals(2.4, 1.5)]})])
    [parlay] = shown(run, later + timedelta(minutes=5))["parlays"]
    assert (parlay["status"], parlay["typical_now"]) == ("odds_dropped", None)  # nobody offers the 3.5 line now
    run.archive = tmp_path / "gone.sqlite3"
    assert shown(run, later)["parlays"][0]["status"] == "open"  # no archive: the morning's odds stand


def test_started_then_settled(run):
    run()
    assert shown(run, KICKOFF)["parlays"][0]["status"] == "started"
    settle(run, loader())
    [parlay] = shown(run, KICKOFF + timedelta(hours=12), day="2026-12-26")["parlays"]
    assert (parlay["status"], parlay["settled_odds"]) == ("won", 2.25)
    assert [bet["result"] for bet in parlay["bets"]] == ["won", "won"]


def test_a_moved_match_shows_as_void_at_once(run):
    run()
    moved = {**MATCHES, 501: {**MATCHES[501], "kickoff": KICKOFF + timedelta(days=1)}}
    [parlay] = shown(run, matches=moved)["parlays"]
    assert [bet["result"] for bet in parlay["bets"]] == ["void", None]
    assert parlay["bets"][0]["kickoff"] == (KICKOFF + timedelta(days=1)).isoformat()


def test_one_match_and_the_bets_it_shares(run, monkeypatch):
    real = store.rules.parlays
    monkeypatch.setattr(store.rules, "parlays", lambda cards, others: [
        *real(cards, others), store.rules.Parlay("mixed_treble", (cards[0], others[0]), 0.4, 3.0, 2.6)])
    run()
    found = shown(run, event_id="501")
    assert [p["kind"] for p in found["parlays"]] == ["mixed_double", "mixed_treble"]
    assert found["parlays"][0]["bets"][0]["also_in"] == [2] and found["parlays"][1]["bets"][0]["also_in"] == [1]
    assert shown(run, event_id="999") == {**found, "date": "2026-12-26", "parlays": []}


def test_the_day_before_and_after(run):
    import sqlite3

    run()
    with sqlite3.connect(run.path) as db:
        for day, status in (("2026-12-23", "published"), ("2026-12-24", "nothing"), ("2026-12-29", "published")):
            db.execute("INSERT INTO days VALUES (?, 'parlays.v1', 'x', ?, 1, 1, 1)", (day, status))
    found = shown(run, NINE + timedelta(days=4), day="2026-12-26")
    assert (found["previous"], found["next"]) == ("2026-12-23", "2026-12-29")


def test_labels_read_like_the_rest_of_the_site():
    assert view.option(1, "Home", None) == {"market": "moneyline", "side": "home", "line": None}
    assert view.option(4, "Away", -1.5) == {"market": "spreads", "side": "away", "line": 1.5}  # API-Football's sign
    assert view.option(4, "Home", -0.5) == {"market": "spreads", "side": "home", "line": -0.5}
    assert view.option(12, "Draw/Away", None) == {"market": "double_chance", "side": "draw_away", "line": None}
    assert view.option(6, "Under", 1.5) == {"market": "h1_goals", "side": "under", "line": 1.5}


def test_match_facts_come_in_one_short_read(played):
    with played() as session:
        found = view.match_facts(session, [501, 502, 999])
    assert set(found) == {501, 502} and found[501]["home"] == "Alpha" and found[501]["league"] == "EPL"
    assert found[501]["kickoff"] == KICKOFF


def test_the_first_days_reasons_held_only_the_referees_key():
    old = {"kind": "strict_referee", "referee": "a-karaoglan-d5361534", "average": 5.1}
    assert view.readable(old) == {**old, "referee": "A Karaoglan", "referee_key": "a-karaoglan-d5361534"}
    assert view.readable({"kind": "scoring_run", "scored": 0.857142})["scored"] == 0.86
    new = {"kind": "strict_referee", "referee": "Atilla Karaoglan", "referee_key": "a-karaoglan-d5361534"}
    assert view.readable(new) == new and view.readable({"kind": "scoring_run"}) == {"kind": "scoring_run"}


# The route -----------------------------------------------------------------------------------------------------------

@pytest.fixture
def client(run, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from web_app.routers import parlays as route

    route._CACHE.clear(); route._FACTS.clear()
    monkeypatch.setattr(route, "PATH", run.path)
    monkeypatch.setattr(route, "ARCHIVE", run.archive)
    monkeypatch.setattr(route, "_now", lambda: NINE + timedelta(minutes=5))
    monkeypatch.setattr(route, "_read_facts", lambda ids: {i: MATCHES[i] for i in ids})
    app = FastAPI(); app.include_router(route.router)
    return TestClient(app)


def test_the_route_answers_and_checks_what_it_is_asked(client, run):
    run()
    body = client.get("/api/parlays").json()
    assert body["day_status"] == "published" and body["parlays"][0]["bets"][0]["home"] == "Alpha"
    assert client.get("/api/parlays?date=2026-12-26").json() == body
    assert client.get("/api/parlays?event_id=502").json()["parlays"][0]["id"] == 1
    assert client.get("/api/parlays?date=yesterday").status_code == 400
    assert client.get("/api/parlays?event_id=1;2").status_code == 422


def test_the_route_during_the_refresh(client, run, monkeypatch):
    from data_platform.services.refresh_coordination import RefreshBusy
    from web_app.routers import parlays as route

    run()

    def busy(ids):
        raise RefreshBusy("busy")
    monkeypatch.setattr(route, "_read_facts", busy)
    answer = client.get("/api/parlays")
    assert answer.status_code == 503 and answer.headers["Retry-After"] == "600"
    monkeypatch.setattr(route, "_read_facts", lambda ids: {i: MATCHES[i] for i in ids})
    first = client.get("/api/parlays").json()
    monkeypatch.setattr(route, "_read_facts", busy)
    route._CACHE.clear()
    assert client.get("/api/parlays").json() == first  # the names it already knows still serve


def test_a_day_without_a_record_needs_no_database(client, monkeypatch):
    from web_app.routers import parlays as route

    monkeypatch.setattr(route, "_read_facts", lambda ids: pytest.fail("asked for nothing"))
    assert client.get("/api/parlays").json()["parlays"] == []
