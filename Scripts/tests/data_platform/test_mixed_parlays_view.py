"""``GET /api/parlays`` (D171): the day's mixed parlays as the tab and the match cards show them."""
from __future__ import annotations

from datetime import timedelta

import pytest

from data_platform.services import mixed_parlays_store as store
from data_platform.services import mixed_parlays_v2 as second
from data_platform.services import mixed_parlays_view as view
from Scripts.tests.data_platform.test_mixed_parlays_store import (KICKOFF, NINE, archived, bookings, both,  # noqa: F401
                                                                  goals, loader, picks, played, run, settle)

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
                      "settled_odds": None, "provisional": False}
    assert bets[0] == {"event_id": "501", "league": "EPL", "kickoff": KICKOFF.isoformat(), "home": "Alpha",
                       "away": "Beta", "home_logo": "a.png", "away_logo": None, "market": "cards", "side": "over",
                       "line": 3.5, "label": "Over 3.5 cards", "chance": 0.7, "typical_odds": 1.5, "result": None,
                       "score": None, "cards": None, "also_in": [], "reason": {"kind": "x"}}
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
    ended = {501: {**MATCHES[501], "score": {"home": 1, "away": 0}, "cards": {"home": 3, "away": 1}}, 502: MATCHES[502]}
    [parlay] = shown(run, KICKOFF + timedelta(hours=12), matches=ended, day="2026-12-26")["parlays"]
    assert [(bet["score"], bet["cards"]) for bet in parlay["bets"]] == [
        ({"home": 1, "away": 0}, {"home": 3, "away": 1}), (None, None)]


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


# Two versions (D179): each day shows its newest, and nothing else is ever seen ---------------------------------------------

def test_a_day_shows_version_two_and_hides_version_one(both):
    both()
    [parlay] = shown(both)["parlays"]
    assert parlay["chance"] == 0.56 and [bet["also_in"] for bet in parlay["bets"]] == [[], []]
    assert parlay["bets"][1]["reason"] == {"kind": "x", "also": None}  # the strongest bet comes first, here the goals


def test_version_two_finding_nothing_is_nothing(both, monkeypatch):
    monkeypatch.setattr(second, "parlays", lambda *a: [])
    both()
    found = shown(both)
    assert (found["day_status"], found["parlays"]) == ("nothing", [])
    assert shown(both, event_id="501")["parlays"] == []
    later = shown(both, NINE + timedelta(days=1), day="2026-12-27")
    assert later["previous"] is None  # version 1 had parlays that day, and nobody saw them
    assert view._picked_matches(both.path, "2026-12-26", "2026-12-26") == []


def test_days_before_version_two_keep_their_own_parlays(both, monkeypatch):
    monkeypatch.setattr(store, "RULES", (store.rules,))
    both()
    monkeypatch.setattr(store, "RULES", (second, store.rules))
    store._write_day(both.path, "2026-12-27", NINE + timedelta(days=1), [("parlays.v2", "nothing", (), ()), ("parlays.v1", "published", (), ())])
    assert shown(both, day="2026-12-26")["parlays"][0]["chance"] == 0.49
    tomorrow = shown(both, NINE + timedelta(days=2), day="2026-12-28")
    assert tomorrow["previous"] == "2026-12-26"
    assert shown(both, NINE + timedelta(days=1), event_id="501")["date"] == "2026-12-26"


def test_a_reasons_second_signal_is_rounded_too():
    assert view.readable({"kind": "form", "points": 2.53333, "also": {"kind": "keeping", "usual_goals": 7.44999}}) == {
        "kind": "form", "points": 2.53, "also": {"kind": "keeping", "usual_goals": 7.45}}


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
    assert found[501]["score"] is None and found[501]["cards"] is None


def test_a_finished_match_brings_its_score_and_cards(played):
    from data_platform.models import FixtureEvent
    from sqlalchemy import select
    from data_platform.models import Fixture

    with played() as session:
        done = session.scalar(select(Fixture).where(Fixture.api_football_id == 400))
        session.add(FixtureEvent(fixture_id=done.id, event_index=0, event_type="Card", detail="Yellow Card", team_api_id=1,
                                 player_api_id=7, elapsed=20, fetched_at=NINE, raw_json={
                                     "type": "Card", "detail": "Yellow Card", "time": {"elapsed": 20}, "team": {"id": 1},
                                     "player": {"id": 7}}))
        session.commit()
        found = view.match_facts(session, [400])[400]
        assert found["score"] == {"home": 2, "away": 1} and found["cards"] == {"home": 1, "away": 0}
        done.status = "AET"; session.commit()
        assert view.match_facts(session, [400])[400]["score"] is None  # not the 90 minutes the bets settle on


# Results as the matches end (30 Dec) ------------------------------------------------------------------------------------

def booking(team, player):
    return {"type": "Card", "detail": "Yellow Card", "time": {"elapsed": 40}, "team": {"id": team}, "player": {"id": player}}


def ended(goals, *, status="FT", bookings=(), half=(0, 0)):
    """The live feed's last answer for a match of team 1 against team 2."""
    return {"fixture": {"status": {"short": status}}, "teams": {"home": {"id": 1}, "away": {"id": 2}},
            "goals": dict(zip(("home", "away"), goals)), "score": {"halftime": dict(zip(("home", "away"), half))},
            "events": [booking(1, n) for n in range(bookings)] if isinstance(bookings, int) else list(bookings),
            "statistics": []}


def live(run, feed, hours=6, **asked):
    [parlay] = shown(run, KICKOFF + timedelta(hours=hours), live=lambda ids: {i: feed[i] for i in ids if i in feed},
                     **asked)["parlays"]
    return parlay


def test_a_bet_is_marked_when_its_match_ends_and_the_parlay_when_all_have(run):
    run()
    first = live(run, {501: ended((2, 0), bookings=4), 502: ended((0, 0), status="2H")}, hours=2.5)
    assert [bet["result"] for bet in first["bets"]] == ["won", None]
    assert (first["status"], first["provisional"], first["settled_odds"]) == ("started", False, None)
    assert first["bets"][0]["score"] == {"home": 2, "away": 0} and first["bets"][0]["cards"] == {"home": 4, "away": 0}
    assert first["bets"][1]["score"] is None
    both = live(run, {501: ended((2, 0), bookings=4), 502: ended((1, 1))})
    assert (both["status"], both["provisional"], both["settled_odds"]) == ("won", True, 2.25)
    lost = live(run, {501: ended((2, 0), bookings=3), 502: ended((1, 1))})
    assert (lost["status"], lost["settled_odds"]) == ("lost", 0.0)


def test_called_off_and_extra_time_read_as_the_record_will(run):
    run()
    off = live(run, {501: ended((None, None), status="PST"), 502: ended((1, 1))})
    assert [bet["result"] for bet in off["bets"]] == ["void", "won"] and off["settled_odds"] == 1.5
    extra = live(run, {501: ended((2, 0), bookings=4), 502: ended((2, 1), status="AET")})
    assert extra["status"] == "ungraded" and extra["bets"][1]["result"] is None and extra["bets"][1]["score"] is None


def test_the_record_has_the_last_word(run):
    run()
    settle(run, loader(f501={"cards": (2, 1)}))
    parlay = live(run, {501: ended((2, 0), bookings=4), 502: ended((1, 1))}, hours=12, day="2026-12-26")
    assert (parlay["status"], parlay["provisional"], parlay["bets"][0]["result"]) == ("lost", False, "lost")


def test_the_live_feed_is_asked_only_for_what_is_still_open(run):
    run()
    asked = []
    shown(run, KICKOFF - timedelta(hours=1), live=lambda ids: asked.append(ids) or {})
    assert asked == []  # nothing has kicked off
    shown(run, KICKOFF + timedelta(hours=1), live=lambda ids: asked.append(ids) or {})
    assert asked == [[501]]  # 502 starts two hours later
    settle(run, loader())
    shown(run, KICKOFF + timedelta(hours=9), day="2026-12-26", live=lambda ids: asked.append(ids) or {})
    assert asked == [[501]]


def test_without_the_live_feed_the_parlay_waits_for_the_morning(run):
    run()

    def down(ids):
        raise OSError("the feed's file is away")
    [parlay] = shown(run, KICKOFF + timedelta(hours=6), live=down)["parlays"]
    assert parlay["status"] == "started" and parlay["provisional"] is False


def test_the_recent_days_get_live_results_too(run):
    run()
    monkey = view.REPLAYED
    try:
        view.REPLAYED = ("2026-12-16", "2026-12-20")
        found = view.recent(run.path, now=KICKOFF + timedelta(hours=6), archive=run.archive,
                            facts=lambda ids: {i: MATCHES[i] for i in ids}, replayed=lambda: [],
                            live=lambda ids: {501: ended((2, 0), bookings=4), 502: ended((1, 1))})
    finally:
        view.REPLAYED = monkey
    assert found["days"][-1]["parlays"][0]["status"] == "won"


def test_how_many_matches_there_were_to_pick_from(run):
    assert shown(run)["matches"] is None  # not picked yet
    run()
    assert shown(run)["matches"] == 2
    assert shown(run, day="2026-12-20")["matches"] is None


def test_a_day_without_matches_counts_none_and_a_missed_day_says_nothing(run):
    import sqlite3

    run()
    with sqlite3.connect(run.path) as db:
        db.executemany("INSERT INTO days VALUES (?, 'parlays.v1', 'x', ?, 0, 0, 0)",
                       [("2026-12-30", "nothing"), ("2026-12-31", "missed")])
    assert shown(run, KICKOFF + timedelta(days=6), day="2026-12-30")["matches"] == 0
    assert shown(run, KICKOFF + timedelta(days=6), day="2026-12-31")["matches"] is None  # the run never looked
    by_day = {day["date"]: day["matches"] for day in recent(run, "2026-12-31")["days"]}
    assert by_day["2026-12-30"] == 0 and by_day["2026-12-31"] is None and by_day["2026-12-29"] is None  # replayed


# The last two weeks (D178) --------------------------------------------------------------------------------------------

def replay(*days):
    return [{"schema_version": "parlays.v1", "date": day, "day_status": "published", "previous": "2026-12-14",
             "next": None, "parlays": [{"id": -1, "bets": []}]} for day in days]


REPLAYED = [f"2026-12-{day}" for day in range(16, 30)]


def recent(run, day, replayed=None, **more):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    now = datetime.fromisoformat(f"{day}T12:00").replace(tzinfo=ZoneInfo("Europe/Bucharest"))
    return view.recent(run.path, now=now, archive=run.archive, facts=lambda ids: {i: MATCHES[i] for i in ids},
                       replayed=lambda: replay(*(replayed or REPLAYED)), **more)


def test_the_last_two_weeks_with_the_replayed_days_marked(run):
    found = recent(run, "2026-12-31")
    assert found["schema_version"] == "parlays-recent.v1" and found["today"] == "2026-12-31"
    assert [day["date"] for day in found["days"]] == [f"2026-12-{n}" for n in range(17, 32)]
    assert [day["replayed"] for day in found["days"]] == [True] * 13 + [False] * 2
    assert found["days"][-1]["day_status"] == "not_yet"
    assert all(day["previous"] is None and day["next"] is None for day in found["days"])  # they know the live record only


def test_no_day_before_16_december(run):
    days = recent(run, "2026-12-30", replayed=["2026-12-15", *REPLAYED])["days"]
    assert [day["date"] for day in days] == [*REPLAYED, "2026-12-30"]


def test_replayed_days_are_gone_once_older_than_two_weeks(run):
    """The owner's condition for showing them without a label (30 Dec): the last leaves the page on 13 January."""
    assert [d["date"] for d in recent(run, "2027-01-12")["days"] if d["replayed"]] == ["2026-12-29"]
    asked = []
    found = view.recent(run.path, now=KICKOFF + timedelta(days=18), archive=run.archive, facts=dict,
                        replayed=lambda: asked.append(1))
    assert found["today"] == "2027-01-13" and len(found["days"]) == 15 and not asked  # not even read
    assert not any(day["replayed"] for day in found["days"])


def test_the_replay_stands_in_for_the_missed_day_and_touches_nothing_else(run):
    import sqlite3

    run()
    with sqlite3.connect(run.path) as db:
        db.execute("INSERT INTO days VALUES ('2026-12-29', 'parlays.v1', 'x', 'missed', 0, 0, 0)")
    by_day = {day["date"]: day for day in recent(run, "2026-12-30")["days"]}
    assert by_day["2026-12-29"]["replayed"] and by_day["2026-12-29"]["day_status"] == "published"
    assert shown(run, KICKOFF + timedelta(days=4), day="2026-12-29")["day_status"] == "missed"  # the live record stays
    assert shown(run, KICKOFF + timedelta(days=4), day="2026-12-20")["day_status"] == "no_record"


def test_the_live_days_read_the_matches_once(run, monkeypatch):
    run()
    monkeypatch.setattr(view, "REPLAYED", ("2026-12-16", "2026-12-20"))
    calls = []
    found = view.recent(run.path, now=KICKOFF + timedelta(days=1), archive=run.archive,
                        facts=lambda ids: calls.append(ids) or {i: MATCHES[i] for i in ids}, replayed=lambda: [])
    assert calls == [[501, 502]] and found["days"][-2]["parlays"][0]["bets"][0]["home"] == "Alpha"


def test_the_stored_replay_is_whole_and_apart():
    days = view.replayed_days()
    assert [day["date"] for day in days] == REPLAYED
    parlays = [parlay for day in days for parlay in day["parlays"]]
    ids = [parlay["id"] for parlay in parlays]
    assert ids and all(number < 0 for number in ids) and len(set(ids)) == len(ids)  # never a live parlay's id
    assert {parlay["status"] for parlay in parlays} <= {"won", "lost", "void", "ungraded"}
    for parlay in parlays:
        assert parlay["chance"] == pytest.approx(__import__("math").prod(b["chance"] for b in parlay["bets"]), abs=2e-4)
        assert all(set(bet["also_in"]) <= set(ids) and bet["home"] for bet in parlay["bets"])
        assert all(bet["score"] and bet["result"] for bet in parlay["bets"])
        assert all(set(bet) >= {"cards", "reason", "label", "typical_odds", "result"} for bet in parlay["bets"])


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


def test_the_recent_route(client, run, monkeypatch):
    from web_app.routers import parlays as route

    run()
    body = client.get("/api/parlays/recent").json()
    assert body["today"] == "2026-12-26" and len(body["days"]) == 11 and body["days"][0]["date"] == "2026-12-16"
    monkeypatch.setattr(route, "_now", lambda: NINE + timedelta(days=20))
    route._CACHE.clear()
    assert not any(day["replayed"] for day in client.get("/api/parlays/recent").json()["days"])


def test_a_day_without_a_record_needs_no_database(client, monkeypatch):
    from web_app.routers import parlays as route

    monkeypatch.setattr(route, "_read_facts", lambda ids: pytest.fail("asked for nothing"))
    assert client.get("/api/parlays").json()["parlays"] == []
