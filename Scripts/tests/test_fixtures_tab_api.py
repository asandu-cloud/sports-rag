"""The Fixtures tab's routes (tracker D144), always on since D153: ``SPIX_FIXTURES_TAB`` pauses only the live job. The
stored day, the reads, the archive and the live feed are stood in for; nothing reads platform.db or asks API-Football."""
from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from web_app.routers import fixtures_tab

NOW = datetime(2026, 12, 3, 20, 30, tzinfo=timezone.utc)
CHELSEA = {"event_id": "1557490", "league": "EPL", "kickoff": "2026-12-02T19:30:00+00:00", "status": "FT",
           "elapsed": 90, "home_goals": 2, "away_goals": 1, "home_team": "Chelsea", "away_team": "Crystal Palace",
           "home_logo": "49.png", "away_logo": "52.png", "red_cards": {"home": 0, "away": 0},
           "corners": {"home": 12, "away": 1}, "home_team_id": 9, "away_team_id": 11}
SPURS = {"event_id": "1557496", "league": "EPL", "kickoff": "2026-12-03T20:00:00+00:00", "status": "NS",
         "elapsed": None, "home_goals": None, "away_goals": None, "home_team": "Tottenham", "away_team": "Fulham",
         "home_logo": "47.png", "away_logo": "36.png", "red_cards": {"home": None, "away": None},
         "corners": {"home": None, "away": None}, "home_team_id": 10, "away_team_id": 4}
SATURDAY = {**SPURS, "event_id": "1557600", "kickoff": "2026-12-05T15:00:00+00:00"}
PICKS = [{"market": "corners", "side": "under", "line": 11.5, "label": "Under 11.5 corners", "chance": 0.69},
         {"market": "goals", "side": "over", "line": 2.5, "label": "Over 2.5 goals", "chance": 0.64},
         {"market": "spreads", "side": "away", "line": 1.5, "label": "Crystal Palace +1.5", "chance": 0.64}]


@pytest.fixture()
def site(monkeypatch):
    monkeypatch.setenv("SPIX_FIXTURES_TAB", "")  # the routes answer whatever the live job's switch says (D153)
    fixtures_tab._CACHE.clear()
    fixtures_tab._TALLIES.clear()
    days = {date(2026, 12, 2): [CHELSEA], date(2026, 12, 3): [SPURS], date(2026, 12, 5): [SATURDAY]}
    state = {"busy": False, "reads": 0, "answers": {}}

    def read_day(day):
        if state["busy"]:
            from data_platform.services.refresh_coordination import RefreshBusy
            raise RefreshBusy("refresh")
        state["reads"] += 1
        return [dict(row) for row in days.get(day, [])], []

    monkeypatch.setattr(fixtures_tab, "_read_day", read_day)
    monkeypatch.setattr(fixtures_tab, "_read_states", lambda reads, now: ({"1557496"}, {"1557490": PICKS}))
    monkeypatch.setattr(fixtures_tab, "_day_prices", lambda rows, now: {
        "1557490": {"home": {"middle": 1.6, "best": 1.65, "books": 9}, "draw": {"middle": 4.4, "best": 4.67, "books": 9},
                    "away": {"middle": 5.0, "best": 5.29, "books": 9}, "as_of": "2026-12-02T18:00:15+00:00",
                    "frozen": True}})
    monkeypatch.setattr(fixtures_tab, "_answers", lambda ids: {k: v for k, v in state["answers"].items() if k in ids})
    monkeypatch.setattr(fixtures_tab, "_now", lambda: NOW)
    app = FastAPI()
    app.include_router(fixtures_tab.router)
    client = TestClient(app)
    client.state = state
    return client


@pytest.mark.parametrize("switch", ["", "off", "on"])
def test_the_day_answers_whatever_the_live_jobs_switch_says(site, monkeypatch, switch):
    monkeypatch.setenv("SPIX_FIXTURES_TAB", switch)
    response = site.get("/api/fixtures-tab/day/2026-12-03")
    assert response.status_code == 200 and [row["event_id"] for row in response.json()["matches"]] == ["1557496"]


def test_with_the_switch_off_the_day_still_waits_out_the_refresh(site):
    site.state["busy"] = True
    response = site.get("/api/fixtures-tab/day/2026-12-03")
    assert response.status_code == 503 and response.headers["Retry-After"]


def test_yesterday_has_the_score_the_frozen_prices_and_the_picks_tally(site):
    body = site.get("/api/fixtures-tab/day/2026-12-02").json()
    assert body["schema_version"] == "fixtures-tab.v1" and body["date"] == "2026-12-02" and body["stale"] is False
    [row] = body["matches"]
    assert row["status"] == "FT" and row["goals"] == {"home": 2, "away": 1}
    assert row["home"] == {"name": "Chelsea", "team_id": 9, "logo": "49.png"}
    assert row["prices"]["result"]["home"]["middle"] == 1.6 and row["prices"]["result"]["frozen"] is True
    assert row["picks"] == {"won": 2, "half": 0, "total": 3}  # corners 13 lost; over 2.5 and Palace +1.5 won
    assert row["read"]["status"] == "out"


NEW_PICKS = [{"market": "cards", "side": "over", "line": 1.5, "label": "Over 1.5 cards", "chance": 0.7},
             {"market": "h1_goals", "side": "under", "line": 0.5, "label": "Under 0.5 first-half goals", "chance": 0.5},
             {"market": "home_corners", "side": "over", "line": 4.5, "label": "Chelsea over 4.5 corners", "chance": 0.6}]


def test_cards_and_half_picks_count_in_a_stored_matchs_tally(site, monkeypatch):
    """Owner, 27 Dec: they stayed Open, because the grader got the score and the corners only."""
    monkeypatch.setitem(CHELSEA, "ht", (0, 0))
    monkeypatch.setitem(CHELSEA, "cards", (1, 2))
    monkeypatch.setattr(fixtures_tab, "_read_states", lambda reads, now: (set(), {"1557490": NEW_PICKS}))
    [row] = site.get("/api/fixtures-tab/day/2026-12-02").json()["matches"]
    assert row["picks"] == {"won": 3, "half": 0, "total": 3}
    assert "ht" not in row and "cards" not in row


FINISHED_ANSWER = {
    "fixture": {"id": 1557496, "status": {"short": "FT", "elapsed": 90, "extra": None}},
    "teams": {"home": {"id": 49}, "away": {"id": 52}}, "goals": {"home": 1, "away": 0},
    "score": {"halftime": {"home": 0, "away": 0}},
    "events": [{"time": {"elapsed": 30}, "team": {"id": 49}, "player": {"id": 1}, "type": "Card", "detail": "Yellow Card"},
               {"time": {"elapsed": 60}, "team": {"id": 52}, "player": {"id": 2}, "type": "Card", "detail": "Yellow Card"},
               {"time": {"elapsed": 70}, "team": {"id": 49}, "player": {"id": 3}, "type": "Goal", "detail": "Normal Goal"}],
    "statistics": [{"team": {"id": 49}, "statistics": [{"type": "Corner Kicks", "value": 6}]},
                   {"team": {"id": 52}, "statistics": [{"type": "Corner Kicks", "value": 2}]}],
    "lineups_confirmed": True}


def test_cards_and_half_picks_count_from_the_live_answer_before_the_refresh(site, monkeypatch):
    site.state["answers"]["1557496"] = FINISHED_ANSWER
    monkeypatch.setattr(fixtures_tab, "_read_states", lambda reads, now: (set(), {"1557496": NEW_PICKS}))
    [row] = site.get("/api/fixtures-tab/day/2026-12-03").json()["matches"]
    assert row["status"] == "FT" and row["picks"] == {"won": 3, "half": 0, "total": 3}


def test_today_is_live_from_the_poller(site):
    site.state["answers"]["1557496"] = {
        "fixture": {"id": 1557496, "status": {"short": "1H", "elapsed": 23, "extra": None}},
        "teams": {"home": {"id": 47}, "away": {"id": 36}}, "goals": {"home": 1, "away": 0}, "events": [],
        "statistics": [], "lineups_confirmed": True}
    body = site.get("/api/fixtures-tab/day/2026-12-03").json()
    [row] = body["matches"]
    assert row["status"] == "1H" and row["elapsed"] == 23 and row["goals"]["home"] == 1
    assert row["lineups_confirmed"] is True and body["live_count"] == 1 and row["picks"] is None
    live = site.get("/api/fixtures-tab/day/2026-12-03?live=1").json()
    assert live["matches"] == [{"event_id": "1557496", "status": "1H", "elapsed": 23, "extra": None,
                                "goals": {"home": 1, "away": 0}, "red_cards": {"home": 0, "away": 0},
                                "lineups_confirmed": True}]


def test_an_upcoming_read_is_waiting_or_out(site):
    row = site.get("/api/fixtures-tab/day/2026-12-05").json()["matches"][0]
    assert row["read"]["status"] == "waiting" and row["prices"]["result"] is None and row["picks"] is None


def test_days_run_seven_back_and_seven_ahead(site):
    assert site.get("/api/fixtures-tab/day/2026-11-25").status_code == 200  # 8 back: the adjoining UTC day
    assert site.get("/api/fixtures-tab/day/2026-11-24").status_code == 400
    assert site.get("/api/fixtures-tab/day/2026-12-11").status_code == 200
    assert site.get("/api/fixtures-tab/day/2026-12-12").status_code == 400
    assert site.get("/api/fixtures-tab/day/not-a-date").status_code == 400


def test_the_day_is_read_once_a_minute_and_served_stale_while_the_refresh_writes(site):
    site.get("/api/fixtures-tab/day/2026-12-02")
    site.get("/api/fixtures-tab/day/2026-12-02")
    assert site.state["reads"] == 1
    fixtures_tab._CACHE["2026-12-02"] = (NOW - timedelta(minutes=5), fixtures_tab._CACHE["2026-12-02"][1])
    site.state["busy"] = True
    body = site.get("/api/fixtures-tab/day/2026-12-02").json()
    assert body["stale"] is True and body["matches"][0]["goals"]["home"] == 2
    response = site.get("/api/fixtures-tab/day/2026-12-04")
    assert response.status_code == 503 and response.headers["Retry-After"]


STORED_MATCH = {"kickoff": CHELSEA["kickoff"], "status": "FT", "home_id": 49, "away_id": 52,
                "events": [{"time": {"elapsed": 49}, "team": {"id": 52}, "player": {"name": "Mateta"},
                            "type": "Goal", "detail": "Normal Goal"}],
                "stats": {"home": {"possession": 0.61, "corners": 12}, "away": {"possession": 0.39, "corners": 1}}}
CARD = {"created_at": "2026-12-02T17:01:00", "recommendations": {"most_likely": PICKS}}


@pytest.fixture()
def panel(site, monkeypatch):
    matches = {"1557490": STORED_MATCH, "1557496": {**STORED_MATCH, "kickoff": SPURS["kickoff"], "status": "NS",
                                                    "events": [], "stats": {}}}
    monkeypatch.setattr(fixtures_tab, "_read_match", lambda event_id: (matches.get(event_id), []))
    monkeypatch.setattr(fixtures_tab, "_match_read", lambda reads, now, event_id: (
        CARD, [], "before_kickoff" if event_id == "1557490" else "ready"))
    monkeypatch.setattr(fixtures_tab, "_read_block", lambda card, canonical, status: {
        "status": status, "read_at": card["created_at"], "result": {"home": 0.6, "draw": 0.24, "away": 0.16},
        "goals": {"home": 1.7, "away": 1.0, "total": 2.7}, "btts_yes": 0.55, "corners_expected": 10.4,
        "cards_expected": 4.1, "lines": {"big": "not for the panel"}})
    monkeypatch.setattr(fixtures_tab, "_match_prices", lambda event_id, kickoff, now: {
        "markets": {"result": None, "goals": None, "btts": None, "corners": None},
        "history": [{"at": "2026-12-02T18:00:15+00:00", "home": 1.6, "draw": 4.4, "away": 5.0}],
        "as_of": "2026-12-02T18:00:15+00:00", "frozen": True})
    return site


def test_a_finished_match_panel(panel):
    body = panel.get("/api/fixtures-tab/match/1557490").json()
    assert body["event_id"] == "1557490" and body["status"] == "FT" and body["goals"] == {"home": 2, "away": 1}
    assert body["events"] == [{"minute": 49, "extra": None, "type": "goal", "side": "a", "player": "Mateta"}]
    assert body["stats"]["home"]["possession"] == 0.61 and body["stats"]["away"]["corners"] == 1
    assert [(p["label"], p["result"]) for p in body["picks"]] == [
        ("Under 11.5 corners", "miss"), ("Over 2.5 goals", "hit"), ("Crystal Palace +1.5", "hit")]
    assert body["picks"][0]["side"] == "under" and body["picks"][0]["line"] == 11.5
    assert body["read"]["status"] == "before_kickoff" and "lines" not in body["read"]
    assert body["prices"]["result"]["home"]["middle"] == 1.6 and body["prices"]["history"][0]["home"] == 1.6
    assert body["prices"]["markets"]["btts"] is None and body["prices"]["frozen"] is True


@pytest.mark.parametrize("event_id", ["1557490", "1557496"])
def test_the_panel_grades_cards_and_half_picks(panel, monkeypatch, event_id):
    """From the stored events (1557490) and, before the refresh stores the match, from the live answer (1557496)."""
    card = lambda team, player: {"time": {"elapsed": 20}, "team": {"id": team}, "player": {"id": player},  # noqa: E731
                                 "type": "Card", "detail": "Yellow Card"}
    goal = lambda team, minute: {"time": {"elapsed": minute}, "team": {"id": team}, "player": {"id": 9},  # noqa: E731
                                 "type": "Goal", "detail": "Normal Goal"}
    monkeypatch.setitem(STORED_MATCH, "events", [card(49, 1), card(52, 2), goal(52, 49), goal(49, 60), goal(49, 80)])
    monkeypatch.setitem(CARD, "recommendations", {"most_likely": NEW_PICKS})
    panel.state["answers"]["1557496"] = FINISHED_ANSWER
    body = panel.get(f"/api/fixtures-tab/match/{event_id}").json()
    assert [p["result"] for p in body["picks"]] == ["hit", "hit", "hit"]
    assert body["half_time"] == {"home": 0, "away": 0} and body["cards"] == {"home": 1, "away": 1}


@pytest.mark.parametrize("status, halftime, expected", [
    ("1H", {"home": None, "away": None}, None), ("HT", {"home": 1, "away": 0}, {"home": 1, "away": 0}),
    ("2H", {"home": 1, "away": 0}, {"home": 1, "away": 0}), ("2H", {}, None)])
def test_the_half_time_score_shows_during_the_second_half(panel, status, halftime, expected):
    """D177: the Prices tab marks the half's bets while the match goes on."""
    panel.state["answers"]["1557496"] = {**FINISHED_ANSWER, "fixture": {"status": {"short": status, "elapsed": 60}},
                                         "score": {"halftime": halftime}}
    body = panel.get("/api/fixtures-tab/match/1557496").json()
    assert body["status"] == status and body["half_time"] == expected
    assert body["cards"] is None and all(pick["result"] is None for pick in body["picks"])


def test_the_panel_leaves_the_half_time_score_and_cards_empty_until_they_are_known(panel):
    """A match not finished, and a finished one whose events do not add up to its score."""
    upcoming = panel.get("/api/fixtures-tab/match/1557496").json()
    assert upcoming["half_time"] is None and upcoming["cards"] is None
    finished = panel.get("/api/fixtures-tab/match/1557490").json()
    assert finished["half_time"] is None and finished["cards"] == {"home": 0, "away": 0}


def test_an_upcoming_match_panel_has_the_read_and_ungraded_picks(panel):
    body = panel.get("/api/fixtures-tab/match/1557496").json()
    assert body["status"] == "NS" and body["stats"] is None and body["events"] == []
    assert body["read"]["status"] == "ready" and all(p["result"] is None for p in body["picks"])


def test_an_unknown_match_or_one_outside_the_days_is_not_found(panel, monkeypatch):
    assert panel.get("/api/fixtures-tab/match/424242").status_code == 404
    old = {**STORED_MATCH, "kickoff": "2026-10-01T19:00:00+00:00"}
    monkeypatch.setattr(fixtures_tab, "_read_match", lambda event_id: (old, []))
    assert panel.get("/api/fixtures-tab/match/1557490").status_code == 404
    assert panel.get("/api/fixtures-tab/match/abc").status_code == 422


def test_the_panel_waits_out_the_refresh(panel, monkeypatch):
    from data_platform.services.refresh_coordination import RefreshBusy

    def busy(event_id):
        raise RefreshBusy("refresh")
    monkeypatch.setattr(fixtures_tab, "_read_match", busy)
    assert panel.get("/api/fixtures-tab/match/1557490").status_code == 503


@pytest.mark.parametrize("switch", ["", "on"])
def test_the_match_route_answers_whatever_the_live_jobs_switch_says(panel, monkeypatch, switch):
    monkeypatch.setenv("SPIX_FIXTURES_TAB", switch)
    response = panel.get("/api/fixtures-tab/match/1557490")
    assert response.status_code == 200 and response.json()["event_id"] == "1557490"


# The Prices tab's own route (D177) --------------------------------------------------------------------------------------

@pytest.fixture()
def prices(site, monkeypatch):
    state = {"asked": [], "busy": False}

    def kickoff(event_id):
        if state["busy"]:
            from data_platform.services.refresh_coordination import RefreshBusy
            raise RefreshBusy("refresh")
        return {"1557490": CHELSEA["kickoff"], "1": "2026-10-01T15:00:00+00:00"}.get(event_id)

    class Stand:
        def every_price(self, event_id, start, *, now_iso):
            state["asked"].append((event_id, start))
            return b'{"schema_version": "fixture-prices.v1", "markets": {}}'
    fixtures_tab._KICKOFFS.clear()
    monkeypatch.setattr(fixtures_tab, "_read_kickoff", kickoff)
    monkeypatch.setattr(fixtures_tab, "_ARCHIVE", Stand())
    site.prices = state
    return site


def test_the_prices_route_hands_over_the_archives_answer(prices):
    response = prices.get("/api/fixtures-tab/match/1557490/prices")
    assert response.status_code == 200 and response.json() == {"schema_version": "fixture-prices.v1", "markets": {}}
    assert response.headers["content-type"] == "application/json"
    assert prices.prices["asked"] == [("1557490", CHELSEA["kickoff"])]


def test_the_prices_route_refuses_what_the_match_route_refuses(prices):
    assert prices.get("/api/fixtures-tab/match/77/prices").status_code == 404
    assert prices.get("/api/fixtures-tab/match/1/prices").status_code == 404  # weeks ago
    assert prices.get("/api/fixtures-tab/match/abc/prices").status_code == 422


def test_the_prices_route_during_the_refresh(prices):
    prices.prices["busy"] = True
    response = prices.get("/api/fixtures-tab/match/1557490/prices")
    assert response.status_code == 503 and response.headers["Retry-After"] == "600"
    prices.prices["busy"] = False
    prices.get("/api/fixtures-tab/match/1557490/prices")
    prices.prices["busy"] = True
    assert prices.get("/api/fixtures-tab/match/1557490/prices").status_code == 200  # its kickoff is known


def test_an_unreadable_archive_is_a_503_not_an_empty_history(prices, monkeypatch):
    import sqlite3

    class Broken:
        def every_price(self, *a, **k):
            raise sqlite3.OperationalError("unable to open database file")
    monkeypatch.setattr(fixtures_tab, "_ARCHIVE", Broken())
    assert prices.get("/api/fixtures-tab/match/1557490/prices").status_code == 503
