"""The Fixtures tab's routes (tracker D144), behind ``SPIX_FIXTURES_TAB``. The stored day, the reads, the archive and
the live feed are stood in for; nothing reads platform.db or asks API-Football."""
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
    monkeypatch.setenv("SPIX_FIXTURES_TAB", "on")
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


def test_off_means_not_found(site, monkeypatch):
    monkeypatch.setenv("SPIX_FIXTURES_TAB", "")
    assert site.get("/api/fixtures-tab/day/2026-12-03").status_code == 404


def test_yesterday_has_the_score_the_frozen_prices_and_the_picks_tally(site):
    body = site.get("/api/fixtures-tab/day/2026-12-02").json()
    assert body["schema_version"] == "fixtures-tab.v1" and body["date"] == "2026-12-02" and body["stale"] is False
    [row] = body["matches"]
    assert row["status"] == "FT" and row["goals"] == {"home": 2, "away": 1}
    assert row["home"] == {"name": "Chelsea", "team_id": 9, "logo": "49.png"}
    assert row["prices"]["result"]["home"]["middle"] == 1.6 and row["prices"]["result"]["frozen"] is True
    assert row["picks"] == {"won": 2, "half": 0, "total": 3}  # corners 13 lost; over 2.5 and Palace +1.5 won
    assert row["read"]["status"] == "out"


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
