"""D144: the Fixtures tab's rows."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

KICKOFF = datetime(2026, 12, 2, 19, 30, tzinfo=timezone.utc)
STORED = {"event_id": "1557490", "league": "EPL", "kickoff": KICKOFF.isoformat(), "status": "NS",
          "home_team": "Chelsea", "away_team": "Crystal Palace", "home_team_id": 12, "away_team_id": None,
          "home_logo": "h.png", "away_logo": "a.png", "home_goals": None, "away_goals": None}


def answer(status="2H", minute=67, extra=None, goals=(1, 0), lineups=True):
    return {"fixture": {"id": 1557490, "status": {"short": status, "elapsed": minute, "extra": extra}},
            "teams": {"home": {"id": 49}, "away": {"id": 52}}, "goals": {"home": goals[0], "away": goals[1]},
            "events": [{"type": "Card", "detail": "Red Card", "team": {"id": 52}},
                       {"type": "Card", "detail": "Second Yellow card", "team": {"id": 52}},
                       {"type": "Card", "detail": "Yellow Card", "team": {"id": 49}}],
            "statistics": [{"team": {"id": 49}, "statistics": [{"type": "Corner Kicks", "value": 7}]}],
            "lineups_confirmed": lineups}


def test_the_poller_gives_the_live_fields():
    from data_platform.services.fixtures_tab import live_fields

    live = live_fields(STORED, answer(extra=3))
    assert live["status"] == "2H" and live["elapsed"] == 67 and live["extra"] == 3
    assert live["goals"] == {"home": 1, "away": 0} and live["red_cards"] == {"home": 0, "away": 2}
    assert live["lineups_confirmed"] is True and live["corners"] == {"home": 7, "away": None}


def test_a_stored_final_row_wins_over_the_poller():
    from data_platform.services.fixtures_tab import live_fields

    stored = {**STORED, "status": "FT", "home_goals": 2, "away_goals": 1, "red_cards": {"home": 0, "away": 0}}
    live = live_fields(stored, answer(status="2H", goals=(1, 1)))
    assert live["status"] == "FT" and live["goals"] == {"home": 2, "away": 1} and live["red_cards"]["away"] == 0


def test_without_an_answer_the_stored_row_stands():
    from data_platform.services.fixtures_tab import live_fields

    live = live_fields(STORED, None)
    assert live["status"] == "NS" and live["lineups_confirmed"] is None and live["goals"] == {"home": None, "away": None}


def test_read_states():
    from data_platform.services.fixtures_tab import read_state

    early = KICKOFF - timedelta(hours=60)
    assert read_state(KICKOFF, early, current=False, shown_at_kickoff=False, outlook_hours=48) == {
        "status": "waiting", "opens_at": (KICKOFF - timedelta(hours=48)).isoformat()}
    assert read_state(KICKOFF, KICKOFF - timedelta(hours=2), current=False, shown_at_kickoff=False,
                      outlook_hours=48) == {"status": "waiting", "opens_at": None}
    assert read_state(KICKOFF, early, current=True, shown_at_kickoff=False, outlook_hours=48)["status"] == "out"
    assert read_state(KICKOFF, KICKOFF, current=False, shown_at_kickoff=True, outlook_hours=48)["status"] == "out"
    assert read_state(KICKOFF, KICKOFF, current=True, shown_at_kickoff=False, outlook_hours=48)["status"] == "none"


def test_the_picks_tally_waits_for_every_grade():
    from data_platform.services.fixtures_tab import tally

    assert tally(["hit", "half_hit", "miss"]) == {"won": 1, "half": 1, "total": 3}
    assert tally(["hit", None, "miss"]) is None and tally([]) is None


def test_an_entry_has_the_frontends_fields_and_a_live_only_form():
    from data_platform.services.fixtures_tab import entry, live_fields, live_only

    item = entry(STORED, live_fields(STORED, answer()), read={"status": "out", "opens_at": None},
                 prices={"home": {"middle": 1.6, "best": 1.65, "books": 9}, "frozen": True}, picks=None)
    assert item["home"] == {"name": "Chelsea", "team_id": 12, "logo": "h.png"} and item["away"]["team_id"] is None
    assert set(item) == {"event_id", "league", "kickoff", "home", "away", "status", "elapsed", "extra", "goals",
                         "red_cards", "lineups_confirmed", "read", "prices", "picks"}
    assert item["prices"]["result"]["frozen"] is True
    assert set(live_only(item)) == {"event_id", "status", "elapsed", "extra", "goals", "red_cards",
                                    "lineups_confirmed"}
