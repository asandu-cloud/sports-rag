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


def test_events_for_the_panel():
    from data_platform.services.fixtures_tab import event_items

    events = [{"time": {"elapsed": 49, "extra": None}, "team": {"id": 52}, "player": {"name": "Mateta"},
               "type": "Goal", "detail": "Normal Goal"},
              {"time": {"elapsed": 90, "extra": 4}, "team": {"id": 49}, "player": {"name": "Colwill"},
               "type": "Goal", "detail": "Own Goal"},
              {"time": {"elapsed": 30}, "team": {"id": 49}, "player": {"name": "Palmer"}, "type": "Goal",
               "detail": "Penalty"},
              {"time": {"elapsed": 31}, "team": {"id": 49}, "player": {"name": "Palmer"}, "type": "Goal",
               "detail": "Missed Penalty"},
              {"time": {"elapsed": 62}, "team": {"id": 49}, "player": {"name": "Var"}, "type": "Var",
               "detail": "Goal cancelled"},
              {"time": {"elapsed": 28}, "team": {"id": 52}, "player": {"name": "Wharton"}, "type": "Card",
               "detail": "Yellow Card"},
              {"time": {"elapsed": 60}, "team": {"id": 52}, "player": {"name": "Hughes"}, "type": "Card",
               "detail": "Red Card"},
              {"time": {"elapsed": 61}, "team": {"id": 49}, "player": {"name": "B"}, "type": "subst",
               "detail": "Substitution 1"}]
    assert event_items(events, 49, 52) == [
        {"minute": 28, "extra": None, "type": "yellow", "side": "a", "player": "Wharton"},
        {"minute": 30, "extra": None, "type": "penalty", "side": "h", "player": "Palmer"},
        {"minute": 31, "extra": None, "type": "missed_penalty", "side": "h", "player": "Palmer"},
        {"minute": 49, "extra": None, "type": "goal", "side": "a", "player": "Mateta"},
        {"minute": 60, "extra": None, "type": "red", "side": "a", "player": "Hughes"},
        {"minute": 90, "extra": 4, "type": "own_goal", "side": "h", "player": "Colwill"}]  # the team it counts for


def test_stats_from_the_poller_and_from_the_stored_rows():
    from data_platform.services.fixtures_tab import stats_from_answer, stats_from_rows

    answer = {"statistics": [
        {"team": {"id": 49}, "statistics": [{"type": "Ball Possession", "value": "61%"},
                                            {"type": "expected_goals", "value": "1.84"},
                                            {"type": "Total Shots", "value": 17}, {"type": "Corner Kicks", "value": 12},
                                            {"type": "Shots on Goal", "value": None}]},
        {"team": {"id": 52}, "statistics": [{"type": "Ball Possession", "value": "39%"}]}]}
    stats = stats_from_answer(answer, 49, 52)
    assert stats["home"]["possession"] == 0.61 and stats["home"]["xg"] == 1.84 and stats["home"]["shots"] == 17
    assert stats["home"]["corners"] == 12 and stats["home"]["shots_on"] is None and stats["away"]["possession"] == 0.39
    assert stats_from_answer({"statistics": []}, 49, 52) is None
    rows = {"home": {"possession": 0.61, "expected_goals": 1.84, "shots_total": 17, "shots_on": 6,
                     "shots_inside_box": 11, "corners": 12, "fouls_committed": 9, "yellow_cards": 1, "red_cards": 0,
                     "offsides": 2, "goalkeeper_saves": 0}, "away": {"possession": 0.39}}
    stored = stats_from_rows(rows)
    assert stored["home"] == {"possession": 0.61, "xg": 1.84, "shots": 17, "shots_on": 6, "shots_inside_box": 11,
                              "corners": 12, "fouls": 9, "yellow": 1, "red": 0, "offsides": 2, "saves": 0}
    assert stored["away"]["possession"] == 0.39 and stored["away"]["xg"] is None


def test_pick_items_are_graded_once_the_match_is_over():
    from data_platform.services.fixtures_tab import pick_items

    picks = [{"market": "goals", "side": "over", "line": 2.5, "label": "Over 2.5 goals", "chance": 0.64,
              "typical_price": 1.5, "evidence": {"verdict": "All three groups agree."}}]
    facts = {"status": "FT", "home_goals": 2, "away_goals": 1, "corners_home": 12, "corners_away": 1}
    assert pick_items(picks, facts) == [{"label": "Over 2.5 goals", "market": "goals", "side": "over", "line": 2.5, "chance": 0.64,
                                         "price_shown": 1.5, "verdict": "All three groups agree.", "result": "hit"}]
    assert pick_items(picks, None)[0]["result"] is None
