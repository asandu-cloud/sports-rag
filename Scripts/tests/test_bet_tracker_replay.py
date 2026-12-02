"""D143: the replay feeds a finished match's stored events through the real tracker (no database here)."""
from datetime import datetime, timezone

from Scripts.ops import bet_tracker_replay as replay


def match():
    goal = lambda minute, team, detail="Normal Goal": {"time": {"elapsed": minute}, "team": {"id": team},
                                                         "player": {"id": 9}, "type": "Goal", "detail": detail}
    card = lambda minute, team, player: {"time": {"elapsed": minute}, "team": {"id": team}, "player": {"id": player},
                                         "type": "Card", "detail": "Yellow Card"}
    return {"event_id": "5", "kickoff": datetime(2026, 11, 29, 15, tzinfo=timezone.utc), "goals": (2, 1),
            "home": "Fulham", "away": "Bournemouth", "home_id": 1, "away_id": 2, "league": "EPL",
            "events": [goal(10, 1), goal(30, 2), goal(70, 1, "Own Goal"), goal(80, 1, "Missed Penalty"),
                       card(20, 1, 3), card(40, 2, 4), card(60, 2, 5), card(85, 1, 6)],
            "corners": (6, 5), "provider_cards": ((2, 0), (2, 0))}


def test_own_goals_are_read_the_way_the_stored_scores_say():
    assert replay.own_goal_rule([match()]) is True
    assert replay._score_at(match(), 90, own_goal_for_event_team=False) == (1, 2)


def test_a_replayed_match_grades_as_the_reel_does(tmp_path):
    result = replay.replay(match(), own_goal_for_event_team=True, folder=tmp_path)
    assert all(check["agrees"] is not False for check in result["checks"])
    states = {check["label"]: (check["state"], check["count"]) for check in result["checks"]}
    assert states["Goals over 2.5"] == ("won", 3) and states["Cards over 3.5"] == ("won", 4)
    assert states["Corners over 9.5"] == ("won", 11)
    texts = [message["text"] for message in result["messages"]]
    assert any("Leg won" in text and "Goals over 2.5" in text for text in texts)
    assert not any("Fulham -0.75 is back" in text for text in texts)
