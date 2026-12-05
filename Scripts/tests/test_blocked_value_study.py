"""Blocked Value picks against Pinnacle's true close (D146): which picks, the close, the grade and the report."""
from datetime import datetime, timedelta, timezone

import pytest

from Scripts.data_platform import oddspapi
from Scripts.ops import blocked_value_study as study

KICKOFF = datetime(2026, 11, 28, 15, tzinfo=timezone.utc)
MARKETS = [
    {"marketId": 1010, "marketType": "totals", "handicap": 2.5, "period": "fulltime", "playerProp": False, "sportId": 10,
     "outcomes": [{"outcomeId": 1010, "outcomeName": "Under"}, {"outcomeId": 1011, "outcomeName": "Over"}]},
    {"marketId": 1050, "marketType": "spreads", "handicap": -0.5, "period": "fulltime", "playerProp": False, "sportId": 10,
     "outcomes": [{"outcomeId": 1050, "outcomeName": "1"}, {"outcomeId": 1051, "outcomeName": "2"}]},
]
INDEX = oddspapi.market_index(MARKETS)


def result(group, side, line, odds, *, status="not_confirmed", reason="history_error", odds_id="id1", book="Pinnacle"):
    return {"market": {"group": group}, "decision": {
        "status": "no_bet", "model_probability": 0.6, "expected_value": 0.05,
        "quote": {"bookmaker": book, "line": line, "odds": odds, "side": side}},
        "context": {"price_confirmation": {"status": status, "reason": reason, "oddspapi_fixture_id": odds_id}}}


def read(hours_before, *results, fixture="100", kickoff=KICKOFF):
    return {"fixture": fixture, "league": "EPL", "home": "Arsenal", "away": "Chelsea", "kickoff": kickoff.isoformat(),
            "evaluated_at": (kickoff - timedelta(hours=hours_before)).replace(tzinfo=None),
            "read_json": {"canonical_results": list(results)}}


def entry(minutes_before, price):
    return {"createdAt": (KICKOFF - timedelta(minutes=minutes_before)).isoformat().replace("+00:00", "Z"),
            "price": price, "active": True}


PINNACLE = {"bookmakers": {"pinnacle": {"markets": {
    "1010": {"outcomes": {"1011": {"players": {"0": [entry(300, 2.10), entry(3, 1.95), entry(-10, 1.40)]}},
                          "1010": {"players": {"0": [entry(300, 1.80), entry(3, 1.95)]}}}},
    "1050": {"outcomes": {"1050": {"players": {"0": [entry(60, 1.90)]}},
                          "1051": {"players": {"0": [entry(60, 2.00)]}}}}}}}}


class Client:
    def __init__(self, status=200):
        self.status, self.calls = status, []

    def get(self, path, **params):
        self.calls.append((path, params))
        if self.status != 200:
            raise oddspapi.OddsPapiError(path, self.status, None, code="RESTRICTED_ACCESS")
        return PINNACLE


FINISHED = {"status": "FT", "kickoff": KICKOFF, "home_goals": 2, "away_goals": 1, "corners_home": 6,
            "corners_away": 3}


def test_each_blocked_pick_once_as_its_last_blocked_read_before_kickoff_quoted_it():
    picks = study.blocked_picks([
        read(30, result("goals", "Over", 2.5, 2.05), result("btts", "yes", None, 1.8)),
        read(4, result("goals", "Over", 2.5, 2.00)),
        read(-1, result("goals", "Over", 2.5, 1.50)),  # after kickoff: left out
        read(5, result("corners", "under", 9.5, 1.9, status="confirmed")),  # passed the check: not blocked
    ])
    assert [(p["market"], p["odds"], p["reads"], p["still_chosen"]) for p in picks] == [
        ("btts", 1.8, 1, False), ("goals", 2.00, 2, True)]  # btts was not in the last read: it dropped out
    goals = picks[1]
    assert goals["hours_before_kickoff"] == 4 and goals["first_blocked_at"] == KICKOFF - timedelta(hours=30)
    assert goals["oddspapi_fixture_id"] == "id1" and goals["reason"] == "history_error"


def test_the_close_is_measured_as_the_scorecard_measures_it():
    picks = study.blocked_picks([read(4, result("goals", "Over", 2.5, 2.10))])
    client = Client()
    [row] = study.measure(picks, {"100": FINISHED}, client, INDEX)
    assert row["fair_close"] == pytest.approx(0.5)  # Pinnacle 1.95 / 1.95 at 3 minutes, in-play price ignored
    assert row["value_at_close"] == pytest.approx(2.10 * 0.5 - 1)
    assert row["outcome"] == "hit" and row["profit"] == pytest.approx(1.10)
    # At the read, 4 hours out, Pinnacle had over at 2.10 and under at 1.80: it then moved toward the over
    assert row["fair_at_read"] < 0.5 and row["move"] == pytest.approx(0.5 - row["fair_at_read"])
    assert row["value_at_read_pinnacle"] == pytest.approx(2.10 * row["fair_at_read"] - 1)
    assert client.calls == [("/v4/historical-odds", {"fixtureId": "id1", "bookmakers": "pinnacle"})]


def test_a_handicap_pick_named_by_team_is_measured_and_graded():
    picks = study.blocked_picks([read(4, result("spreads", "Chelsea", 0.5, 2.05))])
    [row] = study.measure(picks, {"100": FINISHED}, Client(), INDEX)
    assert row["fair_close"] == pytest.approx((1 / 2.0) / (1 / 1.9 + 1 / 2.0), abs=0.01)
    assert row["outcome"] == "miss" and row["profit"] == -1.0  # Chelsea +0.5 lost 2-1


def test_unplayed_matches_and_cards_grades_are_left_out():
    picks = study.blocked_picks([read(4, result("cards", "over", 4.5, 1.9)),
                                 read(4, result("goals", "Over", 2.5, 2.0), fixture="200")])
    rows = study.measure(picks, {"100": FINISHED, "200": {**FINISHED, "status": "PST"}}, Client(), INDEX)
    cards, postponed = sorted(rows, key=lambda r: r["fixture"])
    assert cards["outcome"] is None and cards["close"]["reason"] == "line_not_in_history"
    assert postponed["close"]["reason"] == "not_played" and postponed["value_at_close"] is None


def test_matches_without_a_stored_oddspapi_id_are_looked_up_in_the_lists():
    picks = study.blocked_picks([read(4, result("goals", "Over", 2.5, 2.0, odds_id=None))])
    asked = []

    def fixture_ids(predictions):
        asked.extend(p["fixture_id"] for p in predictions)
        return {"100": "id9"}, set()

    [row] = study.measure(picks, {"100": FINISHED}, Client(), INDEX, fixture_ids=fixture_ids)
    assert asked == ["100"] and row["oddspapi_fixture_id"] == "id9" and row["value_at_close"] is not None
    [unlisted] = study.measure(picks, {"100": FINISHED}, Client(), INDEX)
    assert unlisted["close"]["reason"] == "fixture_not_matched"


def test_a_refused_history_stops_the_study():
    picks = study.blocked_picks([read(4, result("goals", "Over", 2.5, 2.0))])
    with pytest.raises(study.Refused):
        study.measure(picks, {"100": FINISHED}, Client(status=403), INDEX)


def test_the_summary_and_report():
    picks = study.blocked_picks([read(4, result("goals", "Over", 2.5, 2.10)),
                                 read(30, result("goals", "Under", 2.5, 1.80), fixture="200")])
    rows = study.measure(picks, {"100": FINISHED, "200": FINISHED}, Client(), INDEX)
    card = study.summary(rows)
    assert card["all"]["measured"] == 2 and card["all"]["beat_close"] == 1
    assert card["all"]["value_at_close"] == pytest.approx(((2.10 * 0.5 - 1) + (1.80 * 0.5 - 1)) / 2)
    assert card["all"]["won"] == 1 and card["all"]["lost"] == 1 and card["all"]["roi"] == pytest.approx((1.10 - 1) / 2)
    assert set(card["timing"]) == {"under 6 hours before kickoff", "6 hours or more before kickoff"}
    text = study.markdown(card, since="2026-11-18", generated_at=datetime(2026, 12, 5, tzinfo=timezone.utc))
    assert "Value at Pinnacle's close: **-2.5%**" in text and "| goals | 2 | 2 |" in text
