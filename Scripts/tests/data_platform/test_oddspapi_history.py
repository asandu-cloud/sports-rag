"""OddsPapi history backfill (D158, plan 2026-12-18-oddspapi-history-backfill): a match's price history becomes
the price table's rows, in API-Football's bet ids and words. No network: bodies are built here in OddsPapi's shape."""
from __future__ import annotations

from datetime import datetime, timezone

from data_platform import new_markets
from data_platform.services import oddspapi_history as oh

KICKOFF = datetime(2026, 3, 14, 15, 0, tzinfo=timezone.utc)

# A slice of OddsPapi's /v4/markets catalogue, in its own shape.
CATALOGUE = [
    {"marketId": 10224, "sportId": 10, "playerProp": False, "period": "fulltime", "marketType": "teamtotals-team1",
     "handicap": 0.5, "outcomes": [{"outcomeName": "Over", "outcomeId": 10224}, {"outcomeName": "Under", "outcomeId": 10225}]},
    {"marketId": 101902, "sportId": 10, "playerProp": False, "period": "fulltime", "marketType": "doublechance",
     "handicap": 0.0, "outcomes": [{"outcomeName": "1X", "outcomeId": 101902}, {"outcomeName": "12", "outcomeId": 101903},
                                   {"outcomeName": "2X", "outcomeId": 101904}]},
    {"marketId": 102041, "sportId": 10, "playerProp": False, "period": "fulltime", "marketType": "highestscoringh",
     "handicap": 0.0, "outcomes": [{"outcomeName": "1st", "outcomeId": 102041}, {"outcomeName": "X", "outcomeId": 102042},
                                   {"outcomeName": "2nd", "outcomeId": 102043}]},
    {"marketId": 1028, "sportId": 10, "playerProp": False, "period": "fulltime", "marketType": "spreads",
     "handicap": -1.5, "outcomes": [{"outcomeName": "1", "outcomeId": 1028}, {"outcomeName": "2", "outcomeId": 1029}]},
    {"marketId": 5020, "sportId": 10, "playerProp": False, "period": "p1", "marketType": "totals",
     "handicap": 1.5, "outcomes": [{"outcomeName": "Over", "outcomeId": 5020}, {"outcomeName": "Under", "outcomeId": 5021}]},
    {"marketId": 9000, "sportId": 10, "playerProp": False, "period": "fulltime", "marketType": "oddeven",
     "handicap": 0.0, "outcomes": [{"outcomeName": "Odd", "outcomeId": 9000}, {"outcomeName": "Even", "outcomeId": 9001}]},
    {"marketId": 9100, "sportId": 10, "playerProp": True, "period": "fulltime", "marketType": "totals",
     "handicap": 0.5, "outcomes": [{"outcomeName": "Over", "outcomeId": 9100}]},
]


def entry(minutes_before, price, active=True):
    when = KICKOFF.timestamp() - minutes_before * 60
    stamp = datetime.fromtimestamp(when, timezone.utc).isoformat().replace("+00:00", "Z")
    return {"createdAt": stamp, "price": price, "active": active}


def body(slug, markets):
    return {"bookmakers": {slug: {"markets": {str(mid): {"outcomes": {str(oid): {"players": {"0": entries}}
                                                                    for oid, entries in outcomes.items()}}
                                              for mid, outcomes in markets.items()}}}}


def test_market_map_covers_every_new_market_bet():
    reached = set(oh.MARKETS.values())
    assert new_markets.BET_IDS | {1, 4, 5, 8, 45} <= reached
    assert oh.MARKETS[("totals-bookings", "fulltime")] == 80
    assert oh.MARKETS[("teamtotals-team2", "p2")] == 108
    assert oh.MARKETS[("spreads", "p1")] == 19
    assert ("drawnobet", "fulltime") not in oh.MARKETS


def test_last_active_price_before_kickoff():
    cat = oh.catalogue(CATALOGUE)
    bodies = {"pinnacle": body("pinnacle", {10224: {
        10224: [entry(300, 1.30), entry(30, 1.25), entry(-5, 1.10)],       # moved after kickoff: 1.25 counts
        10225: [entry(300, 3.40), entry(20, 3.60, active=False)]}})}         # suspended last: no price
    rows = oh.rows(bodies, cat, KICKOFF)
    assert rows == [("Pinnacle", 16, "Over", 0.5, 1.25, entry(30, 0)["createdAt"].replace("Z", "+00:00"))]


def test_spreads_stored_as_api_football_does():
    cat = oh.catalogue(CATALOGUE)
    bodies = {"bet365.es": body("bet365.es", {1028: {1028: [entry(60, 2.10)], 1029: [entry(60, 1.75)]}})}
    rows = {(r[2], r[3], r[4]) for r in oh.rows(bodies, cat, KICKOFF)}
    assert rows == {("Home", -1.5, 2.10), ("Away", -1.5, 1.75)}  # API-Football's "Away -1.5": away gets +1.5


def test_double_chance_and_highest_half_selections():
    cat = oh.catalogue(CATALOGUE)
    bodies = {"pinnacle": body("pinnacle", {
        101902: {101902: [entry(10, 1.30)], 101903: [entry(10, 1.33)], 101904: [entry(10, 2.40)]},
        102041: {102041: [entry(10, 3.10)], 102042: [entry(10, 3.40)], 102043: [entry(10, 2.05)]}})}
    found = {(r[1], r[2], r[3]) for r in oh.rows(bodies, cat, KICKOFF)}
    assert found == {(12, "Home/Draw", None), (12, "Home/Away", None), (12, "Draw/Away", None),
                     (11, "1st Half", None), (11, "Draw", None), (11, "2nd Half", None)}
    assert {new_markets.side_of(b, s) for b, s, _ in found} == {"home_draw", "home_away", "draw_away", "first",
                                                                  "equal", "second"}


def test_unknown_market_ignored():
    cat = oh.catalogue(CATALOGUE)
    assert "9000" not in cat and "9100" not in cat
    assert cat["5020"][0] == 6 and cat["5020"][2] == 1.5
    bodies = {"pinnacle": body("pinnacle", {9000: {9000: [entry(10, 1.9)]}, 77777: {1: [entry(10, 2.0)]}})}
    assert oh.rows(bodies, cat, KICKOFF) == []
