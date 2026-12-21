"""Priced like this for the new markets (D158, plan 2026-12-18-priced-like-this-new-markets task 3): a Most likely pick
in a new market gets its groups from the past-chances file, each past match read from the team's own side."""
from datetime import date, timedelta

import pytest

from data_platform import priced_groups as pg
from Scripts.tests.data_platform.test_priced_groups import card_fixture, history_fixture  # noqa: F401 (fixtures)

PICK = {"market": "home_goals", "side": "over", "line": 1.5, "label": "T10 over 1.5 goals", "chance": 0.55,
        "typical_price": 1.75}
SINCE = "2026-01-13"


def chance_row(fixture_id, day, home_id, away_id, market, side, line, chance, result, league="EPL"):
    return {"fixture_id": fixture_id, "date": (date(2026, 1, 13) + timedelta(days=day)).isoformat(), "season": 2025,
            "competition": league, "home_id": home_id, "away_id": away_id, "home": f"T{home_id}",
            "away": f"T{away_id}", "market": market, "side": side, "line": line, "chance": chance, "result": result}


def make_chances():
    """T10 home 10 and away 6 (its own goals: home_goals at home, away_goals away); T20 away 8 and home 6 (tonight's
    home side's goals: home_goals when T20 is away, away_goals when T20 is home); 30 more league matches."""
    rows, fid = [], 1000
    for i in range(10):
        rows.append(chance_row(fid := fid + 1, i, 10, 300 + i, "home_goals", "over", 1.5, 0.45 + 0.02 * i,
                               "won" if i % 2 else "lost"))
    for i in range(6):
        rows.append(chance_row(fid := fid + 1, 20 + i, 400 + i, 10, "away_goals", "over", 1.5, 0.50 + 0.01 * i,
                               "won"))
    for i in range(8):
        rows.append(chance_row(fid := fid + 1, 40 + i, 500 + i, 20, "home_goals", "over", 1.5, 0.52, "lost"))
    for i in range(6):
        rows.append(chance_row(fid := fid + 1, 60 + i, 20, 600 + i, "away_goals", "over", 1.5, 0.56, "won"))
    for i in range(30):
        rows.append(chance_row(fid := fid + 1, 80 + i, 700 + i, 800 + i, "home_goals", "over", 1.5, 0.4 + 0.01 * i,
                               "won" if i % 3 else "lost"))
    return rows


def by_market(rows):
    out = {}
    for r in rows:
        out.setdefault(r["market"], []).append(r)
    return out


def card(pick=PICK):
    return {"most_likely": [pick], "markets": []}, {"league": "EPL", "home_team": "T10", "away_team": "T20",
                                                    "kickoff": "2026-12-16T15:00:00Z"}


def build(rows, pick=PICK, **kw):
    block, fixture = card(pick)
    return pg.build_v2(block, fixture, history=[], team_ids=(10, 20), figures={}, chances=by_market(rows),
                       chances_since=SINCE, **kw)


def test_new_market_pick_gets_groups():
    out = build(make_chances())
    found = out["picks"][0]
    assert [g["key"] for g in found["groups"]] == ["home", "away", "league"]
    home, away, league = found["groups"]
    assert home["team"] == "T10" and home["of"] == 12 and {m["venue"] for m in home["matches"]} == {"H", "A"}
    assert away["team"] == "T20" and away["of"] == 12
    assert {m["venue"] for m in away["matches"]} == {"H", "A"}  # T20's home matches read away_goals (the flip)
    assert league["of"] == 40 and "venue" not in league["matches"][0]
    assert home["won"] == sum(m["won"] for m in home["matches"])
    assert set(home["matches"][0]) == {"date", "season", "competition", "home", "away", "venue", "chance", "won"}
    assert home["matches"][0]["season"] == "2025/26"
    assert home["means"] is None and found["detail"] is None and found["verdict"] in pg.VERDICTS
    assert set(found["combined"]) == {"won", "of", "expected", "z", "state"}


def test_unpriced_past_match_left_out():
    rows = make_chances()
    # a T10 home match priced only on another line, and one voided: neither joins a group
    rows.append(chance_row(5000, 150, 10, 999, "home_goals", "over", 2.5, 0.55, "won"))
    rows.append(chance_row(5001, 151, 10, 998, "home_goals", "over", 1.5, 0.55, "void"))
    home = build(rows)["picks"][0]["groups"][0]
    dates = {m["date"] for m in home["matches"]}
    assert (date(2026, 1, 13) + timedelta(days=150)).isoformat() not in dates
    assert (date(2026, 1, 13) + timedelta(days=151)).isoformat() not in dates


def test_pick_needs_two_groups():
    t10_only = [r for r in make_chances() if 10 in (r["home_id"], r["away_id"])]
    out = build(t10_only)
    assert out["picks"] == {} and out["evidence"] is None
    corners = {"market": "home_corners", "side": "over", "line": 4.5, "label": "T10 over 4.5 corners", "chance": 0.5}
    six = [chance_row(9000 + i, i, 10, 300 + i, "home_corners", "over", 4.5, 0.5, "won") for i in range(6)] + \
          [chance_row(9100 + i, i, 20, 400 + i, "away_corners", "over", 4.5, 0.5, "lost") for i in range(6)]
    assert [g["of"] for g in build(six, pick=corners)["picks"][0]["groups"]] == [6, 6]  # corners: six is enough


def test_five_markets_unchanged(card_fixture, history_fixture):  # noqa: F811
    today = pg.build_v2(card_fixture["block"], card_fixture["fixture"], history=history_fixture, team_ids=(10, 20),
                        figures={})
    widened = pg.build_v2(card_fixture["block"], card_fixture["fixture"], history=history_fixture, team_ids=(10, 20),
                          figures={}, chances=by_market(make_chances()), chances_since=SINCE)
    assert widened == today


def test_since_is_the_real_start():
    out = build(make_chances())
    assert out["picks"][0]["since"] == SINCE  # on the pick
    assert out["evidence"]["since"] == pg.window_start("2026-12-16")  # the card keeps today's window
    before = build([dict(r, date="2027-01-01") for r in make_chances()])  # all after kickoff: none counts
    assert before["picks"] == {}


def test_card_pick_says_how_far_back_its_history_reaches():
    """Team cards are priced from the price table only (from 6 Oct): the pick's ``since`` is its own market's start,
    not the file's (Review Focus 5)."""
    swap = {"home_goals": "home_cards", "away_goals": "away_cards"}
    rows = [dict(r, market=swap[r["market"]], date=(date(2026, 10, 6) + timedelta(days=i // 2)).isoformat())
            for i, r in enumerate(make_chances())]
    pick = {**PICK, "market": "home_cards", "label": "T10 over 1.5 cards"}
    out = build(rows, pick=pick)
    assert out["picks"][0]["since"] == "2026-10-06"
    assert build(make_chances())["picks"][0]["since"] == SINCE  # a market the file holds from its start


def test_card_handicap_pick_reads_each_team_from_its_own_side():
    rows, fid = [], 5000
    for i in range(10):  # T10 at home, giving the line: home -0.5
        rows.append(chance_row(fid := fid + 1, 270 + i, 10, 300 + i, "cards_spreads", "home", -0.5, 0.48, "won"))
    for i in range(8):  # T20 away: tonight's home side's bet read from T20's side is the away side +0.5
        rows.append(chance_row(fid := fid + 1, 290 + i, 500 + i, 20, "cards_spreads", "home", -0.5, 0.50, "lost"))
    pick = {**PICK, "market": "cards_spreads", "side": "home", "line": -0.5, "label": "T10 −0.5 cards"}
    found = build(rows, pick=pick)["picks"][0]
    groups = {g["key"]: g for g in found["groups"]}
    assert groups["home"]["of"] == 10 and groups["home"]["won"] == 10
    assert found["since"] == "2026-10-10"
