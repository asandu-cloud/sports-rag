"""Priced like this (D156): groups chosen by the pick's own price, judged against what that price said. Pure."""
from datetime import date, timedelta

import pytest

from data_platform import priced_groups as pg
from data_platform.priced_history import goal_chance, logit_distance

OVER_25 = {"market": "goals", "side": "over", "line": 2.5}
HOME_15 = {"market": "spreads", "side": "home", "line": -1.5}
CORNERS = {"market": "corners", "side": "over", "line": 8.5}
ROW = {"date": "2026-01-10", "season": "2025/26", "competition": "EPL", "home_id": 1, "away_id": 2, "home": "One",
       "away": "Two", "home_goals": 1, "away_goals": 1, "corners": 10, "home_mean": 1.4, "away_mean": 1.1,
       "corners_over": {}}


def row(day, home_id, away_id, hm, am, hg, ag, *, corners=10, over85=0.62, league="EPL"):
    return {**ROW, "date": (date(2025, 1, 1) + timedelta(days=day)).isoformat(), "competition": league,
            "home_id": home_id, "away_id": away_id, "home": f"T{home_id}", "away": f"T{away_id}",
            "home_goals": hg, "away_goals": ag, "corners": corners, "home_mean": hm, "away_mean": am,
            "corners_over": {8.5: over85}}


def make_history():
    rows = []
    for i in range(30):
        rows.append(row(2 * i, 10, 100 + i, 0.8 + i * 0.06, 1.0, i % 4, 1, corners=8 + i % 4, over85=0.5 + i * 0.01))
        rows.append(row(2 * i + 1, 200 + i, 20, 1.2, 0.6 + i * 0.05, 1, i % 3, corners=9 + i % 3, over85=0.6))
    return rows


@pytest.fixture
def history_fixture():
    return make_history()


def team_rows(team_id):
    out = []
    for r in make_history():
        if r["home_id"] == team_id:
            out.append({**r, "venue": "H"})
        elif r["away_id"] == team_id:
            out.append({**r, "venue": "A"})
    return out


@pytest.fixture
def card_fixture():
    picks = [{**OVER_25, "label": "Over 2.5 goals", "chance": 0.55, "typical_price": 1.75},
             {**HOME_15, "label": "T10 −1.5", "chance": 0.30, "typical_price": 3.1},
             {**CORNERS, "label": "Over 8.5 corners", "chance": 0.70, "typical_price": 1.36}]
    return {"block": {"most_likely": picks, "markets": []},
            "fixture": {"league": "EPL", "home_team": "T10", "away_team": "T20", "kickoff": "2026-12-16T15:00:00Z"}}


def test_tails_and_state_for_twelve_at_seventy():
    p = [0.7] * 12
    assert pg.upper_tail(p, 12) == pytest.approx(0.7 ** 12)
    assert pg.upper_tail(p, 11) == pytest.approx(0.0850, abs=1e-4)
    assert pg.ALPHA == 0.20  # chosen on the tuning seasons
    assert pg.state(p, 11, alpha=0.10) == "agrees" and pg.state(p, 10, alpha=0.10) == "in_line"  # P(X>=10)=0.2528
    assert pg.state(p, 11, alpha=0.05) == "in_line" and pg.state(p, 12, alpha=0.05) == "agrees"
    assert pg.state(p, 10, alpha=0.20) == "in_line"                               # 0.2528 > 0.20
    assert pg.state(p, 5, alpha=0.10) == "leans_against" and pg.state(p, 6, alpha=0.10) == "in_line"  # 0.0386, 0.1178
    assert pg.state(p, 6) == "leans_against" and pg.state(p, 7) == "in_line"      # at 0.20: P(X<=7)=0.2763
    assert pg.lower_tail(p, 12) == pytest.approx(1)


def test_tails_with_mixed_chances():
    assert pg.upper_tail([0.5, 0.8], 2) == pytest.approx(0.4)
    assert pg.lower_tail([0.5, 0.8], 0) == pytest.approx(0.1)
    assert pg.upper_tail([0.5, 0.8], 0) == pytest.approx(1)


def test_verdict_middle_is_in_line_with_the_price():
    assert pg.verdict(["in_line", "in_line", "in_line"]) == "In line with the price."
    assert pg.verdict(["agrees", "agrees", "in_line"]) == "Two of the three groups agree."
    assert pg.verdict(["agrees", "leans_against", "in_line"]) == "The groups are split."
    assert pg.verdict(["agrees", "agrees"]) == "Both groups agree."
    assert pg.verdict(["agrees", "agrees", "agrees"]) == "All three groups agree."
    assert pg.verdict(["agrees", "in_line", "in_line"]) == "Only one group clearly agrees."
    assert pg.verdict(["leans_against", "leans_against", "in_line"]) == "Two of the three groups lean against it."
    assert pg.verdict(["leans_against"] * 3) == "All three groups lean against it."
    assert pg.verdict(["leans_against"] * 2) == "Both groups lean against it."
    assert pg.verdict(["leans_against", "in_line"]) == "In line with the price."


def test_team_group_picks_closest_chance_not_win_odds(history_fixture):
    rows = pg.team_group(history_fixture, 10, OVER_25, 0.55, "2026-12-16", "2024-08-01", view="home")
    every = sorted((logit_distance(pg.past_chance(OVER_25, r, "home"), 0.55), r["date"]) for r in team_rows(10))
    assert len(rows) == 12 and {r["date"] for r in rows} == {d for _, d in every[:12]}
    assert [r["date"] for r in rows] == sorted((r["date"] for r in rows), reverse=True)  # newest first
    assert all(r["venue"] == "H" and 0 < r["chance"] < 1 for r in rows)


def test_team_group_uses_stand_in_roles():  # Review Focus 1
    past = {**ROW, "home_id": 99, "away_id": 20, "home_mean": 0.8, "away_mean": 2.0}  # team 20 played away
    assert pg.past_chance(HOME_15, {**past, "venue": "A"}, "home") == pytest.approx(goal_chance(HOME_15, 2.0, 0.8))
    assert pg.past_chance(HOME_15, {**past, "venue": "A"}, "away") == pytest.approx(goal_chance(HOME_15, 0.8, 2.0))


def test_corners_group_skips_matches_without_the_line(history_fixture):  # Review Focus 2
    assert pg.past_chance(CORNERS, {**ROW, "corners_over": {9.5: 0.5}}, "league") is None
    history = [{**r, "corners_over": {}} if r["home_id"] == 10 and r["date"] < "2025-01-21" else r
               for r in history_fixture]  # team 10's first ten matches have no corners prices
    rows = pg.team_group(history, 10, CORNERS, 0.7, "2026-12-16", "2024-08-01", view="home", n=30)
    assert len(rows) == 20


def test_goal_bet_skips_matches_without_a_fit():
    assert pg.past_chance(OVER_25, {**ROW, "home_mean": None, "away_mean": None}, "league") is None


def test_groups_exclude_tonight_and_later(history_fixture):  # Review Focus 4
    late = [row(700 + i, 10, 300 + i, 1.5, 1.0, 2, 1) for i in range(5)]  # 2026-12-01 onwards, some after tonight
    rows = pg.league_group(history_fixture + late, "EPL", OVER_25, 0.55, "2026-12-03", "2024-08-01", n=200)
    assert all(r["date"] < "2026-12-03" for r in rows) and len(rows) == 61  # only 2026-12-02 of the late five
    assert all(r["venue"] is None for r in rows)


def test_groups_respect_the_window(history_fixture):
    rows = pg.league_group(history_fixture, "EPL", OVER_25, 0.55, "2026-12-16", "2025-01-31", n=200)
    assert all(r["date"] >= "2025-01-31" for r in rows) and len(rows) == 30


def test_window_start():
    assert pg.window_start("2026-12-16") == "2024-08-01" and pg.window_start("2027-08-01") == "2025-08-01"
    assert pg.window_start("2027-07-31") == "2024-08-01"


def test_combined_counts_shared_matches_once():
    shared = {**ROW, "chance": 0.5, "venue": "H"}
    groups = [{"key": "home", "rows": [shared, {**ROW, "date": "2026-01-11", "chance": 0.5, "venue": "H"}],
               "results": [True, True]},
              {"key": "away", "rows": [{**shared, "venue": "A"}], "results": [True]}]
    found = pg.combined(groups)
    assert (found["won"], found["of"], found["expected"]) == (2, 2, 1.0)
    assert found["z"] == pytest.approx(1 / 0.5 ** 0.5, abs=0.01)  # z is kept to 2 decimals and found["state"] == "in_line"


def test_build_v2_payload_shape(card_fixture, history_fixture):
    out = pg.build_v2(card_fixture["block"], card_fixture["fixture"], history=history_fixture, team_ids=(10, 20),
                      figures={})
    assert out["evidence"] == {"version": "pick-evidence.v2", "since": "2024-08-01", "competition": "EPL",
                               "alpha": 0.20}
    first = out["picks"][0]
    assert first["verdict"] in pg.VERDICTS and isinstance(first["detail"], str)
    assert [g["key"] for g in first["groups"]] == ["home", "away", "league"]
    g = first["groups"][0]
    assert set(g) == {"key", "team", "won", "of", "expected", "state", "chance_from", "chance_to", "means", "matches"}
    assert g["team"] == "T10" and g["of"] == 12 and g["won"] == sum(m["won"] for m in g["matches"])
    assert g["expected"] == pytest.approx(round(sum(m["chance"] for m in g["matches"]), 1), abs=0.06)
    assert set(g["matches"][0]) >= {"date", "home", "away", "chance", "won", "venue"}
    assert "venue" not in first["groups"][2]["matches"][0]
    assert set(first["combined"]) == {"won", "of", "expected", "z", "state"}
    assert set(out["picks"]) == {0, 1, 2}  # each pick has its own groups, corners included


def test_build_v2_groups_differ_by_pick(card_fixture, history_fixture):
    out = pg.build_v2(card_fixture["block"], card_fixture["fixture"], history=history_fixture, team_ids=(10, 20),
                      figures={})
    dates = [{m["date"] for m in out["picks"][i]["groups"][0]["matches"]} for i in (0, 1)]
    assert dates[0] != dates[1]


def test_build_v2_outside_domestic_or_one_group_gives_no_evidence(card_fixture, history_fixture):
    ucl = {**card_fixture["fixture"], "league": "UCL"}
    assert pg.build_v2(card_fixture["block"], ucl, history=history_fixture, team_ids=(10, 20),
                       figures={})["evidence"] is None
    only_ten = [r for r in history_fixture if r["home_id"] == 10][:12]  # one team group, too few for the league
    out = pg.build_v2(card_fixture["block"], card_fixture["fixture"], history=only_ten, team_ids=(10, 20), figures={})
    assert out["evidence"] is None and out["picks"] == {}
    assert pg.build_v2(card_fixture["block"], card_fixture["fixture"], history=history_fixture, team_ids=None,
                       figures={})["evidence"] is None


def test_build_v2_detail_says_at_this_price(card_fixture, history_fixture):
    """Owner, 20 Dec: v2's detail line matches its rows ("at this price"); v1 keeps "at similar odds"."""
    from data_platform import pick_evidence

    out = pg.build_v2(card_fixture["block"], card_fixture["fixture"], history=history_fixture, team_ids=(10, 20),
                      figures={})
    record = out["picks"][1]["detail"]  # the handicap pick: the team's record
    assert record.startswith("T10 won ") and "matches at this price." in record and "similar odds" not in record
    league = [{**r, "venue": None} for r in history_fixture[:12]]
    draw = {"market": "moneyline", "side": "draw", "line": None, "chance": 0.3}
    groups = [{"key": "league", "rows": league}]
    assert pick_evidence.detail(draw, groups, [], "T10", "T20", at="at this price").endswith(
        "league matches at this price were drawn.")
    assert pick_evidence.detail(draw, groups, [], "T10", "T20").endswith("league matches at similar odds were drawn.")
