"""Priced like this (D156): a past match's chance for a pick, from its goal means or its corners prices. Pure."""
import math

import pytest

from data_platform import fair_prices, market_goals
from data_platform import priced_history as ph


def test_goal_chance_matches_market_goals_for_totals():
    assert ph.goal_chance({"market": "goals", "side": "over", "line": 2.5}, 1.5, 1.2) == pytest.approx(
        market_goals.over_probability(1.5, 1.2, 2.5), abs=1e-6)


def test_goal_chance_sides_sum_to_one():
    yes, no = ({"market": "btts", "side": s} for s in ("yes", "no"))
    home, away = {"market": "spreads", "side": "home", "line": -1.5}, {"market": "spreads", "side": "away", "line": 1.5}
    assert ph.goal_chance(yes, 1.6, 0.9) + ph.goal_chance(no, 1.6, 0.9) == pytest.approx(1, abs=1e-6)
    assert ph.goal_chance(home, 1.6, 0.9) + ph.goal_chance(away, 1.6, 0.9) == pytest.approx(1, abs=1e-6)


def test_goal_chance_flips_roles_for_away_venue():
    row = {"home_mean": 1.8, "away_mean": 0.7, "venue": "A"}  # the group's team played away
    assert ph.stand_in_means(row, "home") == (0.7, 1.8)
    assert ph.stand_in_means(row, "away") == (1.8, 0.7)
    assert ph.stand_in_means({**row, "venue": None}, "league") == (1.8, 0.7)


def test_corners_over_chance_needs_min_books_and_exact_line():
    books = [{"corners": {"8.5": {"over": 1.36, "under": 3.1}}}] * fair_prices.MIN_BOOKS
    expected = ph._line_selection()._two_way_fair(1.36, 3.1)[0]
    assert ph.corners_over_chance(books, 8.5) == pytest.approx(expected)
    assert ph.corners_over_chance(books, 9.5) is None
    assert ph.corners_over_chance(books[:fair_prices.MIN_BOOKS - 1], 8.5) is None
    assert ph.corners_chance({"market": "corners", "side": "under", "line": 8.5}, {8.5: 0.7}) == pytest.approx(0.3)
    assert ph.corners_chance({"market": "corners", "side": "over", "line": 9.5}, {8.5: 0.7}) is None


def test_fit_targets_use_home_line_and_fit_rejects_large_error():
    t = ph.fit_targets([1.6, 4.0, 5.5], [1.8, 2.0], (-0.75, 1.95, 1.95))
    assert set(t["handicaps"]) == {-0.75} and set(t["totals"]) == {2.5} and len(t["1x2"]) == 3
    assert t["handicaps"][-0.75] == pytest.approx(0.5)
    assert ph.fit(t)["home"] > ph.fit(t)["away"]
    assert ph.fit({"1x2": [0.9, 0.05, 0.05], "totals": {2.5: 0.1}}) is None  # contradictory: error over 0.005


def test_logit_distance_clamps_extremes():
    assert math.isfinite(ph.logit_distance(0.0, 1.0)) and ph.logit_distance(0.6, 0.6) == 0
