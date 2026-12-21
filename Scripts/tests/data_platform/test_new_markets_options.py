"""New markets (D158, plan 2026-12-17-new-markets task 4): options from prices. One bookmaker's sides of one line are
devigged together (power), the chance is the median across bookmakers, the typical price is today's."""
from __future__ import annotations

import statistics

import pytest

from data_platform import devig
from data_platform import new_markets as nm

HOME, AWAY = "Arsenal", "Chelsea"


def row(book, bet_id, selection, line, price):
    return {"bookmaker": book, "bet_id": bet_id, "selection": selection, "line": line, "price": price}


def by_side(options):
    return {(o["side"], o["line"]): o for o in options}


def test_total_line_chance_is_power_median():
    rows = [row("A", 6, "Over", 1.5, 1.90), row("A", 6, "Under", 1.5, 1.90),
            row("B", 6, "Over", 1.5, 1.80), row("B", 6, "Under", 1.5, 2.00)]
    found = nm.options(rows, home=HOME, away=AWAY)
    over, under = found["h1_goals"]
    b_over, b_under = devig.power([1.80, 2.00])
    assert (over["side"], under["side"]) == ("over", "under")
    assert over["chance"] == pytest.approx(statistics.median([0.5, b_over]))
    assert under["chance"] == pytest.approx(statistics.median([0.5, b_under]))
    assert over == {"market": "h1_goals", "side": "over", "line": 1.5, "label": "Over 1.5 goals in the first half",
                    "chance": over["chance"], "typical_price": 1.85, "long_shot": False}
    assert under["typical_price"] == 1.95


def test_double_chance_sums_to_two():
    rows = [row("A", 12, "Home/Draw", None, 1.30), row("A", 12, "Home/Away", None, 1.33),
            row("A", 12, "Draw/Away", None, 1.75),
            row("B", 12, "Home/Draw", None, 1.28), row("B", 12, "Home/Away", None, 1.30),
            row("B", 12, "Draw/Away", None, 1.72)]
    found = nm.options(rows, home=HOME, away=AWAY)["double_chance"]
    assert [o["side"] for o in found] == ["home_draw", "home_away", "draw_away"]
    assert sum(o["chance"] for o in found) == pytest.approx(2.0)
    assert all(0 < o["chance"] < 1 for o in found)
    assert found[0]["label"] == "Arsenal or draw" and found[0]["line"] is None


def test_handicap_sides_take_their_own_line():
    rows = [row(b, 56, "Home", -1.5, 1.90) for b in "AB"] + [row(b, 56, "Away", -1.5, 1.90) for b in "AB"] \
        + [row(b, 56, "Home", 0.5, 1.50) for b in "AB"] + [row(b, 56, "Away", 0.5, 2.60) for b in "AB"]
    found = nm.options(rows, home=HOME, away=AWAY)["corners_spreads"]
    assert [(o["side"], o["line"]) for o in found] == [("home", -1.5), ("away", 1.5), ("home", 0.5), ("away", -0.5)]
    assert found[1]["label"] == "Chelsea +1.5 corners" and found[1]["chance"] == pytest.approx(0.5)


def test_one_book_is_left_out():
    rows = [row("A", 16, "Over", 1.5, 2.20), row("A", 16, "Under", 1.5, 1.65),
            row("A", 16, "Over", 0.5, 1.20), row("A", 16, "Under", 0.5, 4.50),
            row("B", 16, "Over", 0.5, 1.22), row("B", 16, "Under", 0.5, 4.20), row("B", 16, "Over", 1.5, 2.25)]
    found = nm.options(rows, home=HOME, away=AWAY)["home_goals"]
    assert [(o["side"], o["line"]) for o in found] == [("over", 0.5), ("under", 0.5)]
    assert nm.options(rows[:2], home=HOME, away=AWAY) == {}


def test_whole_and_quarter_lines_left_out():
    rows = [row(b, 80, side, line, 1.90) for b in "AB" for side in ("Over", "Under") for line in (4.0, 4.25, 4.5)]
    found = nm.options(rows, home=HOME, away=AWAY)["cards"]
    assert {o["line"] for o in found} == {4.5}


@pytest.mark.parametrize("bet_id, market, raw, sides", [
    (13, "h1_moneyline", ("Home", "Draw", "Away"), ("home", "draw", "away")),
    (3, "h2_moneyline", ("Home", "Draw", "Away"), ("home", "draw", "away")),
])
def test_three_way_markets_sum_to_one(bet_id, market, raw, sides):
    prices = {"A": (2.80, 2.10, 4.00), "B": (2.70, 2.20, 3.90)}
    rows = [row(b, bet_id, sel, None, p) for b, ps in prices.items() for sel, p in zip(raw, ps)]
    found = nm.options(rows, home=HOME, away=AWAY)[market]
    assert [o["side"] for o in found] == list(sides)
    assert sum(o["chance"] for o in found) == pytest.approx(1.0)


def test_rows_from_result_reads_the_priced_result():
    rows = [row("A", 12, "Home/Draw", None, 1.30)]
    results = [{"market": {"key": "totals"}, "context": {}},
               {"market": {"key": "priced_markets"}, "context": {"priced_rows": rows}}]
    assert nm.rows_from_result(results) == rows
    assert nm.rows_from_result(results[:1]) == [] and nm.rows_from_result([]) == []


def test_card_handicap_sides_take_their_own_line():
    """Bet 81 as the price table stores it: the home side's line on both rows, like the corners handicap."""
    rows = [row(b, 81, side, -0.5, p) for b, (h, a) in {"A": (2.08, 1.72), "B": (2.07, 1.70)}.items()
            for side, p in (("Home", h), ("Away", a))]
    found = nm.options(rows, home=HOME, away=AWAY)["cards_spreads"]
    assert [(o["side"], o["line"]) for o in found] == [("home", -0.5), ("away", 0.5)]
    assert sum(o["chance"] for o in found) == pytest.approx(1.0)
    assert found[0]["label"] == f"{HOME} −0.5 cards"


def test_team_cards_without_the_other_team_still_offered():
    """A match with home team cards but no away team cards shows what it has."""
    rows = [row(b, 82, side, 1.5, p) for b in "AB" for side, p in (("Over", 1.85), ("Under", 1.95))]
    found = nm.options(rows, home=HOME, away=AWAY)
    assert set(found) == {"home_cards"} and [o["side"] for o in found["home_cards"]] == ["over", "under"]
