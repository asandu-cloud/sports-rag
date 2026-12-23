"""New markets (D158, plan 2026-12-17-new-markets task 5): the card's wide list, double chance in the ±0.5 handicap's
place, and picks that come from three families and can all win together on first-half and second-half scores. A read
that did not record ``SPIX_NEW_MARKETS=on`` keeps today's output exactly."""
import itertools

import pytest

from data_platform import new_markets as nm
from data_platform import recommendations as rec
from Scripts.tests.data_platform.test_recommendations import METRICS, all_markets_results, mk, with_switches


def row(book, bet_id, selection, line, price):
    return {"bookmaker": book, "bet_id": bet_id, "selection": selection, "line": line, "price": price}


def pair(bet_id, line, over, under):
    """Two bookmakers on an over/under line, the second a cent apart."""
    return [row("A", bet_id, "Over", line, over), row("A", bet_id, "Under", line, under),
            row("B", bet_id, "Over", line, over + 0.01), row("B", bet_id, "Under", line, under - 0.01)]


ROWS = (
    [row(b, 12, sel, None, p) for b, ps in {"A": (1.40, 1.30, 1.95), "B": (1.38, 1.32, 1.90)}.items()
     for sel, p in zip(("Home/Draw", "Home/Away", "Draw/Away"), ps)]
    + pair(80, 4.5, 1.85, 1.95)  # cards
    + pair(6, 1.5, 3.00, 1.40)  # first-half goals: under 1.5 is likely
    + pair(57, 4.5, 1.90, 1.90)  # home corners
)


def priced(rows=ROWS):
    return {"market": {"key": "priced_markets", "group": "priced_markets"},
            "fixture": {"home_team": "Lyon", "away_team": "Lens"}, "projection": {"value": None},
            "decision": {"status": "unavailable"}, "context": {"priced_rows": list(rows)}}


def wide_read(**switches):
    return with_switches(all_markets_results() + [priced()], SPIX_NEW_MARKETS="on", **switches)


def block(results):
    return rec.block(results, selections=[], metrics=METRICS, prices_as_of=None)


def plain(picks):
    return [{k: v for k, v in p.items() if k != "why"} for p in picks]


def test_old_read_keeps_five_markets_and_half_handicap(monkeypatch):
    monkeypatch.setenv("SPIX_NEW_MARKETS", "on")  # the live switch never changes a read made before it
    today = all_markets_results()
    with_rows = all_markets_results() + [priced()]
    assert rec.options(with_rows) == rec.options(today)
    assert set(rec.options(with_rows)) == set(rec.MARKETS)
    assert {(o["side"], o["line"]) for o in rec.options(with_rows)["spreads"]} == {("home", -0.5), ("away", 0.5)}
    old = block(with_rows)
    assert old == block(today) and "options_list" not in old
    assert [m["market"] for m in old["markets"]] == list(rec.MARKETS)
    assert all("spix_leans" not in m for m in old["markets"])
    off = with_switches(all_markets_results() + [priced()], SPIX_NEW_MARKETS="off")
    assert block(off) == block(with_switches(all_markets_results(), SPIX_NEW_MARKETS="off"))


def test_wide_replaces_half_handicap_with_double_chance():
    found = rec.options(wide_read())
    assert not [o for o in found["spreads"] if abs(o["line"]) == 0.5]
    assert [o["side"] for o in found["double_chance"]] == ["home_draw", "home_away", "draw_away"]
    assert found["double_chance"][0]["label"] == "Lyon or draw"
    assert {o["line"] for o in found["cards"]} == {4.5}
    assert set(rec.MARKETS) <= set(found) and {"h1_goals", "home_corners"} <= set(found)


def test_wide_block_keeps_version_and_adds_list():
    b = block(wide_read())
    assert b["version"] == "recommendations.v1" and b["options_list"] == "wide.v1"
    names = [m["market"] for m in b["markets"]]
    assert names == [m for m in nm.WIDE_ORDER if m in names]
    assert set(rec.MARKETS) <= set(names) and "double_chance" in names and "h2_goals" not in names  # no prices


def test_new_markets_say_more_likely():
    leans = {m["market"]: m["spix_leans"] for m in block(wide_read())["markets"]}
    assert all(leans[m] is True for m in rec.MARKETS)
    assert all(leans[m] is False for m in ("double_chance", "cards", "h1_goals", "home_corners"))


def test_likeliest_draws_from_every_market():
    """Owner, 23 Dec: every market of the wide list can be a Most likely pick, today's five and the new ones."""
    rows = [r for r in ROWS if r["bet_id"] != 6] + pair(6, 1.5, 3.60, 1.33)  # first-half under 1.5 at about 73%
    picks = block(with_switches(all_markets_results() + [priced(rows)], SPIX_NEW_MARKETS="on"))["most_likely"]
    names = [p["market"] for p in picks]
    assert names[:2] == ["double_chance", "h1_goals"]  # a new market in Most likely, the likeliest of its family
    assert "goals" not in names  # under 3.5 goals is the same family, so it gives way
    assert len(picks) == 3 and len({nm.FAMILY.get(n, n) for n in names}) == 3


def test_likeliest_wide_keeps_one_bet_a_family_that_can_all_win_together():
    over_1_5 = mk("goals", "over", 1.5, 0.78, 1.30)
    h1_under = mk("h1_goals", "under", 1.5, 0.74, 1.35)  # the goals family again
    home_draw = mk("double_chance", "home_draw", None, 0.72, 1.36)
    home_win = mk("moneyline", "home", None, 0.71, 1.38)  # the result family again
    cards = mk("home_cards", "over", 0.5, 0.70, 1.40)
    picks = rec.most_likely([over_1_5, h1_under, home_draw, home_win, cards], wide=True)
    assert picks == [over_1_5, home_draw, cards]
    home_nil = mk("home_goals", "under", 0.5, 0.60, 1.60)
    h1_home_win = mk("h1_moneyline", "home", None, 0.55, 1.70)
    assert rec.most_likely([home_nil, h1_home_win], wide=True) == [home_nil]  # the home side can't lead on 0
    assert rec.most_likely([home_draw, home_win]) == [home_draw, home_win]  # a read that is not wide: as today


def test_why_names_only_a_figure_that_fits_the_market():
    fixture = {"home_team": "Lyon", "away_team": "Lens"}
    say = lambda market: rec.why(mk(market, "over", 1.5, 0.6, 1.6), METRICS, fixture, corners=9.8)
    assert say("home_corners") == say("corners_spreads") == "Spix expects about 9.8 corners."
    assert say("home_cards") is None and say("cards") is None and say("cards_spreads") is None
    assert say("h1_goals") is None and say("h2_goals") is None  # no figure for one half
    assert say("home_goals") == say("moneyline")  # each team's goals, as for the result
    assert say("goals").startswith("Spix expects about")


def test_fairest_picks_three_families():
    rows = ROWS + pair(26, 1.5, 1.95, 1.95) + pair(16, 1.5, 1.98, 1.92) + pair(82, 1.5, 1.85, 1.95) + [
        row(b, 81, sel, -0.5, p) for b in "AB" for sel, p in (("Home", 1.90), ("Away", 1.90))]
    results = with_switches(all_markets_results() + [priced(rows)], SPIX_NEW_MARKETS="on", SPIX_BEST_BETS="fairest")
    picks = plain(block(results)["most_likely"])
    families = [nm.FAMILY[p["market"]] for p in picks]
    assert len(picks) == 3 and len(set(families)) == 3
    assert families.count("corners") <= 1 and families.count("cards") <= 1


def scorelines():
    return itertools.product(range(rec.MAX_HALF_SCORE + 1), repeat=4)


def together(picks):
    goal_side = [p for p in picks if nm.FAMILY[p["market"]] not in ("corners", "cards")]
    return any(all(rec.wins_halves(p, *s) for p in goal_side) for s in scorelines())


def test_picks_win_together_across_halves():
    h1_home_win = mk("h1_moneyline", "home", None, 0.52, 1.90)
    home_nil = mk("home_goals", "under", 0.5, 0.55, 1.80)
    h1_under_1_5 = mk("h1_goals", "under", 1.5, 0.70, 1.40)
    corners = mk("home_corners", "over", 4.5, 0.52, 1.88)
    picks = rec.best_bets([h1_under_1_5, home_nil, h1_home_win, corners], wide=True)
    assert together(picks) and len(picks) == 3
    assert not ({id(home_nil), id(h1_home_win)} <= {id(p) for p in picks})
    assert not rec.can_win_together(home_nil, h1_home_win, halves=True)  # the home side can't lead the half on 0
    assert rec.can_win_together(h1_home_win, h1_under_1_5, halves=True)


def test_double_chance_and_win_not_paired():
    home_draw = mk("double_chance", "home_draw", None, 0.75, 1.33)
    home_win = mk("moneyline", "home", None, 0.55, 1.80)
    away_win = mk("moneyline", "away", None, 0.52, 1.90)
    assert rec.can_win_together(home_draw, home_win) and not rec.same_bet(home_draw, home_win)
    assert not rec.can_win_together(home_draw, away_win)
    assert rec.can_win_together(home_draw, home_win, halves=True)
    assert not rec.can_win_together(home_draw, away_win, halves=True)
    assert rec.most_likely([home_draw, home_win]) == [home_draw, home_win]
    assert rec.most_likely([home_draw, away_win]) == [home_draw]


def test_first_half_over_half_and_whole_match_under_half_never_paired():
    h1_over = mk("h1_goals", "over", 0.5, 0.72, 1.36)
    nil_nil = mk("goals", "under", 0.5, 0.08, 9.0)
    assert not rec.can_win_together(h1_over, nil_nil, halves=True)
    assert rec.wins_halves(h1_over, 1, 0, 0, 0) and not rec.wins_halves(nil_nil, 1, 0, 0, 0)
    assert rec.wins_halves(nil_nil, 0, 0, 0, 0) and not rec.wins_halves(h1_over, 0, 0, 0, 0)


@pytest.mark.parametrize("option, score, expected", [
    (mk("h2_moneyline", "away", None), (2, 0, 0, 1), True),  # the second half alone
    (mk("h2_goals", "over", 1.5), (2, 0, 1, 0), False),  # the first half's goals don't count
    (mk("home_goals", "under", 1.5), (1, 0, 1, 0), False),
    (mk("double_chance", "draw_away", None), (1, 0, 0, 1), True),
    (mk("spreads", "home", -1.5), (1, 0, 1, 0), True),
])
def test_wins_halves_settles_each_market(option, score, expected):
    assert rec.wins_halves(option, *score) is expected


# The owner's list of 21 Dec (D158): the cards family is total, handicap, home and away; 8 markets left the list.
CARDS = (pair(82, 1.5, 1.85, 1.95) + pair(83, 1.5, 2.05, 1.75)
         + [row(b, 81, sel, -0.5, p) for b, (h, a) in {"A": (2.08, 1.72), "B": (2.07, 1.70)}.items()
            for sel, p in (("Home", h), ("Away", a))])
GONE = [row(b, bet, sel, line, 1.90) for b in "AB" for bet, sel, line in
        ((34, "Yes", None), (34, "No", None), (11, "1st Half", None), (11, "2nd Half", None), (11, "Draw", None),
         (19, "Home", -0.5), (19, "Away", -0.5), (105, "Over", 0.5), (105, "Under", 0.5))]


def test_wide_list_carries_the_cards_family_in_order():
    results = with_switches(all_markets_results() + [priced(ROWS + CARDS + GONE)], SPIX_NEW_MARKETS="on")
    names = [m["market"] for m in block(results)["markets"]]
    assert [n for n in names if nm.FAMILY[n] == "cards"] == ["cards", "cards_spreads", "home_cards", "away_cards"]
    assert not {"h1_btts", "highest_half", "h1_spreads", "h1_home_goals"} & set(names)
    found = rec.options(results)
    assert [(o["side"], o["line"]) for o in found["cards_spreads"]] == [("home", -0.5), ("away", 0.5)]
    assert found["away_cards"][0]["label"] == "Lens over 1.5 cards"


def test_home_cards_without_away_cards_shows_what_it_has():
    results = with_switches(all_markets_results() + [priced(ROWS + pair(82, 1.5, 1.85, 1.95))],
                            SPIX_NEW_MARKETS="on")
    names = [m["market"] for m in block(results)["markets"]]
    assert "home_cards" in names and "away_cards" not in names and "cards_spreads" not in names


def test_card_markets_never_clash_with_goals():
    """Cards are not decided by the scoreline: any cards pick can sit beside any goal pick."""
    nil_nil = mk("goals", "under", 0.5, 0.08, 9.0)
    for option in (mk("cards_spreads", "home", -0.5), mk("home_cards", "over", 1.5), mk("away_cards", "under", 2.5)):
        assert rec.can_win_together(option, nil_nil, halves=True)


def test_retired_markets_are_not_goal_markets_any_more():
    for option in (mk("highest_half", "first", None), mk("h1_btts", "yes", None), mk("h1_spreads", "home", -0.5)):
        with pytest.raises(ValueError):
            rec.wins_halves(option, 1, 0, 0, 0)
