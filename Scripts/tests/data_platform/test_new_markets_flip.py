"""Priced like this for the new markets (D158, plan 2026-12-18-priced-like-this-new-markets task 1): a bet seen from
the other team's side, so a team group reads tonight's bet from the team's own side in each past match."""
import pytest

from data_platform import new_markets as nm


def bet(market, side, line=None):
    return {"market": market, "side": side, "line": line}


def test_team_bet_read_from_its_own_side():
    """Tonight "Arsenal over 1.5 goals" at home is home_goals; in Arsenal's away matches it is away_goals."""
    tonight = {**bet("home_goals", "over", 1.5), "label": "Arsenal over 1.5 goals", "chance": 0.6}
    assert nm.from_view(tonight, "home") == bet("home_goals", "over", 1.5)
    assert nm.from_view(tonight, "away") == bet("away_goals", "over", 1.5)
    assert nm.from_view(bet("h1_away_goals", "under", 0.5), "away") == bet("h1_home_goals", "under", 0.5)
    assert nm.from_view(bet("h2_home_goals", "over", 0.5), "away") == bet("h2_away_goals", "over", 0.5)
    assert nm.from_view(bet("home_corners", "over", 4.5), "away") == bet("away_corners", "over", 4.5)
    with pytest.raises(ValueError):
        nm.from_view(tonight, "neutral")


def test_flip_double_chance_and_handicap():
    assert nm.flip(bet("double_chance", "home_draw")) == bet("double_chance", "draw_away")
    assert nm.flip(bet("double_chance", "draw_away")) == bet("double_chance", "home_draw")
    assert nm.flip(bet("double_chance", "home_away")) == bet("double_chance", "home_away")
    # a handicap keeps the line its side gets: "Arsenal −1.5 corners" stays −1.5 for Arsenal, now the away side
    assert nm.flip(bet("corners_spreads", "home", -1.5)) == bet("corners_spreads", "away", -1.5)
    assert nm.flip(bet("h1_spreads", "away", 0.5)) == bet("h1_spreads", "home", 0.5)
    assert nm.flip(bet("h1_moneyline", "home")) == bet("h1_moneyline", "away")
    assert nm.flip(bet("h2_moneyline", "draw")) == bet("h2_moneyline", "draw")


@pytest.mark.parametrize("market", list(nm.MARKETS))
def test_flip_twice_is_the_same_bet(market):
    spec = nm.MARKETS[market]
    for side in spec["sides"]:
        option = bet(market, side, -1.5 if spec["kind"] == "handicap" else 2.5 if spec["has_line"] else None)
        assert nm.flip(nm.flip(option)) == option
        assert nm.flip(option)["side"] in nm.MARKETS[nm.flip(option)["market"]]["sides"]


def test_shared_markets_do_not_flip():
    for option in (bet("h1_goals", "over", 0.5), bet("h2_goals", "under", 1.5), bet("highest_half", "second"),
                   bet("h1_btts", "yes"), bet("h2_btts", "no"), bet("cards", "over", 4.5)):
        assert nm.flip(option) == option
