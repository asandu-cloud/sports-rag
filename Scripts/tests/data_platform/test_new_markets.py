"""New markets (D158, plan 2026-12-17-new-markets task 1): the catalogue, the switch, raw selections, and the way
back from an option to the bet the price table stores."""
from __future__ import annotations

import pytest

from data_platform import new_markets as nm
from data_platform.services import price_table


def test_switch_defaults_off(monkeypatch):
    from rag_ingest.core import engine_switches

    monkeypatch.delenv("SPIX_NEW_MARKETS", raising=False)
    assert engine_switches.snapshot()["SPIX_NEW_MARKETS"] == "off"
    assert not nm.enabled()
    monkeypatch.setenv("SPIX_NEW_MARKETS", "on")
    assert nm.enabled()
    monkeypatch.setenv("SPIX_NEW_MARKETS", "yes")
    assert not nm.enabled()


def test_every_bet_id_has_one_market():
    """The owner's list of 21 Dec: 14 new markets beside today's five, 19 in all."""
    assert len(nm.MARKETS) == 14
    ids = [spec["bet_id"] for spec in nm.MARKETS.values()]
    assert len(set(ids)) == 14 and nm.BET_IDS == frozenset(ids)
    assert nm.BET_IDS == {80, 81, 82, 83, 16, 17, 6, 26, 57, 58, 56, 13, 3, 12}
    assert not {2, 4, 109, 79, 105, 106, 107, 108, 11, 19, 34, 35} & nm.BET_IDS
    for name in ("moneyline", "goals", "btts", "spreads", "corners", *nm.MARKETS):
        assert nm.FAMILY[name] in {"goals", "corners", "result", "handicap", "btts", "cards"}
    assert [m for m in nm.MARKETS if nm.MARKETS[m]["family"] == "cards"] == \
        ["cards", "cards_spreads", "home_cards", "away_cards"]
    assert nm.WIDE_ORDER[:6] == ("moneyline", "double_chance", "goals", "btts", "spreads", "corners")
    assert len(nm.WIDE_ORDER) == 19 and set(nm.WIDE_ORDER) == {"moneyline", "goals", "btts", "spreads", "corners", *nm.MARKETS}


def test_side_of_reads_raw_selections():
    assert nm.side_of(12, "Home/Draw") == "home_draw"
    assert nm.side_of(12, "Home/Away") == "home_away"
    assert nm.side_of(12, "Draw/Away") == "draw_away"
    assert nm.side_of(6, "Over") == "over" and nm.side_of(80, "Under") == "under"
    assert nm.side_of(13, "Draw") == "draw" and nm.side_of(3, "Away") == "away"
    assert nm.side_of(56, "Home") == "home" and nm.side_of(81, "Away") == "away"
    assert nm.side_of(82, "Over") == "over" and nm.side_of(83, "Under") == "under"
    assert nm.side_of(12, "1X") is None and nm.side_of(4, "Home") is None
    assert nm.side_of(11, "1st Half") is None and nm.side_of(34, "Yes") is None  # out since 21 Dec


# One stored row of each bet id, as the price table keeps it (bet name, raw value as API-Football sends it).
STORED = [(80, "Cards Over/Under", "Over 4.5"), (16, "Total - Home", "Under 1.5"), (17, "Total - Away", "Over 0.5"),
          (6, "Goals Over/Under First Half", "Over 1.5"), (26, "Goals Over/Under - Second Half", "Under 2.5"),
          (57, "Home Corners Over/Under", "Over 4.5"),
          (58, "Away Corners Over/Under", "Under 3.5"), (56, "Corners Asian Handicap", "Away -1.5"),
          (56, "Corners Asian Handicap", "Home -1.5"), (13, "First Half Winner", "Home"),
          (3, "Second Half Winner", "Draw"), (12, "Double Chance", "Home/Draw"),
          (81, "Cards Asian Handicap", "Home -0.5"), (81, "Cards Asian Handicap", "Away -0.5"),
          (82, "Home Team Total Cards", "Over 1.5"), (83, "Away Team Total Cards", "Under 2.5")]


@pytest.mark.parametrize("bet_id, bet_name, raw", STORED)
def test_bet_of_round_trips_price_table_rows(bet_id, bet_name, raw):
    selection, line, _ = price_table.parse(bet_name, raw)
    option = nm.option_of(bet_id, selection, line)
    assert option["market"] in nm.MARKETS and nm.MARKETS[option["market"]]["bet_id"] == bet_id
    assert nm.bet_of(option) == (bet_id, selection, line)


def test_handicap_away_line_is_flipped():
    assert nm.option_of(56, "Away", -1.5) == {"market": "corners_spreads", "side": "away", "line": 1.5}
    assert nm.option_of(56, "Home", -1.5) == {"market": "corners_spreads", "side": "home", "line": -1.5}
    # the card handicap stores the home side's line too: "Away -0.5" means the away side gets +0.5
    assert nm.option_of(81, "Away", -0.5) == {"market": "cards_spreads", "side": "away", "line": 0.5}
    assert nm.option_of(81, "Home", -0.5) == {"market": "cards_spreads", "side": "home", "line": -0.5}


def test_retired_markets_still_map_back_to_their_bet():
    """A read or tracked leg from before 21 Dec keeps grading by its bet id; the market is only no longer offered."""
    assert nm.bet_of({"market": "highest_half", "side": "second", "line": None}) == (11, "2nd Half", None)
    assert nm.bet_of({"market": "h1_spreads", "side": "away", "line": -0.5}) == (19, "Away", 0.5)
    assert nm.bet_of({"market": "h2_home_goals", "side": "over", "line": 0.5}) == (107, "Over", 0.5)
    assert nm.label("h1_btts", "yes", None, "Arsenal", "Chelsea") == "Both teams to score in the first half"
    assert nm.option_of(11, "Draw", None) is None and "highest_half" not in nm.WIDE_ORDER


def test_labels_are_plain_words():
    home, away = "Arsenal", "Chelsea"
    assert nm.label("h1_goals", "over", 1.5, home, away) == "Over 1.5 goals in the first half"
    assert nm.label("h2_goals", "under", 2.5, home, away) == "Under 2.5 goals in the second half"
    assert nm.label("home_corners", "over", 4.5, home, away) == "Arsenal over 4.5 corners"
    assert nm.label("away_goals", "under", 1.5, home, away) == "Chelsea under 1.5 goals"
    assert nm.label("double_chance", "home_draw", None, home, away) == "Arsenal or draw"
    assert nm.label("double_chance", "home_away", None, home, away) == "Arsenal or Chelsea"
    assert nm.label("double_chance", "draw_away", None, home, away) == "Chelsea or draw"
    assert nm.label("corners_spreads", "home", -1.5, home, away) == "Arsenal −1.5 corners"
    assert nm.label("corners_spreads", "away", 1.5, home, away) == "Chelsea +1.5 corners"
    assert nm.label("h1_moneyline", "home", None, home, away) == "Arsenal to win the first half"
    assert nm.label("h2_moneyline", "draw", None, home, away) == "Second half drawn"
    assert nm.label("cards", "over", 4.5, home, away) == "Over 4.5 cards"
    assert nm.label("cards_spreads", "home", -0.5, home, away) == "Arsenal −0.5 cards"
    assert nm.label("cards_spreads", "away", 0.5, home, away) == "Chelsea +0.5 cards"
    assert nm.label("home_cards", "over", 1.5, home, away) == "Arsenal over 1.5 cards"
    assert nm.label("away_cards", "under", 2.5, home, away) == "Chelsea under 2.5 cards"


def test_recorded_reads_the_switch_the_read_kept():
    def result(value):
        switches = {"version": 1, "SPIX_BEST_BETS": "likeliest"}
        if value is not None:
            switches["SPIX_NEW_MARKETS"] = value
        return {"market": {"key": "totals"}, "context": {"engine_switches": switches}}

    assert nm.recorded([result("on")])
    assert not nm.recorded([result("off")])
    assert not nm.recorded([result(None)])
    assert not nm.recorded([{"market": {"key": "totals"}}])
    assert not nm.recorded([])
    assert nm.recorded([{"market": {}}, result("on")])
