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
    assert len(nm.MARKETS) == 19
    ids = [spec["bet_id"] for spec in nm.MARKETS.values()]
    assert len(set(ids)) == 19 and nm.BET_IDS == frozenset(ids)
    assert nm.BET_IDS == {80, 16, 17, 6, 26, 105, 106, 107, 108, 11, 57, 58, 56, 13, 3, 12, 19, 34, 35}
    assert not {2, 4, 109} & nm.BET_IDS
    for name in ("moneyline", "goals", "btts", "spreads", "corners", *nm.MARKETS):
        assert nm.FAMILY[name] in {"goals", "corners", "result", "handicap", "btts", "cards"}
    assert nm.WIDE_ORDER[:6] == ("moneyline", "double_chance", "goals", "btts", "spreads", "corners")
    assert len(nm.WIDE_ORDER) == 24 and set(nm.WIDE_ORDER) == {"moneyline", "goals", "btts", "spreads", "corners", *nm.MARKETS}


def test_side_of_reads_raw_selections():
    assert nm.side_of(12, "Home/Draw") == "home_draw"
    assert nm.side_of(12, "Home/Away") == "home_away"
    assert nm.side_of(12, "Draw/Away") == "draw_away"
    assert nm.side_of(11, "1st Half") == "first"
    assert nm.side_of(11, "2nd Half") == "second"
    assert nm.side_of(11, "Draw") == "equal"
    assert nm.side_of(6, "Over") == "over" and nm.side_of(80, "Under") == "under"
    assert nm.side_of(13, "Draw") == "draw" and nm.side_of(3, "Away") == "away"
    assert nm.side_of(56, "Home") == "home" and nm.side_of(19, "Away") == "away"
    assert nm.side_of(34, "Yes") == "yes" and nm.side_of(35, "No") == "no"
    assert nm.side_of(12, "1X") is None and nm.side_of(4, "Home") is None


# One stored row of each bet id, as the price table keeps it (bet name, raw value as API-Football sends it).
STORED = [(80, "Cards Over/Under", "Over 4.5"), (16, "Total - Home", "Under 1.5"), (17, "Total - Away", "Over 0.5"),
          (6, "Goals Over/Under First Half", "Over 1.5"), (26, "Goals Over/Under - Second Half", "Under 2.5"),
          (105, "Home Team Total Goals(1st Half)", "Over 0.5"), (106, "Away Team Total Goals(1st Half)", "Under 0.5"),
          (107, "Home Team Total Goals(2nd Half)", "Over 1.5"), (108, "Away Team Total Goals(2nd Half)", "Under 1.5"),
          (11, "Highest Scoring Half", "Draw"), (57, "Home Corners Over/Under", "Over 4.5"),
          (58, "Away Corners Over/Under", "Under 3.5"), (56, "Corners Asian Handicap", "Away -1.5"),
          (56, "Corners Asian Handicap", "Home -1.5"), (13, "First Half Winner", "Home"),
          (3, "Second Half Winner", "Draw"), (12, "Double Chance", "Home/Draw"),
          (19, "Asian Handicap First Half", "Away 0.5"), (34, "Both Teams Score - First Half", "Yes"),
          (35, "Both Teams To Score - Second Half", "No")]


@pytest.mark.parametrize("bet_id, bet_name, raw", STORED)
def test_bet_of_round_trips_price_table_rows(bet_id, bet_name, raw):
    selection, line, _ = price_table.parse(bet_name, raw)
    option = nm.option_of(bet_id, selection, line)
    assert option["market"] in nm.MARKETS and nm.MARKETS[option["market"]]["bet_id"] == bet_id
    assert nm.bet_of(option) == (bet_id, selection, line)


def test_handicap_away_line_is_flipped():
    assert nm.option_of(56, "Away", -1.5) == {"market": "corners_spreads", "side": "away", "line": 1.5}
    assert nm.option_of(56, "Home", -1.5) == {"market": "corners_spreads", "side": "home", "line": -1.5}
    assert nm.option_of(19, "Away", 0.5) == {"market": "h1_spreads", "side": "away", "line": -0.5}


def test_labels_are_plain_words():
    home, away = "Arsenal", "Chelsea"
    assert nm.label("h1_goals", "over", 1.5, home, away) == "Over 1.5 goals in the first half"
    assert nm.label("h2_goals", "under", 2.5, home, away) == "Under 2.5 goals in the second half"
    assert nm.label("home_corners", "over", 4.5, home, away) == "Arsenal over 4.5 corners"
    assert nm.label("away_goals", "under", 1.5, home, away) == "Chelsea under 1.5 goals"
    assert nm.label("h1_home_goals", "over", 0.5, home, away) == "Arsenal over 0.5 goals in the first half"
    assert nm.label("h2_away_goals", "under", 0.5, home, away) == "Chelsea under 0.5 goals in the second half"
    assert nm.label("double_chance", "home_draw", None, home, away) == "Arsenal or draw"
    assert nm.label("double_chance", "home_away", None, home, away) == "Arsenal or Chelsea"
    assert nm.label("double_chance", "draw_away", None, home, away) == "Chelsea or draw"
    assert nm.label("highest_half", "second", None, home, away) == "More goals in the second half"
    assert nm.label("highest_half", "first", None, home, away) == "More goals in the first half"
    assert nm.label("highest_half", "equal", None, home, away) == "Same goals in each half"
    assert nm.label("corners_spreads", "home", -1.5, home, away) == "Arsenal −1.5 corners"
    assert nm.label("corners_spreads", "away", 1.5, home, away) == "Chelsea +1.5 corners"
    assert nm.label("h1_spreads", "away", 0.5, home, away) == "Chelsea +0.5 in the first half"
    assert nm.label("h1_btts", "yes", None, home, away) == "Both teams to score in the first half"
    assert nm.label("h2_btts", "no", None, home, away) == "Not both teams to score in the second half"
    assert nm.label("h1_moneyline", "home", None, home, away) == "Arsenal to win the first half"
    assert nm.label("h2_moneyline", "draw", None, home, away) == "Second half drawn"
    assert nm.label("cards", "over", 4.5, home, away) == "Over 4.5 cards"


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
