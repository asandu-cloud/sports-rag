"""The replay of Spix's picks chosen by price (D181): stored odds become a read the rule can pick from."""
import json

from Scripts.data_platform import recommendations
from Scripts.data_platform.services.mixed_parlays import Quote
from Scripts.ops import reasoned_picks_replay as again


def quotes():
    offers = {(1, None): {"Home": 1.80, "Draw": 3.60, "Away": 4.50}, (4, 1.5): {"Home": 1.40, "Away": 2.90},
              (12, None): {"Home/Draw": 1.22, "Home/Away": 1.30, "Draw/Away": 2.05}}
    return [Quote(1, book, bet, side, line, price) for book in ("Bet365", "Betano", "Pinnacle")
            for (bet, line), prices in offers.items() if not (bet == 12 and book == "Pinnacle") for side, price in prices.items()]


def test_stored_odds_become_a_read():
    found = recommendations.options(again.stored_read(quotes(), {"signals": None}))
    assert {(o["side"], o["line"]) for o in found["spreads"]} == {("home", 1.5), ("away", -1.5)}
    assert len(found["moneyline"]) == 3 and len(found["double_chance"]) == 3


def test_a_reason_against_its_bet_is_found():
    assert again.against({"side": "over"}, {"kind": "form", "raises": "fewer_goals"})
    assert not again.against({"side": "under"}, {"kind": "form", "raises": "fewer_goals"})
    assert not again.against({"side": "home"}, {"kind": "form", "raises": "goals"}) and not again.against({"side": "over"}, {"kind": "price"})


def test_the_replay_compares_and_counts(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    monkeypatch.setattr(again, "load", lambda folder: ([], [SimpleNamespace(fixture_id=1), SimpleNamespace(fixture_id=2)], {1: quotes(), 2: []}))
    monkeypatch.setattr(again.mixed_parlays_v2, "form", lambda past, fixtures: {1: {}, 2: {}})
    (tmp_path / "test.json").write_text(json.dumps({again.RULE: [[1, 4, "Home", 1.5, 0.68], [1, 5, "Over", 2.5, 0.5]]}))
    assert again.main(["--expected", str(tmp_path / "test.json")]) == 0
    assert "1 matches" in capsys.readouterr().out
