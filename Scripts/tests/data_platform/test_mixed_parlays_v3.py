"""The parlays' third rules (tracker D182): version 2 with a lowest strictness for the referee behind a card bet."""
import pytest

from data_platform.services import mixed_parlays_store as store
from data_platform.services import mixed_parlays_v2 as second
from data_platform.services import mixed_parlays_v3 as rules
from data_platform.services import mixed_parlays_view as view
from Scripts.tests.data_platform.test_mixed_parlays import cards
from Scripts.tests.data_platform.test_mixed_parlays_v2 import FX, told, usual


def strict(value):
    return {**told(usual(), strictness=value), "referee_average": 5.3, "referee_matches": 31, "league_cards": 4.1}


@pytest.mark.parametrize("value", [-0.3, 0.139, 0.175, 0.25])
def test_a_referee_close_to_the_league_gives_no_card_bet(value):
    """0.139 and 0.175 are 30 December's: 4.87 and 4.92 cards against 4.67."""
    assert second.card_bet(FX, cards(1.88), strict(value)) is not None or value < 0
    assert rules.card_bet(FX, cards(1.88), strict(value)) is None


def test_a_strict_referees_card_bet_is_version_twos():
    ours = rules.card_bet(FX, cards(1.80), strict(0.26))
    assert ours is not None and ours == second.card_bet(FX, cards(1.80), strict(0.26))


def test_an_unknown_referee_gives_none():
    assert rules.card_bet(FX, cards(1.80), told(usual())) is None


def test_everything_else_is_version_twos():
    assert (rules.form, rules.other_bet, rules.parlays, rules.KINDS) == (second.form, second.other_bet, second.parlays, second.KINDS)


def test_the_site_shows_version_three_and_the_others_run_beside():
    assert [each.VERSION for each in store.RULES] == ["parlays.v3", "parlays.v2", "parlays.v1"]
    assert view.MINIMUM["parlays.v3", "mixed_double"] == 1.02 and view.MINIMUM["parlays.v3", "mixed_treble"] == 1.03
