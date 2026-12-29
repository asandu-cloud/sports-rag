"""The mixed parlays' rules (D171): strict referees, scoring runs, one card bet in every parlay."""
from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest

from data_platform.services import mixed_parlays as rules
from data_platform.services.mixed_parlays import Bet, Fixture, Past, Quote

KICKOFF = datetime(2026, 12, 26, 15, tzinfo=timezone.utc)
FX = Fixture(1, KICKOFF, 39, 1, 2, "ref")
CALM = {"strictness": None, "run": (0.0, 0.0, 0.0, 0.0)}


def past(number, day, *, referee="other", cards=(2, 2), goals=(1, 1), on_target=(4, 4), home=None, away=None, league=39):
    return Past(number, day, league, home or 100 + number, away or 300 + number, referee, goals, on_target, cards)


def quote(book, bet_id, selection, line, price):
    return Quote(1, book, bet_id, selection, line, price)


def cards(over, under=None, line=3.5, books=("Bet365", "1xBet")):
    return [quote(b, 80, s, line, p) for b in books for s, p in (("Over", over), ("Under", under or over))]


def market(bet_id, prices, line=None, pinnacle=None):
    """Four bookmakers at ``prices`` and Pinnacle at its own."""
    books = [("Bet365", prices), ("1xBet", prices), ("Betano", prices), ("Betfair", prices),
             ("Pinnacle", pinnacle or prices)]
    return [quote(book, bet_id, selection, line, price) for book, offer in books for selection, price in offer.items()]


# A result and over 2.5 every match has, so the expected goals can be read.
BASE = market(1, {"Home": 2.2, "Draw": 3.4, "Away": 3.4}) + market(5, {"Over": 1.95, "Under": 1.85}, 2.5)


def test_strictness_shrinks_and_needs_ten_matches():
    league = [past(n, f"2026-08-{n % 28 + 1:02d}", cards=(2, 2)) for n in range(60)]
    ours = [past(100 + n, f"2026-10-{n + 1:02d}", referee="ref", cards=(4, 3)) for n in range(10)]
    # the league's average before each of the ten: 60 matches at 4, then the referee's own 7s join it one by one
    away_from = [7 - (240 + 7 * n) / (60 + n) for n in range(10)]
    found = rules.form(league + ours, [FX])[1]
    assert found["strictness"] == pytest.approx(sum(away_from) / 35, abs=1e-9)
    assert found["referee_matches"] == 10 and found["league_cards"] == pytest.approx(310 / 70)
    assert found["referee_average"] == pytest.approx(310 / 70 + sum(away_from) / 10)
    assert rules.form(league + ours[:-1], [FX])[1]["strictness"] is None


def test_same_day_matches_do_not_see_each_other():
    league = [past(n, f"2026-08-{n % 28 + 1:02d}") for n in range(60)]
    together = [past(200 + n, "2026-10-01", referee="ref", cards=(5, 5)) for n in range(10)]
    assert rules.form(league + together, [FX])[1]["strictness"] == pytest.approx(10 * 6 / 35)


def test_a_match_on_the_fixtures_own_day_is_not_used():
    league = [past(n, f"2026-08-{n % 28 + 1:02d}") for n in range(60)]
    today = [past(200 + n, "2026-12-26", referee="ref", cards=(5, 5)) for n in range(10)]
    assert rules.form(league + today, [FX])[1]["strictness"] is None


def test_days_are_romanian():
    """A kickoff at 22:30 UTC is the next day in Bucharest, so a match on the UTC day before it is an earlier day."""
    assert rules.local_day(datetime(2026, 12, 26, 22, 30, tzinfo=timezone.utc)) == "2026-12-27"
    league = [past(n, f"2026-08-{n % 28 + 1:02d}") for n in range(60)]
    today = [past(200 + n, "2026-12-26", referee="ref", cards=(5, 5)) for n in range(10)]
    late = Fixture(1, datetime(2026, 12, 26, 22, 30, tzinfo=timezone.utc), 39, 1, 2, "ref")
    assert rules.form(league + today, [late])[1]["strictness"] == pytest.approx(10 * 6 / 35)


def test_runs_add_the_attack_and_the_other_sides_defence():
    league = [past(n, f"2026-08-{n % 28 + 1:02d}") for n in range(60)]
    team_one = [past(200 + n, f"2026-10-{n + 1:02d}", home=1, goals=(3, 1), on_target=(4, 4)) for n in range(4)]
    found = rules.form(league + team_one, [FX])[1]
    above = [3 - (60 + 3 * n) / (60 + n) for n in range(4)]
    assert found["run"] == pytest.approx((sum(above) / 10, 0, 0, 0), abs=1e-9)
    assert found["teams"]["home"] == {"scored": 3.0, "conceded": 1.0, "matches": 4,
                                      "scored_run": pytest.approx(sum(above) / 10), "conceded_run": pytest.approx(0)}


def test_a_new_competition_has_no_run():
    assert rules.form([past(n, "2026-08-01") for n in range(29)], [FX])[1]["run"] is None


def test_card_chance_moves_by_the_weights():
    bet = rules.card_bet(FX, cards(1.80), {**CALM, "strictness": 0.40})
    assert bet.chance == pytest.approx(1 / (1 + math.exp(-(0.1321 + 0.5345 * 0.40))), abs=1e-9)
    assert (bet.pool, bet.bet_id, bet.selection, bet.line) == ("card", 80, "Over", 3.5)
    assert bet.market_chance == pytest.approx(0.5) and bet.typical == 1.80 and bet.bookmakers == 2


def test_card_bet_leaves_pinnacle_out_of_the_odds_and_the_chance():
    form = {**CALM, "strictness": 0.40}
    assert rules.card_bet(FX, cards(1.80) + cards(1.30, 3.4, books=("Pinnacle",)), form) \
        == rules.card_bet(FX, cards(1.80), form)
    assert rules.card_bet(FX, cards(1.80, books=("Pinnacle",)), form) is None


def test_no_card_bet_without_a_referee_or_below_break_even():
    assert rules.card_bet(FX, cards(1.80), CALM) is None
    assert rules.card_bet(FX, cards(1.80), {**CALM, "strictness": -0.60}) is None
    assert rules.card_bet(FX, [], {**CALM, "strictness": 0.40}) is None


def test_typical_odds_outside_125_to_190_never_qualify():
    form = {**CALM, "strictness": 3.0}
    assert rules.card_bet(FX, cards(1.24, 3.6), form) is None and rules.card_bet(FX, cards(1.91), form) is None
    assert rules.card_bet(FX, cards(1.25, 3.6), form).typical == 1.25
    assert rules.card_bet(FX, cards(1.90), form).typical == 1.90


def test_only_half_lines_and_both_sides():
    form = {**CALM, "strictness": 1.0}
    assert rules.card_bet(FX, cards(1.80, line=3.0) + cards(1.80, line=3.25), form) is None
    assert rules.card_bet(FX, [quote("Bet365", 80, "Over", 3.5, 1.80)], form) is None


def test_expected_goals_finds_the_market():
    for pair in ((1.60, 1.10), (0.55, 2.80)):
        q = rules.grid(*pair)
        found = rules.expected_goals(rules.chance_in(q, 1, "Home", None), rules.chance_in(q, 1, "Away", None),
                                     rules.chance_in(q, 5, "Over", 2.5))
        assert found == pytest.approx(pair, abs=1e-9)


def bet_of(quotes, run, selection=None):
    return rules.other_bet(FX, BASE + quotes, {**CALM, "run": run})


def test_no_run_leaves_the_market_chance():
    bet = bet_of(market(16, {"Over": 1.90, "Under": 1.90}, 1.5, {"Over": 1.98, "Under": 1.98}), (0, 0, 0, 0))
    assert bet is None  # 50% at 1.90 is 5% below break-even
    bet = bet_of(market(16, {"Over": 2.4, "Under": 1.70}, 1.5, {"Over": 2.9, "Under": 1.50}), (0, 0, 0, 0))
    assert bet.selection == "Under" and bet.chance == pytest.approx(bet.market_chance)


def test_a_scoring_run_raises_under_and_lowers_over():
    team_goals = market(16, {"Over": 1.90, "Under": 1.88}, 1.5, {"Over": 1.98, "Under": 1.96})
    hot, cold = bet_of(team_goals, (2.5, 0, 0, 0)), bet_of(team_goals, (-2.5, 0, 0, 0))
    assert hot.selection == "Under" and hot.chance > hot.market_chance
    assert cold.selection == "Over" and cold.chance > cold.market_chance
    # by hand: about 1.40 expected goals become 1.40 x exp(-0.0575 x 2.5) = 1.21, and two or more goals go from 41% to 34%
    assert hot.chance - hot.market_chance == pytest.approx(0.07, abs=0.01)


def test_away_handicap_line_is_flipped():
    """API-Football's "Away -1.5" is the away side with +1.5: it gains when the home side cools."""
    bet = bet_of(market(4, {"Home": 2.6, "Away": 1.50}, -1.5, {"Home": 2.75, "Away": 1.50}), (2.5, 0, 0, 0))
    assert (bet.bet_id, bet.selection, bet.line) == (4, "Away", -1.5) and bet.chance > bet.market_chance


def test_other_bet_needs_pinnacle_and_four_others():
    quotes = market(16, {"Over": 2.4, "Under": 1.70}, 1.5, {"Over": 2.9, "Under": 1.50})
    calm = (0, 0, 0, 0)
    assert bet_of(quotes, calm) is not None
    assert bet_of([q for q in quotes if q.bookmaker != "Pinnacle"], calm) is None
    assert bet_of([q for q in quotes if q.bookmaker != "Betfair"], calm) is None
    assert rules.other_bet(FX, BASE + quotes, CALM | {"run": None}) is None


def test_odds_15_percent_above_pinnacle_are_dropped():
    assert bet_of(market(16, {"Over": 2.2, "Under": 1.85}, 1.5, {"Over": 3.4, "Under": 1.38}), (0, 0, 0, 0)) is None


def test_double_chance_takes_pinnacles_chance_from_the_result():
    others = market(12, {"Home/Draw": 1.45, "Home/Away": 1.33, "Draw/Away": 1.80})
    quotes = [q for q in others if q.bookmaker != "Pinnacle"]  # Pinnacle has no double chance
    bet = bet_of(quotes, (4.0, 0, 0, 0))
    assert bet.bet_id == 12 and bet.selection == "Draw/Away"


def bet(number, pool, chance, typical):
    return Bet(number, pool, 80 if pool == "card" else 5, "Over", 2.5, chance, chance, typical, 4, {})


def test_parlays_one_card_different_matches_and_minimums():
    card = [bet(n, "card", 0.62 + n / 1000, 1.72) for n in range(1, 7)]
    other = [bet(n, "other", 0.70 + n / 1000, 1.45) for n in (1, 2, 11, 12, 13, 14, 15, 16)]
    found = rules.parlays(card, other)
    assert [p.kind for p in found] == ["mixed_double"] * 3 + ["mixed_treble"] * 2
    for parlay in found:
        assert [b.pool for b in parlay.bets].count("card") == 1
        assert len({b.fixture_id for b in parlay.bets}) == len(parlay.bets) == (2 if parlay.kind == "mixed_double" else 3)
        assert parlay.chance * parlay.typical >= (1.02 if parlay.kind == "mixed_double" else 1.03)
        assert parlay.typical == pytest.approx(math.prod(b.typical for b in parlay.bets))
    for kind in ("mixed_double", "mixed_treble"):
        same = [p for p in found if p.kind == kind]
        used = [b.fixture_id for p in same for b in p.bets]
        assert len(used) == len(set(used)) and [p.chance for p in same] == sorted((p.chance for p in same), reverse=True)


def test_a_parlay_under_its_minimum_is_not_made():
    assert rules.parlays([bet(1, "card", 0.60, 1.67)], [bet(2, "other", 0.70, 1.43)]) == []  # 1.002 x 1.001


def test_only_the_ten_likeliest_other_bets_are_used():
    other = [bet(n, "other", 0.80 - n / 1000, 1.24) for n in range(11, 21)] + [bet(21, "other", 0.60, 1.90)]
    assert all(b.fixture_id != 21 for p in rules.parlays([bet(1, "card", 0.62, 1.66)], other) for b in p.bets)


def test_good_at_is_rounded_up():
    assert rules.good_at(0.5100, 1.02) == 2.00 and rules.good_at(0.4666, 1.02) == 2.19


def test_no_bets_gives_no_parlays():
    assert rules.parlays([], []) == [] and rules.parlays([bet(1, "card", 0.7, 1.8)], []) == []


def test_reasons_carry_the_numbers_behind_them():
    form = {**CALM, "strictness": 0.40, "referee_average": 5.3, "referee_matches": 31, "league_cards": 4.1}
    named = Fixture(1, KICKOFF, 39, 1, 2, "m-oliver-1a2b", "Michael Oliver")
    assert rules.card_bet(named, cards(1.80), form).reason == {
        "kind": "strict_referee", "referee": "Michael Oliver", "referee_key": "m-oliver-1a2b", "average": 5.3, "league_average": 4.1, "matches": 31}
    teams = {"home": {"scored": 2.5, "conceded": 1.0, "matches": 15, "scored_run": 2.0, "conceded_run": 0.1},
             "away": {"scored": 1.0, "conceded": 1.8, "matches": 14, "scored_run": 0.0, "conceded_run": 0.5}}
    team_goals = market(16, {"Over": 1.90, "Under": 1.88}, 1.5, {"Over": 1.98, "Under": 1.96})
    found = rules.other_bet(FX, BASE + team_goals, {**CALM, "run": (2.5, 0.1, 0, 0), "teams": teams, "league_goals": 1.4})
    assert found.reason == {"kind": "scoring_run", "team": "home", "about": "scored", "scored": 2.5, "conceded": 1.0,
                            "league_average": 1.4, "matches": 15}


def test_typical_odds_are_the_other_bookmakers_median():
    quotes = cards(1.50) + cards(1.60, books=("Betano",)) + cards(9.0, books=("Pinnacle",))
    assert rules.typical_odds(quotes, 80, "Over", 3.5) == 1.50
    assert rules.typical_odds(quotes, 80, "Over", 4.5) is None


def test_a_price_without_its_line_is_ignored():
    calm = (0, 0, 0, 0)
    good = market(16, {"Over": 2.4, "Under": 1.70}, 1.5, {"Over": 2.9, "Under": 1.50})
    assert bet_of(good + market(5, {"Over": 1.80, "Under": 1.80}), calm) == bet_of(good, calm)
