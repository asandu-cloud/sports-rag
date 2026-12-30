"""The parlays' second rules (D179): eleven form signals, one pool, the strongest signals decide."""
from __future__ import annotations

import math
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from data_platform.services import mixed_parlays as first
from data_platform.services import mixed_parlays_v2 as rules
from data_platform.services.mixed_parlays import Bet, Fixture, Past
from Scripts.tests.data_platform.test_mixed_parlays import BASE, KICKOFF, cards, market

FX = Fixture(1, KICKOFF, 39, 1, 2, "ref", season=2026)
HOME, AWAY = ("home", "away")


def played(number, day, goals, *, team=1, on_target=(4, 4), at_home=True, league=39, season=None):
    """One match of ``team``, its goals and shots on target first."""
    other = 1000 + number
    pair = (lambda values: values if at_home or values is None else values[::-1])
    return Past(number, day, league, team if at_home else other, other if at_home else team, None, pair(goals),
                pair(on_target), None, season)


def values(past, side=HOME, fixture=FX):
    return rules.form(past, [fixture])[fixture.fixture_id]["signals"][side]["values"]


def usual(**changes):
    """Both teams as usual, changed by ``home_`` and ``away_`` names."""
    found = {side: {"values": {name: None for *_, name, _, _ in rules.SIGNALS}, "facts": dict(FACTS)} for side in (HOME, AWAY)}
    for name, value in changes.items():
        side, name = name.split("_", 1)
        found[side]["values"][name] = value
    return found


FACTS = {"points": 1.0, "matches": 15, "win_streak": 0, "scoreless": 0, "days": 7, "place": None, "teams": None,
         "finishing": {15: {"goals": 20, "shots_on_target": 60, "matches": 15}, 5: {"goals": 5, "shots_on_target": 20, "matches": 5}},
         "keeping": {15: {"goals": 20, "shots_on_target": 60, "matches": 15}, 5: {"goals": 5, "shots_on_target": 20, "matches": 5}}}


def told(signals, strictness=None):
    return {"strictness": strictness, "signals": signals}


def test_points_and_streaks_come_from_the_last_matches_of_every_competition():
    past = [played(n, f"2026-10-{n + 1:02d}", (1, 1), league=39 + n % 2, at_home=n % 2 == 0) for n in range(12)]
    past += [played(20 + n, f"2026-11-{n + 1:02d}", (2, 0), at_home=n % 2 == 0) for n in range(4)]
    found = values(past)
    assert found["points"] == pytest.approx((11 * 1 + 4 * 3) / 15) and found["win_streak"] == 4 and found["scoreless"] == 0
    assert values(past[:9])["points"] is None and values(past[:10])["points"] == 1.0  # from ten matches
    dry = past + [played(30 + n, f"2026-12-{n + 1:02d}", (0, 0)) for n in range(3)]
    assert (values(dry)["win_streak"], values(dry)["scoreless"]) == (0, 3)


def test_finishing_and_keeping_are_goals_against_shots_on_target():
    past = [played(n, f"2026-11-{n + 1:02d}", (2, 1), on_target=(5, 3), at_home=n % 2 == 0) for n in range(6)]
    found = values(past)
    assert found["finishing_15"] == pytest.approx(6 * (2 - 0.31 * 5) / 19) and found["finishing_5"] == pytest.approx(5 * 0.45 / 9)
    assert found["keeping_15"] == pytest.approx(6 * (1 - 0.31 * 3) / 19) and found["keeping_5"] == pytest.approx(5 * 0.07 / 9)
    assert values(past[:3])["finishing_15"] is None
    facts = rules.form(past, [FX])[1]["signals"][HOME]["facts"]
    assert facts["finishing"][5] == {"goals": 10, "shots_on_target": 25, "matches": 5}
    assert facts["keeping"][15] == {"goals": 6, "shots_on_target": 18, "matches": 6}


def test_a_match_without_shot_counts_keeps_its_place_and_adds_nothing():
    past = [played(n, f"2026-11-{n + 1:02d}", (2, 1), on_target=None if n in (4, 5) else (5, 3)) for n in range(8)]
    assert values(past)["finishing_5"] is None  # three of the last five
    assert values(past)["finishing_15"] == pytest.approx(6 * 0.45 / 19)


def test_one_sides_missing_shots_do_not_cost_the_other_its_count():
    past = [played(n, f"2026-11-{n + 1:02d}", (2, 1), on_target=(5, None)) for n in range(4)]
    assert values(past)["finishing_5"] == pytest.approx(4 * 0.45 / 9) and values(past)["keeping_5"] is None
    assert first.form(past, [FX])[1] == first.form([replace(match, on_target=None) for match in past], [FX])[1]  # version 1 as before


def test_short_rest_counts_calendar_days():
    assert values([played(1, "2026-12-23", (1, 1))])["short_rest"] == 1 and values([played(1, "2026-12-22", (1, 1))])["short_rest"] == 0
    assert values([])["short_rest"] == 0 and values([])["win_streak"] == 0
    assert values([played(1, "2026-12-26", (3, 0))])["win_streak"] == 0  # the fixture's own day is not used


def season_of(rounds, *, league=39, season=2026, teams=10):
    """``rounds`` rounds of a ten-team league in which team n always beats the teams after it; 18 rounds are the whole."""
    found, number = [], 5000
    order = list(range(1, teams + 1))
    for turn in range(rounds):
        day = f"2026-{8 + turn // 28:02d}-{turn % 28 + 1:02d}"
        for one, two in zip(order[: teams // 2], reversed(order[teams // 2:])):
            home, away = (one, two) if turn % 2 else (two, one)
            found.append(Past(number, day, league, home, away, None, (1, 0) if home < away else (0, 1), None, None, season))
            number += 1
        order = [order[0], order[-1], *order[1:-1]]
    return found


def late(home, away, **changes):
    return Fixture(1, KICKOFF, changes.get("league", 39), home, away, None, season=changes.get("season", 2026))


def test_nothing_to_play_for_is_mid_table_late_in_the_league_season():
    past = season_of(16)  # 16 of 18: 89%
    assert values(past, HOME, late(5, 1))["nothing"] == 1 and values(past, AWAY, late(5, 1))["nothing"] == 0
    facts = rules.form(past, [late(5, 1)])[1]["signals"][HOME]["facts"]
    assert (facts["place"], facts["teams"]) == (5, 10)
    assert values(past, HOME, late(3, 1))["nothing"] == 0 and values(past, HOME, late(8, 1))["nothing"] == 0
    assert values(season_of(15), HOME, late(5, 1))["nothing"] == 0  # 83%


def test_cups_play_offs_and_other_seasons_have_no_table():
    past = season_of(16)
    assert values(past, HOME, late(5, 1, season=None))["nothing"] == 0
    assert values(past, HOME, late(5, 1, season=2025))["nothing"] == 0
    assert values(past, HOME, late(5, 1, league=2))["nothing"] == 0
    assert values(season_of(18), HOME, late(5, 1))["nothing"] == 0  # every round is played
    cup = [Past(9000 + n, f"2026-11-{n + 1:02d}", 39, 5, 1, None, (9, 0), None, None, None) for n in range(5)]
    assert rules.form(past + cup, [late(5, 1)])[1]["signals"][HOME]["facts"]["place"] == 5


def test_two_seasons_of_one_league_never_share_a_table():
    before = [replace(match, day=match.day.replace("2026", "2025"), season=2025, goals=match.goals[::-1]) for match in season_of(18)]
    facts = rules.form(before + season_of(16), [late(5, 1)])[1]["signals"]
    assert (facts[HOME]["facts"]["place"], facts[HOME]["values"]["nothing"], facts[AWAY]["facts"]["place"]) == (5, 1, 1)


def test_mid_table_ends_at_seventy_percent():
    past = season_of(20, teams=11 + 1)  # 20 of 22 rounds
    assert values(past, HOME, late(8, 1))["nothing"] == 1 and values(past, HOME, late(9, 1))["nothing"] == 0  # 67%, 75%


def test_the_numbers_are_the_designs():
    """The spec's table, frozen on the owner's approval: another number is another version."""
    assert {(whose, name): (usual, weight) for _, whose, name, usual, weight in rules.SIGNALS} == {
        ("own", "points"): (1.3838, -0.00645), ("other", "points"): (1.3838, 0.01606), ("own", "win_streak"): (0.7028, -0.00400),
        ("own", "scoreless"): (0.3850, 0.01327), ("own", "finishing_15"): (0.0097, -0.05353),
        ("own", "finishing_5"): (0.0082, 0.01680), ("other", "keeping_15"): (0.0059, 0.00248),
        ("other", "keeping_5"): (0.0069, -0.04545), ("own", "short_rest"): (0.1112, 0.02122),
        ("other", "short_rest"): (0.1112, -0.03942), ("own", "nothing"): (0.0485, 0.07079)}
    assert rules.KINDS == (("mixed_double", 2, 1.02, 3, "value"), ("mixed_treble", 3, 1.03, 2, "chance"))
    assert (rules.MOST_MOVED, rules.MAX_TYPICAL, rules.BETS_USED, rules.MID_TABLE, rules.SEASON_LATE) == (0.4, 2.60, 18, (0.35, 0.70), 0.85)


def test_every_signal_moves_the_goals_the_table_says():
    assert rules.moves(usual()) == (0, 0)
    assert rules.moves(usual(home_points=2.3838)) == (pytest.approx(-0.00645), pytest.approx(0.01606))
    assert rules.moves(usual(away_keeping_5=1.0069)) == (pytest.approx(-0.04545), 0)
    assert rules.moves(usual(home_nothing=1, away_short_rest=1)) == (
        pytest.approx(0.07079 * (1 - 0.0485) - 0.03942 * (1 - 0.1112)), pytest.approx(0.02122 * (1 - 0.1112)))
    assert rules.moves(usual(home_scoreless=99, away_scoreless=-99)) == (0.4, -0.4)
    both = usual(home_scoreless=3, away_scoreless=2)
    assert rules.moves(both, without=("scoreless", HOME)) == (0, rules.moves(both)[1])


# Away side cold and tired of scoring: home result, handicap and unders all have something to say.
WIDE = market(1, {"Home": 2.55, "Draw": 3.3, "Away": 2.75}, None, {"Home": 2.62, "Draw": 3.4, "Away": 2.85}) + BASE[15:]


def test_typical_odds_may_go_to_2_60():
    signals = usual(home_scoreless=8, away_finishing_15=2.0)
    bet = rules.other_bet(FX, WIDE, told(signals))
    assert (bet.bet_id, bet.selection, bet.typical) == (1, "Home", 2.55) and bet.chance > bet.market_chance
    dear = market(1, {"Home": 2.61, "Draw": 3.3, "Away": 2.72}, None, {"Home": 2.68, "Draw": 3.4, "Away": 2.8}) + BASE[15:]
    bet = rules.other_bet(FX, dear, told(signals))
    assert bet is None or bet.selection != "Home"


def test_a_team_without_history_is_priced_as_usual_and_gives_no_reason():
    for offer, fair, side in (({"Over": 2.4, "Under": 1.70}, {"Over": 2.9, "Under": 1.50}, "Under"),
                              ({"Over": 2.05, "Under": 1.72}, {"Over": 1.85, "Under": 2.1}, "Over")):
        quotes = BASE + market(16, offer, 1.5, fair)
        bet = rules.other_bet(FX, quotes, rules.form([], [FX])[1])
        assert (bet.bet_id, bet.selection) == (16, side) and bet.chance == pytest.approx(bet.market_chance, abs=0.01)
        assert bet.reason == {"kind": "price", "also": None}  # not "won their last 0"
        few = [played(n, f"2026-12-{n + 1:02d}", (1, 1), on_target=None) for n in range(4)]
        assert rules.other_bet(FX, quotes, rules.form(few, [FX])[1]).reason == {"kind": "price", "also": None}  # points from ten


# The same match with dear margins, so that only the home side's goals are worth a bet.
DEAR = market(1, {"Home": 1.95, "Draw": 3.0, "Away": 3.0}, None, {"Home": 2.2, "Draw": 3.4, "Away": 3.4}) \
    + market(5, {"Over": 1.75, "Under": 1.66}, 2.5, {"Over": 1.95, "Under": 1.85})


def reason_of(signals):
    offer = {"Over": 1.94, "Under": 1.92}
    bet = rules.other_bet(FX, DEAR + market(16, offer, 1.5, {side: price + 0.06 for side, price in offer.items()}), told(signals))
    return bet, bet.reason


def test_the_reason_is_the_signal_whose_removal_changes_the_chance_most():
    bet, reason = reason_of(usual(home_scoreless=6, away_keeping_5=-1.0))
    assert (bet.bet_id, bet.selection) == (16, "Over")
    assert reason["kind"] == "scoreless" and reason["team"] == HOME and reason["raises"] == "goals"
    assert reason["also"]["kind"] == "keeping" and reason["also"]["team"] == AWAY and "also" not in reason["also"]


def test_a_reason_never_pushes_against_the_bet():
    signals = usual(home_scoreless=8, home_finishing_15=0.8)  # finishing takes goals away, the bet is for more
    bet, reason = reason_of(signals)
    assert bet.selection == "Over" and reason["kind"] == "scoreless" and reason["also"] is None


def test_a_bet_on_one_sides_goals_is_told_by_that_sides_goals():
    """Poor form moves the home side's own goals up a little and the other side's down more: the match has fewer goals, the bet
    on the home side is for more."""
    signals = usual(home_points=0.0, home_scoreless=6)
    bet, reason = reason_of(signals)
    assert (bet.bet_id, bet.selection) == (16, "Over") and rules.moves(usual(home_points=0.0))[1] < 0
    assert reason["also"]["kind"] == "form" and reason["also"]["raises"] == "goals"


def test_what_is_not_there_is_never_a_reason():
    """No short rest, a goal last time and plenty to play for all move the goals a little; none is worth saying."""
    signals = usual(home_scoreless=0, home_nothing=0, away_short_rest=0, home_short_rest=0, away_scoreless=0)
    signals[HOME]["values"]["finishing_15"] = -2.0
    bet, reason = reason_of(signals)
    assert reason["kind"] == "finishing" and reason["also"] is None


def test_reasons_carry_the_numbers_behind_them():
    signals = usual(home_finishing_15=-1.0, away_points=0.5)
    signals[HOME]["facts"]["finishing"] = {15: {"goals": 12, "shots_on_target": 60, "matches": 14}, 5: None}
    signals[AWAY]["facts"].update(points=0.5, win_streak=0)
    _, reason = reason_of(signals)
    assert reason == {"kind": "finishing", "team": HOME, "raises": "goals", "goals": 12, "shots_on_target": 60,
                      "usual_goals": pytest.approx(18.6), "matches": 14, "also": None}
    signals = usual(home_points=0.2)
    signals[HOME]["facts"].update(points=0.2, matches=15, win_streak=0)
    assert rules.numbers("form", signals[HOME], {}) == {"points": 0.2, "matches": 15, "win_streak": 0, "usual_points": 1.3838}
    signals[HOME]["facts"].update(days=3, scoreless=4, place=9, teams=20)
    assert rules.numbers("rest", signals[HOME], {}) == {"days": 3}
    assert rules.numbers("scoreless", signals[HOME], {}) == {"matches_without_goal": 4}
    assert rules.numbers("nothing_to_play_for", signals[HOME], {}) == {"place": 9, "teams": 20}


def test_the_window_that_drives_the_reason_is_the_one_shown():
    signals = usual(away_keeping_5=-1.0, away_keeping_15=-0.5)
    signals[AWAY]["facts"]["keeping"] = {15: {"goals": 9, "shots_on_target": 60, "matches": 15},
                                         5: {"goals": 1, "shots_on_target": 25, "matches": 5}}
    _, reason = reason_of(signals)
    assert (reason["kind"], reason["goals"], reason["matches"]) == ("keeping", 1, 5)


def test_a_bet_no_signal_backs_says_so():
    quotes = {"Over": 2.4, "Under": 1.70}
    bet = rules.other_bet(FX, BASE + market(16, quotes, 1.5, {"Over": 2.9, "Under": 1.50}), told(usual()))
    assert bet.reason == {"kind": "price", "also": None}


def test_the_card_bet_is_version_ones():
    form = {**told(usual(), strictness=0.4), "referee_average": 5.3, "referee_matches": 31, "league_cards": 4.1}
    ours, theirs = rules.card_bet(FX, cards(1.80), form), first.card_bet(FX, cards(1.80), form)
    assert ours.reason == {**theirs.reason, "also": None} and ours.chance == theirs.chance and ours.pool == "card"
    assert rules.card_bet(FX, cards(1.80), told(usual())) is None


def bet(number, pool, chance, typical):
    return Bet(number, pool, 80 if pool == "card" else 5, "Over", 2.5, chance, chance, typical, 4, {})


def test_doubles_go_by_value_and_trebles_by_chance():
    others = [bet(1, "other", 0.45, 2.45), bet(2, "other", 0.44, 2.45), bet(3, "other", 0.72, 1.45), bet(4, "other", 0.71, 1.46),
              bet(5, "other", 0.70, 1.47)]
    found = rules.parlays([], others)
    doubles, trebles = ([p for p in found if p.kind == kind] for kind in ("mixed_double", "mixed_treble"))
    assert {b.fixture_id for b in doubles[0].bets} == {1, 2} and {b.fixture_id for b in trebles[0].bets} == {3, 4, 5}
    values = [p.chance * p.typical for p in doubles]
    assert values == sorted(values, reverse=True) and min(values) >= 1.02 and all(p.chance * p.typical >= 1.03 for p in trebles)
    assert doubles[0].good_at == first.good_at(doubles[0].chance, 1.02)


def test_no_card_is_needed_and_never_two():
    card = [bet(n, "card", 0.62, 1.75) for n in range(1, 5)]
    assert rules.parlays(card, []) == []
    other = [bet(n, "other", 0.70, 1.48) for n in (1, 11, 12, 13)]
    found = rules.parlays(card, other)
    for parlay in found:
        assert sum(b.pool == "card" for b in parlay.bets) <= 1 and len({b.fixture_id for b in parlay.bets}) == len(parlay.bets)
    for kind, most in (("mixed_double", 3), ("mixed_treble", 2)):
        used = [b.fixture_id for p in found if p.kind == kind for b in p.bets]
        assert len(used) == len(set(used)) and 0 < sum(p.kind == kind for p in found) <= most


def test_only_the_best_eighteen_bets_are_combined():
    weak = bet(99, "other", 0.60, 1.68)  # 1.008: the nineteenth by value, and the nineteenth by chance
    strong = [bet(n, "other", 0.70, 1.46) for n in range(1, 19)]
    assert all(b.fixture_id != 99 for p in rules.parlays([], [weak, *strong]) for b in p.bets)


def test_the_days_do_not_see_each_other():
    """A kickoff after midnight in Bucharest may use the evening before."""
    past = [played(1, "2026-12-26", (3, 0))]
    night = Fixture(1, datetime(2026, 12, 26, 22, 30, tzinfo=timezone.utc), 39, 1, 2, None)
    assert values(past, HOME, night)["win_streak"] == 1 and values(past, HOME, night)["short_rest"] == 1
    assert math.isclose(sum(rules.moves(rules.form(past, [night])[1]["signals"])), sum(
        weight * (value - usual_) for kind, _, name, usual_, weight in rules.SIGNALS for side in (HOME, AWAY)
        if (value := values(past, side, night)[name]) is not None))
