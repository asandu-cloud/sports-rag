"""The parlays' second rules (tracker D179, design ``docs/superpowers/specs/2026-12-30-parlays-v2-design.md``).

One pool of bets, the strongest signals decide: Over cards with a strict referee, exactly as version 1, and goals, result,
double chance and handicap bets where the odds overreact to form. Eleven signals of that move each side's expected goals;
version 1's scorelines turn them into every bet's chance. At most one card bet in a parlay, and none is required.

Pure, like ``mixed_parlays``, whose odds, scorelines and card bets it uses. The numbers are ``parlays.v2``, frozen on the
owner's approval (30 Dec 2026) and learned on 2013-2022; changing one makes a new version.
"""
from __future__ import annotations

import itertools
from collections import defaultdict, deque
from dataclasses import replace
from datetime import date
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import mixed_parlays as first
from .mixed_parlays import Bet, Fixture, Parlay, Past, Quote

VERSION = "parlays.v2"
# kind of reason, whose goals it moves (the team's own or its opponent's), value, usual, weight
SIGNALS = (
    ("form", "own", "points", 1.3838, -0.00645),
    ("form", "other", "points", 1.3838, 0.01606),
    ("form", "own", "win_streak", 0.7028, -0.00400),
    ("scoreless", "own", "scoreless", 0.3850, 0.01327),
    ("finishing", "own", "finishing_15", 0.0097, -0.05353),
    ("finishing", "own", "finishing_5", 0.0082, 0.01680),
    ("keeping", "other", "keeping_15", 0.0059, 0.00248),
    ("keeping", "other", "keeping_5", 0.0069, -0.04545),
    ("rest", "own", "short_rest", 0.1112, 0.02122),
    ("rest", "other", "short_rest", 0.1112, -0.03942),
    ("nothing_to_play_for", "own", "nothing", 0.0485, 0.07079),
)
MOST_MOVED = 0.4
GOALS_A_SHOT = 0.31  # goals a shot on target is usually worth
LAST, RECENT, WINDOW_SHRINK, WINDOW_MIN = 15, 5, 4, 4
POINTS_MIN = 10
SHORT_REST = 3  # days
SEASON_LATE, MID_TABLE = 0.85, (0.35, 0.70)
MAX_TYPICAL = 2.60
KINDS = (("mixed_double", 2, 1.02, 3, "value"), ("mixed_treble", 3, 1.03, 2, "chance"))  # kind, bets, minimum, most, order
BETS_USED = 18
SIDES = ("home", "away")
OTHER_SIDE = {"home": "away", "away": "home"}
ONLY_WHEN_TRUE = {"scoreless": "scoreless", "rest": "short_rest", "nothing_to_play_for": "nothing"}


# Past matches ------------------------------------------------------------------------------------------------------

class _Team:
    """One team's matches so far, in every competition."""

    def __init__(self):
        self.points = deque(maxlen=LAST)
        self.shots = {name: deque(maxlen=LAST) for name in ("finishing", "keeping")}  # (goals, on target) or None
        self.win_streak = self.scoreless = 0
        self.day: Optional[str] = None

    def add(self, day: str, goals: Tuple[int, int], on_target: Optional[Tuple[Optional[int], Optional[int]]]) -> None:
        scored, conceded = goals
        self.day = day
        self.points.append(3 if scored > conceded else 1 if scored == conceded else 0)
        self.win_streak = self.win_streak + 1 if scored > conceded else 0
        self.scoreless = self.scoreless + 1 if scored == 0 else 0
        for name, side in (("finishing", 0), ("keeping", 1)):
            shots = on_target[side] if on_target else None
            self.shots[name].append(None if shots is None else (goals[side], shots))

    def read(self, day: str) -> Tuple[Dict[str, Optional[float]], Dict[str, Any]]:
        """The signals' values before ``day``, and the plain numbers a reason shows."""
        points = sum(self.points) / len(self.points) if len(self.points) >= POINTS_MIN else None
        days = (date.fromisoformat(day) - date.fromisoformat(self.day)).days if self.day else None
        values: Dict[str, Optional[float]] = {
            "points": points, "win_streak": self.win_streak, "scoreless": self.scoreless,
            "short_rest": int(days is not None and days <= SHORT_REST)}
        facts: Dict[str, Any] = {"points": points, "matches": len(self.points), "win_streak": self.win_streak,
                                 "scoreless": self.scoreless, "days": days}
        for name, matches in self.shots.items():
            facts[name] = {}
            for window in (LAST, RECENT):
                known = [match for match in list(matches)[-window:] if match is not None]
                goals, shots = sum(g for g, _ in known), sum(s for _, s in known)
                enough = len(known) >= WINDOW_MIN
                values[f"{name}_{window}"] = (goals - GOALS_A_SHOT * shots) / (window + WINDOW_SHRINK) if enough else None
                facts[name][window] = {"goals": goals, "shots_on_target": shots, "matches": len(known)} if enough else None
        return values, facts


class _Table:
    """One league season's table so far."""

    def __init__(self):
        self.points, self.difference, self.played = defaultdict(int), defaultdict(int), defaultdict(int)

    def add(self, home: int, away: int, goals: Tuple[int, int]) -> None:
        for team, scored, conceded in ((home, *goals), (away, *goals[::-1])):
            self.points[team] += 3 if scored > conceded else 1 if scored == conceded else 0
            self.difference[team] += scored - conceded
            self.played[team] += 1

    def read(self, home: int, team: int) -> Dict[str, Any]:
        """The team's place, and whether it has nothing to play for: late in the season (by the home side's matches, and
        not after the last round) and in the middle of the table."""
        teams = len(self.points)
        if team not in self.points or home not in self.points or teams < 2:
            return {"nothing": 0, "place": None, "teams": None}
        order = sorted(self.points, key=lambda one: (-self.points[one], -self.difference[one]))
        place, played = order.index(team) + 1, self.played[home] / (2 * (teams - 1))
        middle = MID_TABLE[0] <= place / teams <= MID_TABLE[1]
        return {"nothing": int(SEASON_LATE < played < 1 and middle), "place": place, "teams": teams}


def form(past: Iterable[Past], fixtures: Sequence[Fixture]) -> Dict[int, Dict[str, Any]]:
    """Version 1's form (the referee is the same) with each side's ``signals``: ``values`` by ``SIGNALS``' names, None
    when unknown, and the plain ``facts``. ``past`` is oldest first; only earlier days count."""
    past = list(past)
    found = first.form(past, fixtures)
    teams: Dict[int, _Team] = defaultdict(_Team)
    tables: Dict[Tuple[int, int], _Table] = defaultdict(_Table)

    def read(fixture: Fixture, day: str) -> None:
        signals = {}
        table = _Table() if fixture.season is None else tables[fixture.competition, fixture.season]
        for side, team in (("home", fixture.home), ("away", fixture.away)):
            values, facts = teams[team].read(day)
            stands = table.read(fixture.home, team)
            signals[side] = {"values": {**values, "nothing": stands.pop("nothing")}, "facts": {**facts, **stands}}
        found[fixture.fixture_id]["signals"] = signals

    waiting = deque(sorted(((first.local_day(f.kickoff), f) for f in fixtures), key=lambda item: item[0]))
    for day, matches in itertools.groupby(past, key=lambda match: match.day):
        while waiting and waiting[0][0] <= day:
            read(waiting[0][1], waiting.popleft()[0])
        if not waiting:
            break
        for match in matches:
            if match.goals is None:
                continue
            teams[match.home].add(day, match.goals, match.on_target)
            teams[match.away].add(day, match.goals[::-1], match.on_target and match.on_target[::-1])
            if match.season is not None:
                tables[match.competition, match.season].add(match.home, match.away, match.goals)
    for day, fixture in waiting:
        read(fixture, day)
    return found


# The bets ----------------------------------------------------------------------------------------------------------

def moves(signals: Mapping[str, Any], without: Optional[Tuple[str, str]] = None) -> Tuple[float, float]:
    """How far the signals move the home and the away side's expected goals (logarithms), at most ``MOST_MOVED``;
    ``without`` leaves out one kind of one team. An unknown value counts as usual."""
    total = dict.fromkeys(SIDES, 0.0)
    for team in SIDES:
        for kind, whose, name, usual, weight in SIGNALS:
            value = signals[team]["values"][name]
            if value is not None and (kind, team) != without:
                total[team if whose == "own" else OTHER_SIDE[team]] += weight * (value - usual)
    return tuple(max(-MOST_MOVED, min(MOST_MOVED, total[side])) for side in SIDES)


def numbers(kind: str, team: Mapping[str, Any], pushes: Mapping[str, float]) -> Dict[str, Any]:
    """What a reason of this kind shows. ``pushes`` is each value's own part in the move, in the group's direction: of
    finishing's and keeping's two windows, the one that pushes harder is shown."""
    facts = team["facts"]
    if kind == "form":
        return {"points": facts["points"], "matches": facts["matches"], "win_streak": facts["win_streak"],
                "usual_points": SIGNALS[0][3]}
    if kind == "scoreless":
        return {"matches_without_goal": facts["scoreless"]}
    if kind == "rest":
        return {"days": facts["days"]}
    if kind == "nothing_to_play_for":
        return {"place": facts["place"], "teams": facts["teams"]}
    window = max((LAST, RECENT), key=lambda size: pushes.get(f"{kind}_{size}", 0.0))
    shown = facts[kind][window]
    return {"goals": shown["goals"], "shots_on_target": shown["shots_on_target"],
            "usual_goals": GOALS_A_SHOT * shown["shots_on_target"], "matches": shown["matches"]}


def _reason(signals: Mapping[str, Any], goals_of, chance: float, chance_with) -> Dict[str, Any]:
    """The signal whose removal takes most away from the bet's chance, and the second. Only what pushes towards the bet
    and is really there, and no form from too few matches; ``price`` when nothing is."""
    everything, found = goals_of(moves(signals)), []
    for team in SIDES:
        for kind in dict.fromkeys(kind for kind, *_ in SIGNALS):
            values = signals[team]["values"]
            if (kind in ONLY_WHEN_TRUE and not values[ONLY_WHEN_TRUE[kind]]) or (kind == "form" and values["points"] is None):
                continue
            left = moves(signals, without=(kind, team))
            gain = chance - chance_with(left)
            if gain <= 1e-9:
                continue
            parts = {name: weight * (values[name] - usual) for one, _, name, usual, weight in SIGNALS
                     if one == kind and values[name] is not None}
            way = 1 if sum(parts.values()) >= 0 else -1
            found.append((gain, {"kind": kind, "team": team, "raises": "goals" if everything > goals_of(left) else "fewer_goals",
                                 **numbers(kind, signals[team], {name: way * part for name, part in parts.items()})}))
    found.sort(key=lambda item: -item[0])
    if not found:
        return {"kind": "price", "also": None}
    return {**found[0][1], "also": found[1][1] if len(found) > 1 else None}


def card_bet(fixture: Fixture, quotes: Sequence[Quote], form: Mapping[str, Any]) -> Optional[Bet]:
    bet = first.card_bet(fixture, quotes, form)
    return bet and replace(bet, reason={**bet.reason, "also": None})


def other_bet(fixture: Fixture, quotes: Sequence[Quote], form: Mapping[str, Any]) -> Optional[Bet]:
    """The match's goals, result, double chance or handicap bet furthest above break-even once the signals are counted
    in, from 1% below it, or None."""
    found = first.best_moved(fixture, quotes, moves(form["signals"]), MAX_TYPICAL)
    if found is None:
        return None
    bet, chance_with, goals_of = found
    return replace(bet, reason=_reason(form["signals"], goals_of, bet.chance, chance_with))


# The parlays -------------------------------------------------------------------------------------------------------

def parlays(cards: Sequence[Bet], others: Sequence[Bet]) -> List[Parlay]:
    """The day's doubles by value, then its trebles by chance, each from the ``BETS_USED`` best bets in that order. At most
    one card bet in each, and no match twice within a kind."""
    found: List[Parlay] = []
    for kind, wanted, minimum, most, order in KINDS:
        def best(item):
            return -(item.chance * item.typical if order == "value" else item.chance)  # noqa: B023
        bets = sorted((*cards, *others), key=lambda bet: (best(bet), bet.fixture_id, bet.pool))[:BETS_USED]
        options = [parlay for picked in itertools.combinations(bets, wanted)
                   if sum(bet.pool == "card" for bet in picked) <= 1 and (parlay := first.combined(kind, picked, minimum))]
        options.sort(key=lambda parlay: (best(parlay), [bet.fixture_id for bet in parlay.bets]))
        found += first.chosen(options, most)
    return found
