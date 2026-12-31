"""The mixed parlays' rules (tracker D171, design ``docs/superpowers/specs/2026-12-29-mixed-parlays-design.md``).

Doubles and trebles from different matches, each with one Over cards bet and one or two goals, result or handicap bets.
Two things the typical odds get wrong decide the bets: a strict referee shows more cards than they expect, and a team on
a scoring run scores less. No bookmaker is named: a bet's odds are the median of the bookmakers without Pinnacle.

Pure: past matches, the day's matches and their odds in, bets and parlays out. The numbers are ``parlays.v1``, frozen on
the owner's approval (29 Dec 2026); changing one makes a new version. ``mixed_parlays_v2`` is the next, and shares the
odds, the scorelines and the card bets here.
"""
from __future__ import annotations

import functools
import itertools
import math
import statistics
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from .. import devig

VERSION = "parlays.v1"
CARD_WEIGHTS = (0.1321, 0.5345)  # constant, strictness
RUN_WEIGHTS = (-0.0575, 0.0102)  # goals run, shots-on-target run
MIN_TYPICAL, MAX_TYPICAL = 1.25, 1.90
MIN_CARD_VALUE, MIN_OTHER_VALUE = 1.00, 0.99  # chance x typical odds
MAX_OVER_PINNACLE = 1.15
MIN_BOOKMAKERS = 4  # beside Pinnacle, for the other bets
REFEREE_LAST, REFEREE_MIN, REFEREE_SHRINK = 60, 10, 25
TEAM_LAST, TEAM_SHRINK = 15, 6
LEAGUE_CARDS_LAST, LEAGUE_CARDS_MIN, LEAGUE_CARDS_ELSE = 400, 40, 4.3
LEAGUE_LAST, LEAGUE_MIN = 300, 30
KINDS = (("mixed_double", 1, 1.02, 3), ("mixed_treble", 2, 1.03, 2))  # kind, other bets, minimum, most a day
OTHERS_USED = 10
PINNACLE = "Pinnacle"
ZONE = ZoneInfo("Europe/Bucharest")  # a day is the members' day
CARDS = 80
OTHER_BETS = (1, 12, 5, 16, 17, 6, 4)
OUTCOMES = {1: 3, 12: 3, 13: 3}  # the rest have two sides
MAX_GOALS, DRAW_LIFT, FIRST_HALF = 10, 1.05, 0.45


@dataclass(frozen=True)
class Past:
    """One finished match on its ``local_day``: goals, shots on target and cards (yellow 1, red 2) as (home, away),
    None when unknown; ``on_target`` may know one side only."""
    fixture_id: int
    day: str
    competition: int
    home: int
    away: int
    referee: Optional[str]
    goals: Optional[Tuple[int, int]]
    on_target: Optional[Tuple[Optional[int], Optional[int]]]
    cards: Optional[Tuple[int, int]]
    season: Optional[int] = None  # the domestic league's season, None in a cup or a play-off


@dataclass(frozen=True)
class Fixture:
    fixture_id: int
    kickoff: datetime
    competition: int
    home: int
    away: int
    referee: Optional[str]  # the Research Area's key, as ``Past.referee``
    referee_name: Optional[str] = None
    season: Optional[int] = None  # as ``Past.season``


@dataclass(frozen=True)
class Quote:
    """One bookmaker's price, its value split as ``price_table.parse`` does."""
    fixture_id: int
    bookmaker: str
    bet_id: int
    selection: str
    line: Optional[float]
    price: float


@dataclass(frozen=True)
class Bet:
    fixture_id: int
    pool: str  # "card" or "other"
    bet_id: int
    selection: str
    line: Optional[float]
    market_chance: float
    chance: float
    typical: float
    bookmakers: int
    reason: Dict[str, Any]


@dataclass(frozen=True)
class Parlay:
    kind: str
    bets: Tuple[Bet, ...]
    chance: float
    typical: float
    good_at: float


def local_day(moment: datetime) -> str:
    return moment.astimezone(ZONE).date().isoformat()


def referee_keys(names: Iterable[Optional[str]]) -> Dict[str, str]:
    """``{raw name: key}`` as the Research Area tells referees apart: "M. Oliver, England" is Michael Oliver."""
    from .research_profiles import raw_referee_key
    return {name: raw_referee_key(name) for name in {n for n in names if n}}


# Past matches ------------------------------------------------------------------------------------------------------

def _mean(values) -> float:
    return sum(values) / len(values)


def _shrunk(values, by: int) -> float:
    return sum(values) / (len(values) + by)


class _Runs:
    """Every team's last matches in one statistic, each against its competition's average for that side at the time."""

    def __init__(self):
        last = functools.partial(deque, maxlen=TEAM_LAST)
        self.league = defaultdict(functools.partial(deque, maxlen=LEAGUE_LAST))
        self.scored, self.conceded = defaultdict(last), defaultdict(last)
        self.raw_scored, self.raw_conceded = defaultdict(last), defaultdict(last)

    def averages(self, competition) -> Optional[Tuple[float, float]]:
        seen = self.league[competition]
        return (_mean([h for h, _ in seen]), _mean([a for _, a in seen])) if len(seen) >= LEAGUE_MIN else None

    def add_day(self, matches: Sequence[Tuple[int, int, int, Tuple[int, int]]]) -> None:
        averages = {competition: self.averages(competition) for competition in {m[0] for m in matches}}
        for competition, home, away, (h, a) in matches:
            self.league[competition].append((h, a))
            average = averages[competition]
            if average is None:
                continue
            for team, scored, conceded, own, other in ((home, h, a, *average), (away, a, h, *average[::-1])):
                self.scored[team].append(scored - own)
                self.conceded[team].append(conceded - other)
                self.raw_scored[team].append(scored)
                self.raw_conceded[team].append(conceded)

    def run(self, fixture: Fixture) -> Optional[Tuple[float, float]]:
        """What the home and the away side's scoring adds up to: its own scoring and the other side's conceding."""
        if self.averages(fixture.competition) is None:
            return None
        return tuple(_shrunk(self.scored[own], TEAM_SHRINK) + _shrunk(self.conceded[other], TEAM_SHRINK)
                     for own, other in ((fixture.home, fixture.away), (fixture.away, fixture.home)))

    def team(self, team: int) -> Dict[str, Any]:
        scored, conceded = self.raw_scored[team], self.raw_conceded[team]
        return {"scored": _mean(scored) if scored else None, "conceded": _mean(conceded) if conceded else None,
                "matches": len(scored), "scored_run": _shrunk(self.scored[team], TEAM_SHRINK),
                "conceded_run": _shrunk(self.conceded[team], TEAM_SHRINK)}


def form(past: Iterable[Past], fixtures: Sequence[Fixture]) -> Dict[int, Dict[str, Any]]:
    """What the matches before each fixture's day say, by fixture id: the referee's ``strictness`` (None under
    ``REFEREE_MIN`` matches) and the sides' ``run`` (goals home and away, on target home and away; None in a
    competition too new to compare with), with the plain averages a reason shows. ``past`` is oldest first; matches on
    one day never see each other."""
    cards = defaultdict(functools.partial(deque, maxlen=LEAGUE_CARDS_LAST))
    referees = defaultdict(functools.partial(deque, maxlen=REFEREE_LAST))
    goals, on_target = _Runs(), _Runs()

    def league_cards(competition) -> float:
        seen = cards[competition]
        return _mean(seen) if len(seen) >= LEAGUE_CARDS_MIN else LEAGUE_CARDS_ELSE

    def read(fixture: Fixture) -> Dict[str, Any]:
        shown = referees[fixture.referee] if fixture.referee else ()
        enough, average = len(shown) >= REFEREE_MIN, league_cards(fixture.competition)
        run, shots, league = goals.run(fixture), on_target.run(fixture), goals.averages(fixture.competition)
        return {"strictness": _shrunk(shown, REFEREE_SHRINK) if enough else None, "referee_matches": len(shown),
                "referee_average": average + _mean(shown) if enough else None, "league_cards": average,
                "run": (*run, *shots) if run and shots else None, "league_goals": _mean(league) if league else None,
                "teams": {"home": goals.team(fixture.home), "away": goals.team(fixture.away)}}

    found, waiting = {}, sorted(fixtures, key=lambda f: f.kickoff)
    for day, matches in itertools.groupby(past, key=lambda match: match.day):
        while waiting and local_day(waiting[0].kickoff) <= day:
            fixture = waiting.pop(0)
            found[fixture.fixture_id] = read(fixture)
        if not waiting:
            break
        matches = list(matches)
        averages = {m.competition: league_cards(m.competition) for m in matches}
        for m in matches:
            if m.cards is not None:
                cards[m.competition].append(sum(m.cards))
                if m.referee:
                    referees[m.referee].append(sum(m.cards) - averages[m.competition])
        goals.add_day([(m.competition, m.home, m.away, m.goals) for m in matches if m.goals is not None])
        on_target.add_day([(m.competition, m.home, m.away, m.on_target) for m in matches
                           if m.on_target is not None and None not in m.on_target])
    for fixture in waiting:
        found[fixture.fixture_id] = read(fixture)
    return found


# The scorelines ----------------------------------------------------------------------------------------------------

_HOME, _AWAY = np.mgrid[0:MAX_GOALS + 1, 0:MAX_GOALS + 1]
_FACTORIAL = np.array([math.factorial(n) for n in range(MAX_GOALS + 1)], dtype=float)
_STEPS = np.round(np.arange(0.20, 4.0001, 0.05), 2)


def grid(home: float, away: float) -> np.ndarray:
    """Every scoreline's chance from the two sides' expected goals: independent counts, draws a little likelier."""
    goals = np.arange(MAX_GOALS + 1)
    chances = np.outer(np.exp(-home) * home ** goals / _FACTORIAL, np.exp(-away) * away ** goals / _FACTORIAL)
    chances = np.where(_HOME == _AWAY, chances * DRAW_LIFT, chances)
    return chances / chances.sum()


def _wins(bet_id: int, selection: str, line: Optional[float]) -> np.ndarray:
    lead, total = _HOME - _AWAY, _HOME + _AWAY
    if bet_id == 1:
        return {"Home": lead > 0, "Draw": lead == 0, "Away": lead < 0}[selection]
    if bet_id == 12:
        return {"Home/Draw": lead >= 0, "Home/Away": lead != 0, "Draw/Away": lead <= 0}[selection]
    if bet_id == 4:  # API-Football's "Away -1.5" is the away side with +1.5
        return lead + line > 0 if selection == "Home" else lead + line < 0
    count = {16: _HOME, 17: _AWAY}.get(bet_id, total)
    return count > line if selection == "Over" else count < line


def chance_in(chances: np.ndarray, bet_id: int, selection: str, line: Optional[float]) -> float:
    return float(chances[_wins(bet_id, selection, line)].sum())


@functools.lru_cache(maxsize=1)
def _market_table() -> Tuple[np.ndarray, List[Tuple[float, float]]]:
    pairs = [(float(home), float(away)) for home in _STEPS for away in _STEPS]
    rows = []
    for pair in pairs:
        chances = grid(*pair)
        rows.append((chance_in(chances, 1, "Home", None), chance_in(chances, 1, "Away", None),
                     chance_in(chances, 5, "Over", 2.5)))
    return np.array(rows), pairs


def expected_goals(home: float, away: float, over: float) -> Tuple[float, float]:
    """The two sides' expected goals whose scorelines come nearest to the market's home win, away win and over 2.5."""
    table, pairs = _market_table()
    return pairs[int(((table - (home, away, over)) ** 2).sum(axis=1).argmin())]


# The bets ----------------------------------------------------------------------------------------------------------

def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _half(line: Optional[float]) -> bool:
    return line is None or line % 1 == 0.5


def _playable(typical: float, most: float = MAX_TYPICAL) -> bool:
    return MIN_TYPICAL <= typical <= most


def _offers(quotes: Iterable[Quote], bet_ids) -> Dict[tuple, Dict[str, float]]:
    """``{(bookmaker, bet, line): {selection: price}}`` with every side of the bet priced, half lines only. A price
    whose line could not be read is left out: only the result and double chance have none."""
    found: Dict[tuple, Dict[str, float]] = defaultdict(dict)
    for q in quotes:
        if q.bet_id in bet_ids and _half(q.line) and (q.line is None) == (q.bet_id in OUTCOMES):
            found[q.bookmaker, q.bet_id, q.line][q.selection] = q.price
    return {key: prices for key, prices in found.items() if len(prices) == OUTCOMES.get(key[1], 2)}


def typical_odds(quotes: Iterable[Quote], bet_id: int, selection: str, line: Optional[float]) -> Optional[float]:
    """The median of the bookmakers without Pinnacle that price both sides, or None when none does."""
    prices = [offer[selection] for (bookmaker, _, at), offer in _offers(quotes, (bet_id,)).items()
              if bookmaker != PINNACLE and at == line and selection in offer]
    return statistics.median(prices) if prices else None


def card_bet(fixture: Fixture, quotes: Sequence[Quote], form: Mapping[str, Any], *,
             weights: Tuple[float, float] = CARD_WEIGHTS) -> Optional[Bet]:
    """The match's Over cards bet furthest above break-even once the referee is counted in, or None."""
    if form["strictness"] is None:
        return None
    lines: Dict[float, List[Tuple[float, float]]] = defaultdict(list)
    for (bookmaker, _, line), prices in _offers(quotes, (CARDS,)).items():
        if bookmaker != PINNACLE and {"Over", "Under"} == set(prices):
            lines[line].append((devig.proportional([prices["Over"], prices["Under"]])[0], prices["Over"]))
    best = None
    for line, offers in sorted(lines.items()):
        typical = statistics.median(price for _, price in offers)
        market = _mean([chance for chance, _ in offers])
        chance = _sigmoid(_logit(market) + weights[0] + weights[1] * form["strictness"])
        if _playable(typical) and chance * typical >= MIN_CARD_VALUE \
                and (best is None or chance * typical > best.chance * best.typical):
            best = Bet(fixture.fixture_id, "card", CARDS, "Over", line, market, chance, typical, len(offers),
                       {"kind": "strict_referee", "referee": fixture.referee_name, "referee_key": fixture.referee,
                        "average": form.get("referee_average"),
                        "league_average": form.get("league_cards"), "matches": form.get("referee_matches")})
    return best


def _fair(bet_id: int, prices: Mapping[str, float]) -> Optional[Dict[str, float]]:
    """A bookmaker's fair chances: the power method, and double chance's three scaled to add up to two."""
    names, odds = list(prices), list(prices.values())
    total = sum(1 / price for price in odds)
    if bet_id == 12:
        fair = [1 / price / (total / 2) for price in odds]
        return dict(zip(names, fair)) if 0.9 < total / 2 < 1.3 and max(fair) < 1 else None
    return dict(zip(names, devig.power(odds))) if 0.98 < total < 1.35 else None


def market_chances(quotes: Sequence[Quote], bets: Iterable[int] = OTHER_BETS, *, least: int = MIN_BOOKMAKERS
                   ) -> Dict[tuple, Dict[str, Any]]:
    """``{(bet, line, selection): {chance, typical, bookmakers, pinnacle}}`` for every bet Pinnacle and at least
    ``least`` others price. Pinnacle has no double chance: its own comes from its result."""
    pinnacle: Dict[tuple, float] = {}
    others: Dict[tuple, List[Tuple[float, float]]] = defaultdict(list)
    for (bookmaker, bet_id, line), prices in _offers(quotes, bets).items():
        for selection, chance in (_fair(bet_id, prices) or {}).items():
            if bookmaker == PINNACLE:
                pinnacle[bet_id, line, selection] = chance
            else:
                others[bet_id, line, selection].append((chance, prices[selection]))
    home, draw, away = (pinnacle.get((1, None, side)) for side in ("Home", "Draw", "Away"))
    for selection, sides in (("Home/Draw", (home, draw)), ("Home/Away", (home, away)), ("Draw/Away", (draw, away))):
        pinnacle.pop((12, None, selection), None)
        if None not in sides:
            pinnacle[12, None, selection] = sum(sides)
    return {key: {"chance": (pinnacle[key] + _mean([chance for chance, _ in offers])) / 2,
                  "typical": statistics.median(price for _, price in offers), "bookmakers": len(offers),
                  "pinnacle": pinnacle[key]}
            for key, offers in others.items() if key in pinnacle and len(offers) >= least}


def _run_reason(form: Mapping[str, Any], bet_id: int) -> Dict[str, Any]:
    """The run behind the bet: the side whose expected goals it moves most, and the half of that run that is larger."""
    teams = form.get("teams")
    if not teams:
        return {"kind": "scoring_run"}
    home, away = form["run"][:2]
    side = {16: "home", 17: "away"}.get(bet_id) or ("home" if abs(home) >= abs(away) else "away")
    other = "away" if side == "home" else "home"
    about = "scored" if abs(teams[side]["scored_run"]) >= abs(teams[other]["conceded_run"]) else "conceded"
    team = side if about == "scored" else other
    return {"kind": "scoring_run", "team": team, "about": about, "scored": teams[team]["scored"],
            "conceded": teams[team]["conceded"], "league_average": form.get("league_goals"),
            "matches": teams[team]["matches"]}


class Scorelines:
    """A match's scorelines as the market has them, and every bet's chance once the two sides' expected goals are
    multiplied by exp(moves)."""

    def __init__(self, market: Mapping[tuple, Mapping[str, Any]], home: float, away: float):
        self._market, self._home, self._away = market, home, away
        self._still = self._grids((0.0, 0.0))
        self._last: Tuple[Any, Dict[float, np.ndarray]] = ((0.0, 0.0), self._still)

    @classmethod
    def of(cls, market: Mapping[tuple, Mapping[str, Any]]) -> Optional["Scorelines"]:
        """None when the market does not price the result and over 2.5 goals, which give the expected goals."""
        known = [market.get(key) for key in ((1, None, "Home"), (1, None, "Away"), (5, 2.5, "Over"))]
        return None if None in known else cls(market, *expected_goals(*(entry["chance"] for entry in known)))

    def _grids(self, moves: Tuple[float, float]) -> Dict[float, np.ndarray]:
        return {part: grid(self._home * math.exp(moves[0]) * part, self._away * math.exp(moves[1]) * part)
                for part in (1.0, FIRST_HALF)}

    def chance(self, key: tuple, moves: Tuple[float, float]) -> Optional[float]:
        """The bet's chance under ``moves``: its market chance, shifted as the scorelines shift."""
        if self._last[0] != moves:
            self._last = moves, self._grids(moves)
        bet_id, line, selection = key
        part = FIRST_HALF if bet_id == 6 else 1.0
        before, after = (chance_in(chances[part], bet_id, selection, line) for chances in (self._still, self._last[1]))
        if not 0.02 < before < 0.98:
            return None
        return _sigmoid(_logit(self._market[key]["chance"]) + _logit(after) - _logit(before))

    def goals(self, bet_id: int, moves: Tuple[float, float]) -> float:
        """The expected goals the bet is about: the match's, or one side's."""
        return (0 if bet_id == 17 else self._home * math.exp(moves[0])) + (0 if bet_id == 16 else self._away * math.exp(moves[1]))


def best_moved(fixture: Fixture, quotes: Sequence[Quote], moves: Tuple[float, float], most: float = MAX_TYPICAL
               ) -> Optional[Tuple[Bet, Callable[[Tuple[float, float]], float], Callable[[Tuple[float, float]], float]]]:
    """The match's goals, result or handicap bet furthest above break-even, from 1% below it, once the home and away
    sides' expected goals are multiplied by exp(``moves``); without a reason, and with what its chance and the goals it is
    about (the match's, or one side's) would be under other moves. None when no bet qualifies."""
    market = market_chances(quotes)
    scorelines, best = Scorelines.of(market), None
    if scorelines is None:
        return None
    for key, entry in sorted(market.items(), key=lambda item: str(item[0])):
        typical = entry["typical"]
        if not _playable(typical, most) or typical * entry["pinnacle"] >= MAX_OVER_PINNACLE:
            continue
        chance = scorelines.chance(key, moves)
        if chance is not None and chance * typical >= MIN_OTHER_VALUE \
                and (best is None or chance * typical > best[1].chance * best[1].typical):
            bet_id, line, selection = key
            best = key, Bet(fixture.fixture_id, "other", bet_id, selection, line, entry["chance"], chance, typical,
                            entry["bookmakers"], {})
    if best is None:
        return None
    return (best[1], lambda moves: scorelines.chance(best[0], moves), lambda moves: scorelines.goals(best[1].bet_id, moves))


def other_bet(fixture: Fixture, quotes: Sequence[Quote], form: Mapping[str, Any], *,
              weights: Tuple[float, float] = RUN_WEIGHTS) -> Optional[Bet]:
    """The match's goals, result or handicap bet furthest above break-even once scoring runs are counted in, from 1%
    below it, or None."""
    if form["run"] is None:
        return None
    goals_home, goals_away, shots_home, shots_away = form["run"]
    found = best_moved(fixture, quotes, (weights[0] * goals_home + weights[1] * shots_home,
                                         weights[0] * goals_away + weights[1] * shots_away))
    return found and replace(found[0], reason=_run_reason(form, found[0].bet_id))


# The parlays -------------------------------------------------------------------------------------------------------

def good_at(chance: float, minimum: float) -> float:
    """The lowest odds worth taking, rounded up to two decimals."""
    return math.ceil(round(minimum / chance * 100, 6)) / 100


def combined(kind: str, bets: Tuple[Bet, ...], minimum: float) -> Optional[Parlay]:
    """The bets as one parlay, or None when two share a match or it is under its minimum."""
    if len({bet.fixture_id for bet in bets}) < len(bets):
        return None
    chance, typical = math.prod(b.chance for b in bets), math.prod(b.typical for b in bets)
    return Parlay(kind, bets, chance, typical, good_at(chance, minimum)) if chance * typical >= minimum else None


def chosen(options: Iterable[Parlay], most: int) -> List[Parlay]:
    """The first ``most`` of the options, best first, that share no match."""
    found: List[Parlay] = []
    used = set()
    for parlay in options:
        matches = {bet.fixture_id for bet in parlay.bets}
        if len(found) == most:
            break
        if not matches & used:
            used |= matches
            found.append(parlay)
    return found


def parlays(cards: Sequence[Bet], others: Sequence[Bet]) -> List[Parlay]:
    """The day's doubles, then its trebles: the likeliest that clear their minimum, no match twice within a kind."""
    others = sorted(others, key=lambda bet: (-bet.chance, bet.fixture_id))[:OTHERS_USED]
    found: List[Parlay] = []
    for kind, wanted, minimum, most in KINDS:
        options = [parlay for card in cards for rest in itertools.combinations(others, wanted)
                   if (parlay := combined(kind, (card, *rest), minimum))]
        options.sort(key=lambda parlay: (-parlay.chance, [bet.fixture_id for bet in parlay.bets]))
        found += chosen(options, most)
    return found
