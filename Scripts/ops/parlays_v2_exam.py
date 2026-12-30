"""The parlays' second rules' one final exam (tracker D179): do the odds overreact to form as the eleven signals say?

The signals and their weights come from football-data's seasons 2013-2022. Seasons 2023-2025 were opened once before, for
version 1's scoring run, and none of these signals or weights was chosen on them. The command first learns the weights
again on 2013-2022 with the production rules (``services/mixed_parlays_v2.py``) and stops unless they move the goals as
the frozen ones do (the research read the odds' expected goals off a finer grid, so not to the last digit); only then does it read the locked seasons. Pass: the model's own move, fitted against the goals scored beyond the
average odds, has a slope whose whole 95% range is above zero (1 would mean the model is exactly right).

Shown beside it, deciding nothing: version 1's slope on the same sides, and version 2's bets at the average odds. Reads
``Index/game_read_history.sqlite3`` only and refuses to run twice.

    python -m Scripts.ops.parlays_v2_exam
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import datetime, time
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from Scripts.data_platform import devig
from Scripts.data_platform.services import mixed_parlays as first
from Scripts.data_platform.services import mixed_parlays_v2 as rules

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT / "Index" / "game_read_history.sqlite3"
OUT = ROOT / "Research" / "parlay-indicators-2026-12-30" / "exam.json"
EARLIEST, LEARNED, LOCKED = 2012, (2013, 2022), (2023, 2025)
RIDGE, TOLERANCE = 300.0, 0.005  # the most the two sets of weights may move a side's goals apart
AVERAGES = ("Market average", "BetBrain average")


class Sides(NamedTuple):
    """Two rows a match, home first."""
    goals: Any
    expected: Any
    home: Any
    values: Any  # the signals' values in ``SIGNALS``' order, as they apply to this side's goals
    move: Any
    before: Any  # version 1's move, NaN where it has none
    matches: Any  # one a match: (day, season, expected goals, moves, prices, score)


def _fit(goals, expected, known, ridge) -> Tuple[np.ndarray, np.ndarray]:
    """Goals ~ expected x exp(known @ weights) (Poisson, Newton's method), and the weights' errors."""
    weights, penalty = np.zeros(known.shape[1]), np.diag(ridge)
    for _ in range(30):
        mean = expected * np.exp(np.clip(known @ weights, -1, 1))
        information = (known.T * mean) @ known + penalty
        weights = weights + np.linalg.solve(information, known.T @ (goals - mean) - penalty @ weights)
    return weights, np.sqrt(np.diag(np.linalg.inv(information)))


def learn(goals, expected, home, values) -> Tuple[np.ndarray, np.ndarray]:
    """Each signal's usual value and weight, as the frozen ones were learned: standardised, unknown as usual, ridge 300."""
    usual, spread = np.nanmean(values, axis=0), np.nanstd(values, axis=0, ddof=1)
    scaled = (np.where(np.isnan(values), usual, values) - usual) / spread
    known = np.column_stack([np.ones(len(goals)), home, scaled])
    weights, _ = _fit(goals, expected, known, [0.0, 0.0] + [RIDGE] * scaled.shape[1])
    return usual, weights[2:] / spread


def drift(values, usual, weights) -> float:
    """The furthest the learned weights and the frozen ones move any side's goals apart."""
    frozen = np.array([row[3:] for row in rules.SIGNALS])
    ours, theirs = (np.where(np.isnan(values), 0.0, values - at) @ by for at, by in ((usual, weights), frozen.T))
    return float(np.abs(ours - theirs).max())


def slope(goals, expected, home, move) -> Dict[str, Any]:
    """How much of the model's move turned up, with its 95% range."""
    known = np.column_stack([np.ones(len(goals)), home, move])
    weights, errors = _fit(goals, expected, known, [0.0] * 3)
    return {"slope": float(weights[2]), "low": float(weights[2] - 1.96 * errors[2]),
            "high": float(weights[2] + 1.96 * errors[2]), "sides": len(goals)}


def load(path: Path, start: int, end: int) -> Sides:
    """Both sides of every priced match of seasons ``start`` to ``end``, with what the production rules knew before it.
    No later season is read."""
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT id, season, competition, match_date, home_name, away_name, fthg, ftag, hst, ast FROM matches "
            "WHERE season BETWEEN ? AND ? AND fthg IS NOT NULL ORDER BY match_date, id", (EARLIEST, end)).fetchall()
        prices: Dict[int, Dict[tuple, float]] = defaultdict(dict)
        for number, market, selection, line, price in db.execute(
                f"SELECT o.match_id, o.market, o.selection, o.line, o.price FROM odds o JOIN matches m ON m.id = o.match_id "
                f"WHERE m.season BETWEEN ? AND ? AND o.closing = 0 AND o.suspect = 0 AND o.market IN ('1x2', 'ou25', 'ah') "
                f"AND o.bookmaker IN ({', '.join('?' * len(AVERAGES))})", (start, end, *AVERAGES)):
            prices[number][market, selection, line if market == "ah" else None] = price
    past, asked, facts = [], [], {}
    for number, season, competition, day, home, away, scored, conceded, home_on, away_on in rows:
        past.append(first.Past(number, day, competition, home, away, None, (scored, conceded),
                               (home_on, away_on) if None not in (home_on, away_on) else None, None, season))
        priced = [prices[number].get(key) for key in (("1x2", "home", None), ("1x2", "draw", None), ("1x2", "away", None),
                                                      ("ou25", "over", None), ("ou25", "under", None))]
        if season >= start and None not in priced:
            noon = datetime.combine(datetime.fromisoformat(day), time(12), first.ZONE)
            asked.append(first.Fixture(number, noon, competition, home, away, None, season=season))
            facts[number] = (day, season, priced, (scored, conceded))
    form = rules.form(past, asked)
    goals, expected, home, values, move, before, matches = [], [], [], [], [], [], []
    for fixture in asked:
        day, season, priced, score = facts[fixture.fixture_id]
        told = form[fixture.fixture_id]
        win, _, loss = devig.power(priced[:3])
        market = first.expected_goals(win, loss, devig.power(priced[3:])[0])
        moves = rules.moves(told["signals"])
        run = told["run"]
        for side, name in enumerate(rules.SIDES):
            goals.append(score[side])
            expected.append(market[side])
            home.append(1 - side)
            move.append(moves[side])
            before.append(np.nan if run is None else first.RUN_WEIGHTS[0] * run[side] + first.RUN_WEIGHTS[1] * run[side + 2])
            values.append([told["signals"][name if whose == "own" else rules.OTHER_SIDE[name]]["values"][value]
                           for _, whose, value, _, _ in rules.SIGNALS])
        matches.append((day, season, market, moves, prices[fixture.fixture_id], score))
    return Sides(np.array(goals, float), np.array(expected), np.array(home, float), np.array(values, dtype=float),
                 np.array(move), np.array(before), matches)


def _bets(matches, least: float) -> Optional[Dict[str, Any]]:
    """The best bet a match at the average odds, 1.25 to 2.60, whose value is at least ``least``: its return and 95% range,
    days drawn whole. Fair chances come from the average odds alone: these seasons are not asked for Pinnacle."""
    names = {("1x2", "home"): (1, "Home"), ("1x2", "draw"): (1, "Draw"), ("1x2", "away"): (1, "Away"),
             ("ou25", "over"): (5, "Over"), ("ou25", "under"): (5, "Under"), ("ah", "home"): (4, "Home"), ("ah", "away"): (4, "Away")}
    days: Dict[str, List[float]] = defaultdict(list)
    said = 0.0
    for day, _, market, moves, prices, (scored, conceded) in matches:
        still, moved = first.grid(*market), first.grid(*(goals * np.exp(m) for goals, m in zip(market, moves)))
        groups, best = defaultdict(dict), None
        for (kind, selection, line), price in prices.items():
            # football-data's line is the home side's for both selections, as API-Football's
            groups[kind, line][selection] = price
        for (kind, line), offer in groups.items():
            if len(offer) != (3 if kind == "1x2" else 2) or (line is not None and line % 1 != 0.5):
                continue
            for selection, fair in zip(offer, devig.power(list(offer.values()))):
                bet_id, side = names[kind, selection]
                at = 2.5 if kind == "ou25" else line
                old, new = (first.chance_in(chances, bet_id, side, at) for chances in (still, moved))
                price = offer[selection]
                if not 0.02 < old < 0.98 or not first.MIN_TYPICAL <= price <= rules.MAX_TYPICAL:
                    continue
                chance = first._sigmoid(first._logit(fair) + first._logit(new) - first._logit(old))
                if chance * price >= 1 + least and (best is None or chance * price > best[0]):
                    won = first._wins(bet_id, side, at)[min(scored, first.MAX_GOALS), min(conceded, first.MAX_GOALS)]
                    best = chance * price, price if won else 0.0
        if best:
            said += best[0] - 1
            days[day].append(best[1] - 1)
    count = sum(map(len, days.values()))
    if not count:
        return None
    groups, draw = list(days.values()), random.Random(179)
    drawn = sorted(sum(map(sum, picked)) / sum(map(len, picked))
                   for picked in (draw.choices(groups, k=len(groups)) for _ in range(1000)))
    return {"bets": count, "expected": said / count, "return": sum(map(sum, groups)) / count, "low": drawn[25], "high": drawn[974]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--history", type=Path, default=HISTORY)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--rehearse", action="store_true", help="2013-2022 only; the locked seasons stay shut")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"The exam has been taken: {args.out} holds the result. It is not taken twice.")
    old = load(args.history, *LEARNED)
    usual, weights = learn(old.goals, old.expected, old.home, old.values)
    for (kind, whose, name, _, weight), found, average in zip(rules.SIGNALS, weights, usual):
        print(f"  {whose:5s} {name:13s} usual {average:.4f} weight {found:+.5f} (frozen {weight:+.5f})")
    gap = drift(old.values, usual, weights)
    print(f"  the two move a side's goals at most {gap:.4f} apart")
    if gap > TOLERANCE:
        raise SystemExit(f"{LEARNED[0]}-{LEARNED[1]} should give the frozen weights: something differs, so the locked "
                         "seasons stay shut.")
    if args.rehearse:
        print("rehearsal:", slope(*old[:3], old.move), _bets(old.matches, 0.0))
        return 0
    new = load(args.history, *LOCKED)
    both = ~np.isnan(new.before)
    found = slope(new.goals, new.expected, new.home, new.move)
    passed = found["low"] > 0
    result = {"rules": rules.VERSION, "locked": found, "passed": passed,
              "version_1": slope(*(part[both] for part in new[:3]), new.before[both]),
              "by_season": {season: slope(*(part[at] for part in (*new[:3], new.move)))
                            for season in range(LOCKED[0], LOCKED[1] + 1)
                            if (at := np.repeat([match[1] == season for match in new.matches], 2)).any()},
              "bets": {str(least): _bets(new.matches, least) for least in (-0.01, 0.0, 0.02)}}
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"{LOCKED[0]}-{LOCKED[1]}: slope {found['slope']:+.2f} [{found['low']:+.2f}, {found['high']:+.2f}] on "
          f"{found['sides']} sides: {'PASSED' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
