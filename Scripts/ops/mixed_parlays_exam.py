"""The mixed parlays' one final exam (tracker D171): do teams on a scoring run score less than the odds expect?

The effect was found on football-data's seasons 2012-2022. Seasons 2023-2025 were kept aside and never used to choose
the rules, so they are asked once, with nothing changed afterwards. The command first repeats 2012-2022 with the
production rules (``services/mixed_parlays.py``) and stops unless it finds the known effect; only then does it read the
locked seasons. Pass: the goals run's effect is negative with its whole 95% range below zero.

Each match gives two sides. A side's goals are fitted to the market's expected goals (from the average odds before
closing) times exp(constant + home + effect x goals run + effect x shots-on-target run). Reads
``Index/game_read_history.sqlite3`` only and refuses to run twice.

    python -m Scripts.ops.mixed_parlays_exam
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import datetime, time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from Scripts.data_platform import devig
from Scripts.data_platform.services import mixed_parlays as rules

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT / "Index" / "game_read_history.sqlite3"
OUT = ROOT / "Research" / "mixed-parlays-2026-12-29" / "exam.json"
FIRST, LAST, LOCKED = 2012, 2022, (2023, 2025)
KNOWN, TOLERANCE = rules.RUN_WEIGHTS[0], 0.003
AVERAGES = ("Market average", "BetBrain average")
Side = Tuple[int, float, int, float, float]  # goals, the market's expected goals, home, goals run, on-target run


def run_effect(rows: Sequence[Side]) -> Dict[str, Any]:
    """The goals run's effect on log goals beyond the market, with its 95% range (Poisson, Newton's method)."""
    data = np.array(rows, dtype=float)
    goals, expected = data[:, 0], data[:, 1]
    known = np.column_stack([np.ones(len(data)), data[:, 2:]])
    fit = np.zeros(known.shape[1])
    for _ in range(25):
        mean = expected * np.exp(known @ fit)
        information = (known.T * mean) @ known
        fit = fit + np.linalg.solve(information, known.T @ (goals - mean))
    error = float(np.sqrt(np.linalg.inv(information)[2, 2]))
    return {"effect": float(fit[2]), "low": float(fit[2] - 1.96 * error), "high": float(fit[2] + 1.96 * error),
            "on_target": float(fit[3]), "sides": len(data)}


def load_sides(path: Path, first: int, last: int) -> List[Side]:
    """Both sides of every priced match of seasons ``first`` to ``last``, their runs from every match before it since
    2012. No later season is read."""
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        matches = db.execute(
            "SELECT id, season, competition, match_date, home_name, away_name, fthg, ftag, hst, ast FROM matches "
            "WHERE season BETWEEN ? AND ? AND fthg IS NOT NULL ORDER BY match_date, id", (FIRST, last)).fetchall()
        prices: Dict[int, Dict[str, Dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
        for match_id, market, selection, price in db.execute(
                f"SELECT o.match_id, o.market, o.selection, o.price FROM odds o JOIN matches m ON m.id = o.match_id "
                f"WHERE m.season BETWEEN ? AND ? AND o.closing = 0 AND o.suspect = 0 AND o.market IN ('1x2', 'ou25') "
                f"AND o.bookmaker IN ({', '.join('?' * len(AVERAGES))})", (first, last, *AVERAGES)):
            prices[match_id][market][selection] = price
    past, asked, goals = [], [], {}
    for number, season, competition, day, home, away, home_goals, away_goals, home_on, away_on in matches:
        past.append(rules.Past(number, day, competition, home, away, None, (home_goals, away_goals),
                               (home_on, away_on) if None not in (home_on, away_on) else None, None))
        result, total = prices[number]["1x2"], prices[number]["ou25"]
        if season >= first and len(result) == 3 and len(total) == 2:
            noon = datetime.combine(datetime.fromisoformat(day), time(12), rules.ZONE)
            asked.append(rules.Fixture(number, noon, competition, home, away, None))
            goals[number] = (home_goals, away_goals)
    form, sides = rules.form(past, asked), []
    for fixture in asked:
        run = form[fixture.fixture_id]["run"]
        if run is None:
            continue
        result, total = prices[fixture.fixture_id]["1x2"], prices[fixture.fixture_id]["ou25"]
        home, _, away = devig.power([result["home"], result["draw"], result["away"]])
        expected = rules.expected_goals(home, away, devig.power([total["over"], total["under"]])[0])
        for side in (0, 1):
            sides.append((goals[fixture.fixture_id][side], expected[side], 1 - side, run[side], run[side + 2]))
    return sides


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--history", type=Path, default=HISTORY)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"The exam has been taken: {args.out} holds the result. It is not taken twice.")
    old = run_effect(load_sides(args.history, FIRST, LAST))
    print(f"{FIRST}-{LAST}: {old['effect']:+.4f} [{old['low']:+.4f}, {old['high']:+.4f}] on {old['sides']} sides")
    if abs(old["effect"] - KNOWN) > TOLERANCE:
        raise SystemExit(f"{FIRST}-{LAST} should give {KNOWN:+.4f}: something differs, so the locked seasons stay shut.")
    new = run_effect(load_sides(args.history, *LOCKED))
    passed = new["high"] < 0
    args.out.write_text(json.dumps({"rules": rules.VERSION, "old": old, "locked": new, "passed": passed}, indent=2))
    print(f"{LOCKED[0]}-{LOCKED[1]}: {new['effect']:+.4f} [{new['low']:+.4f}, {new['high']:+.4f}] on {new['sides']} "
          f"sides: {'PASSED' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
