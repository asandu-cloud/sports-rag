"""Replay the test of the parlays' second rules with the production code (tracker D179).

The same stored morning odds and team statistics as version 1's replay (``Research/mixed-parlays-2026-12-29/``) go to
``services/mixed_parlays_v2.py``, with the test's card weights, and every bet and parlay is compared with the test run as
the design says: ``as_designed`` in ``Research/parlay-indicators-2026-12-30/replay_expected.json``. Reads those files only.

    python -m Scripts.ops.parlays_v2_replay
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict

from Scripts.data_platform.services import mixed_parlays as first
from Scripts.data_platform.services import mixed_parlays_v2 as rules
from Scripts.ops.mixed_parlays_replay import FOLDER, compare, load

EXPECTED = FOLDER.parent / "parlay-indicators-2026-12-30" / "replay_expected.json"


def replay(folder: Path):
    past, fixtures, quotes = load(folder)
    weights = json.loads((folder / "replay" / "replay_expected.json").read_text())["weights"]
    form = rules.form(past, fixtures)
    days: Dict[str, Dict[str, list]] = defaultdict(lambda: {"card": [], "other": []})
    for fixture in fixtures:
        day, told, offers = first.local_day(fixture.kickoff), form[fixture.fixture_id], quotes[fixture.fixture_id]
        for bet in (first.card_bet(fixture, offers, told, weights=tuple(weights[day[:7]])),
                    rules.other_bet(fixture, offers, told)):
            if bet is not None:
                days[day][bet.pool].append(bet)
    return days, {day: rules.parlays(bets["card"], bets["other"]) for day, bets in days.items()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--expected", type=Path, default=EXPECTED)
    parser.add_argument("--show", type=int, default=12, help="how many differences of each kind to print")
    args = parser.parse_args(argv)
    test = json.loads(args.expected.read_text())["as_designed"]
    days, made = replay(args.folder)
    others = {(day, b.fixture_id, b.bet_id, b.selection, b.line or 0): b.chance
              for day, bets in days.items() for b in bets["other"]}
    theirs = {(day, f, bet, side, 0 if line == -99 else line): chance for day, f, bet, side, line, chance, _ in test["others"]}
    ours = {(day, p.kind, tuple(sorted(b.fixture_id for b in p.bets))): p for day, kept in made.items() for p in kept}
    found = {"other bets": compare(others, theirs)}
    for kind, *_ in rules.KINDS:
        found[kind] = compare((key for key in ours if key[1] == kind),
                              ((p["day"], p["kind"], tuple(p["ids"])) for p in test["parlays"] if p["kind"] == kind))
    print(f"other bets: the chances differ by at most {max(abs(others[k] - theirs[k]) for k in others.keys() & theirs.keys()):.6f}")
    for name, result in found.items():
        print(f"{name}: {result['same']} the same, {len(result['missing'])} missing, {len(result['extra'])} extra")
        for way in ("missing", "extra"):
            for item in result[way][:args.show]:
                print(f"  {way} {item}")
    print("reasons of the bets in parlays:", dict(Counter(b.reason["kind"] for p in ours.values() for b in p.bets)))
    return 0 if not any(r["missing"] or r["extra"] for r in found.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
