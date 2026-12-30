"""Replay the mixed parlays' test with the production rules (tracker D171).

The evidence came from throwaway scripts, kept with their inputs in ``Research/mixed-parlays-2026-12-29/``. This gives
the same stored morning odds and team statistics to ``services/mixed_parlays.py``, with the test's card weights (each
month's learned from the other two), and compares every bet and every parlay. Reads those files only.

    python -m Scripts.ops.mixed_parlays_replay
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Hashable, Iterable, List

from Scripts.data_platform.services import mixed_parlays as rules

FOLDER = Path(__file__).resolve().parents[2] / "Research" / "mixed-parlays-2026-12-29"
TEST_NAMES = {"result": 1, "double chance": 12, "goals": 5, "home goals": 16, "away goals": 17, "1H goals": 6,
              "handicap": 4}


def compare(ours: Iterable[Hashable], theirs: Iterable[Hashable]) -> Dict[str, Any]:
    ours, theirs = set(ours), set(theirs)
    return {"same": len(ours & theirs), "missing": sorted(theirs - ours), "extra": sorted(ours - theirs)}


def _moment(value: str) -> datetime:
    moment = datetime.fromisoformat(value.replace(" ", "T"))
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _pair(row, *names):
    values = [row[name] for name in names]
    return None if "" in values else tuple(int(float(value)) for value in values)


def load(folder: Path):
    """The past matches, the test's fixtures and their morning odds."""
    past, fixtures = [], {}
    with gzip.open(folder / "stats.csv.gz", "rt") as file:
        rows = list(csv.DictReader(file))
        keys = rules.referee_keys(row["ref"] for row in rows)
        for row in rows:
            moment, yellow = _moment(row["ko"]), _pair(row, "h_yellow_cards", "a_yellow_cards")
            red = tuple(int(float(row[name] or 0)) for name in ("h_red_cards", "a_red_cards"))
            match = rules.Past(int(row["f"]), rules.local_day(moment), int(row["comp"]), int(row["h"]), int(row["a"]),
                               keys.get(row["ref"]), _pair(row, "h_goals", "a_goals"),
                               tuple(int(float(row[name])) if row[name] else None for name in ("h_shots_on", "a_shots_on")),
                               None if yellow is None else tuple(y + 2 * r for y, r in zip(yellow, red)))
            past.append((moment, match))
            fixtures[match.fixture_id] = rules.Fixture(match.fixture_id, moment, match.competition, match.home,
                                                       match.away, match.referee)
    names = {}
    with gzip.open(folder / "prices.csv.gz", "rt") as file:
        for row in csv.reader(file):
            if row[0] == "B":
                names[row[1]] = row[3]
    quotes: Dict[int, List[rules.Quote]] = defaultdict(list)
    with gzip.open(folder / "am.csv.gz", "rt") as file:
        for kind, fixture_id, book, bet_id, selection, line, price in csv.reader(file):
            if kind == "P":
                quotes[int(fixture_id)].append(rules.Quote(int(fixture_id), names[book], int(bet_id), selection,
                                                           float(line) if line else None, float(price)))
    past.sort(key=lambda item: item[0])
    return [match for _, match in past], [fixtures[i] for i in sorted(quotes) if i in fixtures], quotes


def replay(folder: Path, weights: Dict[str, List[float]]):
    past, fixtures, quotes = load(folder)
    form = rules.form(past, fixtures)
    days: Dict[str, Dict[str, list]] = defaultdict(lambda: {"card": [], "other": []})
    for fixture in fixtures:
        day, told = rules.local_day(fixture.kickoff), form[fixture.fixture_id]
        for bet in (rules.card_bet(fixture, quotes[fixture.fixture_id], told, weights=tuple(weights[day[:7]])),
                    rules.other_bet(fixture, quotes[fixture.fixture_id], told)):
            if bet is not None:
                days[day][bet.pool].append(bet)
    return days, {day: rules.parlays(bets["card"], bets["other"]) for day, bets in days.items()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--show", type=int, default=12, help="how many differences of each kind to print")
    args = parser.parse_args(argv)
    test = json.loads((args.folder / "replay" / "replay_expected.json").read_text())
    days, made = replay(args.folder, test["weights"])
    cards = {(day, b.fixture_id, b.line): b.chance for day, bets in days.items() for b in bets["card"]}
    others = {(day, b.fixture_id, b.bet_id, b.selection, b.line or 0): b.chance
              for day, bets in days.items() for b in bets["other"]}
    test_cards = {(day, f, line): chance for day, f, line, chance, _ in test["cards"]}
    test_others = {(day, f, TEST_NAMES[name], side, 0 if line == -99 else line): chance
                   for day, f, name, side, line, chance, _ in test["others"]}
    found = {
        "card bets": compare(cards, test_cards), "other bets": compare(others, test_others),
        "parlays": compare(((day, p.kind, tuple(sorted(b.fixture_id for b in p.bets)))
                            for day, kept in made.items() for p in kept),
                           ((p["day"], p["kind"], tuple(sorted(b[0] for b in p["bets"]))) for p in test["parlays"]))}
    for name, ours, theirs in (("card bets", cards, test_cards), ("other bets", others, test_others)):
        gap = max(abs(ours[key] - theirs[key]) for key in ours.keys() & theirs.keys())
        print(f"{name}: the chances differ by at most {gap:.6f}")
    for name, result in found.items():
        print(f"{name}: {result['same']} the same, {len(result['missing'])} missing, {len(result['extra'])} extra")
        for kind in ("missing", "extra"):
            for item in result[kind][:args.show]:
                print(f"  {kind} {item}")
    return 0 if not any(r["missing"] or r["extra"] for r in found.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
