"""The mixed parlays' report for the owner (tracker D171): what was recorded, against the bars the design set before the
first day.

- Card bets won at least 3 points more often than the market chance, from 200 settled bets.
- The referee was named in time for at least 80% of the matches with card odds.
- About three hours later at least 75% of the parlays still met break-even at typical odds (those the archive saw again).

No bar has a verdict before eight weeks have passed and 200 card bets are settled: reading them weekly and stopping on
a good week would make them worthless. The figures are printed meanwhile.

Each version is read apart, from its own first day (D179): ``parlays.v2`` is what the site shows, ``parlays.v1`` is recorded
beside it on the same days to compare with.

Returns are shown and do not decide: eight weeks of parlays cannot prove or disprove a 5% return. Reads
``Index/mixed_parlays.sqlite3`` only.

    python -m Scripts.ops.mixed_parlays_report
"""
from __future__ import annotations

import argparse
import random
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from Scripts.data_platform.services import mixed_parlays as rules
from Scripts.data_platform.services.mixed_parlays_store import DEFAULT_PATH, RULES

CARD_BAR, CARD_BETS = 0.03, 200
REFEREE_BAR, LATER_BAR = 0.80, 0.75
NAMES = {"mixed_double": "Mixed doubles", "mixed_treble": "Mixed trebles"}
WEEKS = 8
DRAWS, DAYS_FOR_A_RANGE = 2000, 10


def _bar(value: Optional[float], bar: float, count: int, ready: bool) -> Dict[str, Any]:
    verdict = "too early" if not ready or value is None else "pass" if round(value, 6) >= bar else "fail"
    return {"value": value, "bar": bar, "count": count, "verdict": verdict}


def _return(rows: Sequence[Tuple[str, float]]) -> Dict[str, Any]:
    """The return on one stake each and its 95% range, days drawn whole: a day's parlays can share a match. No range
    from under ``DAYS_FOR_A_RANGE`` days."""
    days: Dict[str, List[float]] = defaultdict(list)
    for day, back in rows:
        days[day].append(back - 1)
    found = {"settled": len(rows), "return": sum(back - 1 for _, back in rows) / len(rows), "low": None, "high": None}
    if len(days) < DAYS_FOR_A_RANGE:
        return found
    groups, draw = list(days.values()), random.Random(171)
    drawn = sorted(sum(map(sum, picked)) / sum(map(len, picked))
                   for picked in (draw.choices(groups, k=len(groups)) for _ in range(DRAWS)))
    return {**found, "low": drawn[int(0.025 * DRAWS)], "high": drawn[int(0.975 * DRAWS)]}


def summary(path: Path = DEFAULT_PATH, *, version: str = rules.VERSION, today: Optional[date] = None) -> Dict[str, Any]:
    if not Path(path).exists():
        return {"days": 0}
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)) as db:
        states = dict(db.execute("SELECT status, COUNT(*) FROM days WHERE version = ? GROUP BY status", (version,)))
        first, = db.execute("SELECT MIN(day) FROM days WHERE version = ?", (version,)).fetchone()
        offered, named = db.execute("SELECT COALESCE(SUM(with_card_odds), 0), COALESCE(SUM(referees_named), 0) FROM days "
                                    "WHERE version = ?", (version,)).fetchone()
        bets = db.execute("SELECT pool, day, market_chance, chance, typical, result = 'won' FROM bets "
                          "WHERE version = ? AND result IN ('won', 'lost')", (version,)).fetchall()
        parlays = db.execute("SELECT kind, day, chance, status, settled_odds FROM parlays WHERE version = ?",
                             (version,)).fetchall()
        later = db.execute("SELECT o.typical * p.chance, o.measured FROM later_odds o JOIN parlays p ON p.id = o.parlay_id "
                           "WHERE p.version = ? AND o.moment = 'three_hours'", (version,)).fetchall()
    if not states:
        return {"days": 0}
    pools = {}
    for pool in ("card", "other"):
        rows = [row for row in bets if row[0] == pool]
        if rows:
            share = {name: sum(row[at] for row in rows) / len(rows) for name, at in
                     (("market", 2), ("expected", 3), ("won", 5))}
            pools[pool] = {**share, **_return([(day, typical * won) for _, day, _, _, typical, won in rows])}
    kinds = {}
    for kind, *_ in rules.KINDS:
        rows = [row for row in parlays if row[0] == kind]
        settled = [row for row in rows if row[3] in ("won", "lost")]
        if settled:
            kinds[kind] = {"made": len(rows), "won": sum(row[3] == "won" for row in settled),
                           "expected": sum(row[2] for row in settled) / len(settled),
                           **_return([(row[1], row[4]) for row in settled])}
    card = pools.get("card")
    seen = [value for value, measured in later if measured]
    held = sum(1 for value in seen if value is not None and round(value, 9) >= 1)
    passed = ((today or datetime.now(rules.ZONE).date()) - date.fromisoformat(first)).days
    settled = card["settled"] if card else 0
    ready = passed >= WEEKS * 7 and settled >= CARD_BETS
    return {"version": version, "days": sum(states.values()), "states": states, "missed": states.get("missed", 0), "since": first,
            "no_record": max(0, passed - sum(states.values())), "unseen": len(later) - len(seen), "pools": pools,
            "kinds": kinds, "bars": {
                "card_bets": _bar(card and card["won"] - card["market"], CARD_BAR, settled, ready),
                "referees": _bar(named / offered if offered else None, REFEREE_BAR, offered, ready),
                "later_odds": _bar(held / len(seen) if seen else None, LATER_BAR, len(seen), ready)}}


def text(found: Dict[str, Any]) -> str:
    if not found["days"]:
        return "No days recorded yet."
    bars = found["bars"]

    def line(name, words, points=False):
        bar = bars[name]
        shown = "none yet" if bar["value"] is None else f"{bar['value'] * 100:+.1f} points" if points \
            else f"{bar['value']:.0%}"
        return f"  {words}: {shown} on {bar['count']} -> {bar['verdict']}"

    def back(row):
        spread = "" if row["low"] is None else f" [{row['low']:+.1%}, {row['high']:+.1%}]"
        return f"return {row['return']:+.1%}{spread}"
    states = ", ".join(f"{count} {state}" for state, count in sorted(found["states"].items()))
    lines = [f"Mixed parlays, {found['version']}, since {found['since']}: {found['days']} days ({states}), "
             f"{found['no_record']} days with no record",
             f"The bars (verdicts after {WEEKS} weeks and {CARD_BETS} card bets)",
             line("card_bets", "Card bets won above the market chance (bar +3.0 points)", True),
             line("referees", "Referee named in time, matches with card odds (bar 80%)"),
             line("later_odds", "Parlays still at break-even three hours later (bar 75%)")
             + f" ({found['unseen']} not seen again)", "The bets"]
    for pool, words in (("card", "Card bets"), ("other", "Other bets")):
        if pool in found["pools"]:
            p = found["pools"][pool]
            lines.append(f"  {words}: {p['settled']} settled, {p['won']:.1%} won (market {p['market']:.1%}, expected "
                         f"{p['expected']:.1%}), {back(p)}")
    lines.append("The parlays (shown, not decisive)")
    for kind, words in NAMES.items():
        if kind in found["kinds"]:
            k = found["kinds"][kind]
            lines.append(f"  {words}: {k['made']} made, {k['won']} of {k['settled']} won (expected {k['expected']:.1%}), "
                         f"{back(k)}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--file", type=Path, default=DEFAULT_PATH)
    path = parser.parse_args(argv).file
    found = [each for version in RULES if (each := summary(path, version=version.VERSION))["days"]]
    print("\n\n".join(map(text, found)) if found else text({"days": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
