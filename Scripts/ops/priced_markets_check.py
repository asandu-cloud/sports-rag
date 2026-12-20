"""Priced like this for the new markets: the check (D158, plan 2026-12-18-priced-like-this-new-markets task 4).

For each finished match in the window and each new market, the stand-in Most likely pick is the card's suggestion
rule on that match's own chances (the likeliest option at 50% or more with a fair price of at least 1.30). It gets
its groups from the past-chances file as a card would (``priced_groups``, only matches before it), and each verdict
reports how often its picks came in against the chance said. A report, not a gate: the owner decides whether the
groups are shown (as D156). Reads only ``Index/priced_markets.sqlite3``; no database, no requests.

    python -m Scripts.ops.priced_markets_check [--start 2026-10-01] [--end 2026-12-31] [--out Research/<folder>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from Scripts.data_platform import new_markets, pick_evidence, priced_groups, recommendations
from Scripts.data_platform.services import priced_markets_store
from Scripts.ops.owner_dashboard.report import MARKETS as NAMES

START, END = "2026-10-01", "2026-12-31"


def _suggestion(options: List[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    eligible = [o for o in options if o["chance"] >= recommendations.MIN_CHANCE
                and 1 / o["chance"] >= recommendations.MIN_PRICE]
    return max(eligible, key=lambda o: (o["chance"], -o["fixture_id"])) if eligible else None


def run(path: Path, *, start: str = START, end: str = END) -> Dict[str, Dict[str, Any]]:
    """``{market: {picks, with_groups, verdicts: {verdict: {picks, won, expected}}}}`` over ``start``..``end``."""
    since = priced_markets_store.since(path)
    chances = {market: priced_markets_store.read(path, market) for market in new_markets.MARKETS}
    out: Dict[str, Dict[str, Any]] = {}
    for market in new_markets.MARKETS:
        by_match: Dict[int, List[dict]] = {}
        for row in chances[market]:
            if start <= row["date"] <= end and row["competition"] in pick_evidence.DOMESTIC:  # as a card
                by_match.setdefault(row["fixture_id"], []).append(row)
        found: Dict[str, Any] = {"picks": 0, "with_groups": 0, "verdicts": {}}
        for rows in by_match.values():
            pick = _suggestion([r for r in rows if r["result"] in ("won", "lost")])
            if pick is None:
                continue
            found["picks"] += 1
            evidence = priced_groups._new_pick_evidence(
                pick, chances, pick["competition"], (pick["home_id"], pick["away_id"]), (pick["home"], pick["away"]),
                pick["date"], since, priced_groups.ALPHA)
            if evidence is None:
                continue
            found["with_groups"] += 1
            tally = found["verdicts"].setdefault(evidence["verdict"], {"picks": 0, "won": 0, "expected": 0.0})
            tally["picks"] += 1
            tally["won"] += pick["result"] == "won"
            tally["expected"] += pick["chance"]
        for tally in found["verdicts"].values():
            tally["expected"] = round(tally["expected"], 1)
        out[market] = found
    return out


def _picks(n: int) -> str:
    return f"{n} pick" if n == 1 else f"{n} picks"


def report(found: Mapping[str, Mapping[str, Any]], *, start: str = START, end: str = END) -> str:
    lines = [f"# Priced like this for the new markets, {start} to {end}", "",
             "Each market's stand-in Most likely pick per match, with its groups from the matches before it. "
             "For each verdict: how many picks, how many came in, and how many their chances said.", ""]
    for market, found in found.items():
        lines.append(f"## {NAMES.get(market, market)}")
        if not found["picks"]:
            lines += ["No pick in the window.", ""]
            continue
        lines.append(f"{_picks(found['picks'])}, {found['with_groups']} with groups.")
        for verdict in priced_groups.VERDICTS:
            tally = found["verdicts"].get(verdict)
            if tally:
                lines.append(f"- {verdict} {_picks(tally['picks'])}: {tally['won']} came in, "
                             f"their chances said {tally['expected']}.")
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--file", type=Path, default=priced_markets_store.DEFAULT_PATH)
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=END)
    parser.add_argument("--out", type=Path, help="A folder for report.md; printed when left out")
    args = parser.parse_args(argv)
    if not args.file.exists():
        print(f"No past-chances file at {args.file}; run `python -m Scripts.data_platform priced-markets` first.")
        return 1
    text = report(run(args.file, start=args.start, end=args.end), start=args.start, end=args.end)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.md").write_text(text + "\n")
        print(f"Written to {args.out / 'report.md'}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
