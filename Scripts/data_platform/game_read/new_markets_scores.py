"""New-markets bench (D158, plan 2026-12-18-new-markets-bench task 4): scoring and the report.

Each bet (``new_markets_data.Bet``) is one option of one match with the market's own chance and its result. A model
is a function giving its chance for a bet, or None where it has no opinion; it is judged only on the bets it prices,
and the market on exactly those bets. Per market:

- log loss: the model's minus the market's, in % of the market's, with the 95% interval from resampling whole weeks
  (``scores._summary``, as the bench's other scores); each option is scored on its own (won or lost);
- verdict, D77's pass mark: "beats the market" when the estimate is at most −0.5% and the interval's top stays below
  zero; "no better" otherwise; None, with the count, under ``scores.MIN_VALUE_PICKS`` bets;
- Most likely: per match, the option the model thinks likeliest at 50% or more with a typical price of at least 1.30
  (the card's floors), its hit rate against the average chance the model said;
- value: one unit on every bet where the model's chance × the typical price is at least 1.02, the return per unit.

2026 is in the bench's guarded blocks, so a model version is scored on it once (``already_run``).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence

from .. import recommendations
from . import scores
from .new_markets_data import Bet

BLOCK = "new-markets-2026"
VALUE_AT = 1.02
EPS = 1e-12
Chance = Callable[[Bet], Optional[float]]


class _Day(NamedTuple):  # what scores._summary reads of a match: its day and league
    day: date
    competition: str


def _loss(p: float, won: bool) -> float:
    p = min(max(p, EPS), 1 - EPS)
    return -math.log(p if won else 1 - p)


def log_loss(found: Iterable[Bet], chance_of: Chance) -> float:
    losses = [_loss(chance_of(b), b.result == "won") for b in found]
    return sum(losses) / len(losses)


def _most_likely(found: Sequence[Bet], chance_of: Chance) -> dict:
    by_match: Dict[tuple, List[Bet]] = defaultdict(list)
    for b in found:
        by_match[(b.match_id, b.market)].append(b)
    picks = []
    for options in by_match.values():
        eligible = [b for b in options if chance_of(b) >= recommendations.MIN_CHANCE
                    and b.typical_price >= recommendations.MIN_PRICE]
        if eligible:
            picks.append(max(eligible, key=lambda b: (chance_of(b), b.typical_price)))
    return {"picks": len(picks), "hit": sum(b.result == "won" for b in picks) / len(picks) if picks else None,
            "said": sum(chance_of(b) for b in picks) / len(picks) if picks else None}


def _value(found: Sequence[Bet], chance_of: Chance) -> dict:
    staked = [b for b in found if chance_of(b) * b.typical_price >= VALUE_AT]
    back = sum((b.typical_price - 1) if b.result == "won" else -1 for b in staked)
    return {"bets": len(staked), "return": back / len(staked) if staked else None}


def score(found: Iterable[Bet], chance_of: Chance) -> Dict[str, Dict[str, Any]]:
    by_market: Dict[str, List[Bet]] = defaultdict(list)
    for b in found:
        if chance_of(b) is not None:
            by_market[b.market].append(b)
    out = {}
    for market, judged in sorted(by_market.items()):
        rows = [(_Day(date.fromisoformat(b.date), b.competition),
                 (_loss(chance_of(b), b.result == "won"), _loss(b.chance, b.result == "won"))) for b in judged]
        summary = scores._summary(rows, lambda t: 100 * scores._ratio(t[0] - t[1], t[1]))
        verdict = None
        if len(judged) >= scores.MIN_VALUE_PICKS:
            beats = summary["estimate"] is not None and summary["high"] is not None \
                and summary["estimate"] <= scores.GATE_GAIN and summary["high"] < 0
            verdict = "beats the market" if beats else "no better"
        out[market] = {"bets": len(judged), "log_loss": summary, "verdict": verdict,
                       "most_likely": _most_likely(judged, chance_of), "value": _value(judged, chance_of)}
    return out


def zero_line(found: Mapping[str, Mapping[str, Any]]) -> dict:
    """The market scored against itself must come out at zero on every market, or the bench is wrong."""
    checks = {market: f["log_loss"]["estimate"] for market, f in found.items()}
    return {"passed": bool(checks) and all(v is not None and abs(v) < 1e-9 for v in checks.values()),
            "checks": checks}


def already_run(ledger: Path, versions: Sequence[str]) -> List[str]:
    """The model versions (the zero line aside) already scored on 2026 in the bench's ledger."""
    if not Path(ledger).exists():
        return []
    seen = set()
    for line in Path(ledger).read_text().splitlines():
        entry = json.loads(line) if line.strip() else {}
        if entry.get("block") == BLOCK:
            seen.update(entry.get("models") or [])
    return [v for v in versions if v != "market" and v in seen]


def _pct(value) -> str:
    return "–" if value is None else f"{value:+.2f}%"


def report(summary: Mapping[str, Any]) -> str:
    run = summary["run"]
    lines = ["# New-markets bench: 2026", "",
             f"Run {run['time']} on {run['commit'][:7]}: {run['bets']:,} bets on {run['matches']:,} matches; models "
             f"{', '.join(run['models'])}. Log loss is the model's minus the market's, in % of the market's (below zero "
             "is better), with the 95% interval over resampled weeks. A model beats the market on a market at −0.5% "
             f"or better with the whole interval below zero; under {scores.MIN_VALUE_PICKS} bets there is no verdict.",
             "", "Cards (total, handicap, home and away): graded on football-data's counts (a yellow 1, a red 2), "
             "which differ from the price table's grade on about 7% of total cards bets (not measured for the "
             "handicap and team cards), so read the cards rows apart.", ""]
    models = [m for m in summary["models"] if m != "market"]
    for name in models:
        lines += [f"## {name}", "", "| Market | Bets | Log loss vs market | Interval | Verdict | Most likely: picks, "
                  "came in, said | Value bets, return |", "|---|---|---|---|---|---|---|"]
        for market, f in summary["models"][name].items():
            ll, ml, value = f["log_loss"], f["most_likely"], f["value"]
            hit = "–" if ml["hit"] is None else f"{ml['picks']}, {ml['hit']:.1%}, {ml['said']:.1%}"
            back = "–" if value["return"] is None else f"{value['bets']}, {value['return']:+.3f}"
            lines.append(f"| {market} | {f['bets']} | {_pct(ll['estimate'])} | [{_pct(ll['low'])}, {_pct(ll['high'])}] "
                         f"| {f['verdict'] or 'too few bets'} | {hit} | {back} |")
        lines.append("")
    lines += ["## Opportunities", "", "Each market's closest model to the market (lowest log loss against it).", "",
              "| Market | Model | Log loss vs market | Verdict |", "|---|---|---|---|"]
    for market in sorted({m for name in models for m in summary["models"][name]}):
        found = [(summary["models"][name][market], name) for name in models if market in summary["models"][name]]
        best, name = min(found, key=lambda f: (f[0]["log_loss"]["estimate"] is None, f[0]["log_loss"]["estimate"] or 0))
        lines.append(f"| {market} | {name} | {_pct(best['log_loss']['estimate'])} | {best['verdict'] or 'too few bets'} |")
    return "\n".join(lines)
