"""Priced like this (tracker D156, design ``docs/superpowers/specs/2026-12-16-spix-picks-design.md`` section 5).

A past match's chance for a pick, so the pick's groups can be the matches where the same bet was priced like tonight:
goal bets from the match's goal means (the market's goal model, M1, fitted to its 1X2, over/under 2.5 and main
handicap), corners from the median of each bookmaker's fair chance at that exact line. Pure: prices and means come in
as plain values, and nothing here changes a pick.
"""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.stats import poisson

from . import fair_prices, market_goals, recommendations

MAX_FIT_ERROR = 0.005  # the fit's squared error; the engine has no cut-off of its own (builder's call, D156)
CLAMP = 0.001
_RAG_INGEST = Path(__file__).resolve().parents[1] / "rag_ingest"


def _line_selection():
    """The engine's margin removal, imported the way the Match Read worker loads it (as ``m1_gate`` does)."""
    if str(_RAG_INGEST) not in sys.path:
        sys.path.insert(0, str(_RAG_INGEST))
    from core import line_selection
    return line_selection


@lru_cache(maxsize=None)
def _wins_mask(market: str, side: str, line) -> np.ndarray:
    goals = range(market_goals.MAX_GOALS + 1)
    option = {"market": market, "side": side, "line": line}
    return np.array([[recommendations.wins(option, h, a) for a in goals] for h in goals], dtype=float)


@lru_cache(maxsize=200_000)
def _grid(home_mean: float, away_mean: float) -> np.ndarray:
    goals = np.arange(market_goals.MAX_GOALS + 1)
    grid = np.outer(poisson.pmf(goals, home_mean), poisson.pmf(goals, away_mean))
    return grid / grid.sum()


def goal_chance(bet: Mapping[str, Any], home_mean: float, away_mean: float) -> float:
    """The chance a goal-market ``bet`` (``market``, ``side``, ``line``) wins with these goal means."""
    mask = _wins_mask(bet["market"], bet["side"], bet.get("line"))
    return float((_grid(float(home_mean), float(away_mean)) * mask).sum())


def stand_in_means(row: Mapping[str, Any], view: str) -> tuple:
    """(home stand-in, away stand-in) goal means of a past match for a group view, by ``pick_evidence.roles``'s rule:
    in the home team's group that team plays tonight's home side, in the away team's group tonight's away side."""
    home, away = row["home_mean"], row["away_mean"]
    if view == "league":
        return home, away
    group_team_was_home = row["venue"] == "H"
    if view == "home":
        return (home, away) if group_team_was_home else (away, home)
    return (away, home) if group_team_was_home else (home, away)


def corners_over_chance(books: Sequence[Mapping[str, Any]], line: float) -> Optional[float]:
    """The median across bookmakers of each one's fair over chance at exactly ``line``; None under ``MIN_BOOKS``.
    ``books`` are ``fixture_prices.book_prices`` dicts, lines keyed as text (``"8.5"``)."""
    two_way = _line_selection()._two_way_fair
    chances = []
    for book in books or []:
        for key, pair in ((book or {}).get("corners") or {}).items():
            try:
                same = math.isclose(float(key), line)
            except ValueError:
                continue
            if same and pair.get("over", 0) > 1 and pair.get("under", 0) > 1:
                chances.append(two_way(pair["over"], pair["under"])[0])
    return statistics.median(chances) if len(chances) >= fair_prices.MIN_BOOKS else None


def corners_chance(bet: Mapping[str, Any], over_chances: Mapping[float, float]) -> Optional[float]:
    """A corners bet's chance from a match's ``{line: over chance}``; None when that line was not priced."""
    line = float(bet["line"])
    over = next((p for key, p in (over_chances or {}).items() if math.isclose(float(key), line)), None)
    if over is None:
        return None
    return over if bet["side"] == "over" else 1 - over


def fit_targets(one_x_two: Sequence[float], over_under: Optional[Sequence[float]],
                handicap: Optional[tuple]) -> dict:
    """``market_goals.solve`` targets from one set of average prices: the 1X2, the over/under 2.5 pair and
    ``(home_line, home_price, away_price)`` for the handicap, each without its margin as the engine removes it."""
    selection = _line_selection()
    out: dict = {"totals": {}, "handicaps": {}}
    if one_x_two and all(p and p > 1 for p in one_x_two):
        fair = selection._three_way_fair(list(one_x_two))
        if fair:
            out["1x2"] = list(fair)
    if over_under and all(p and p > 1 for p in over_under):
        out["totals"][2.5] = selection._two_way_fair(*over_under)[0]
    if handicap and handicap[0] is not None and all(p and p > 1 for p in handicap[1:]):
        out["handicaps"][float(handicap[0])] = selection._two_way_fair(handicap[1], handicap[2])[0]
    return out


def fit(targets: Mapping[str, Any]) -> Optional[dict]:
    """The market's goal means for one match, or None when they can't be found or reproduce the prices badly."""
    try:
        found = market_goals.solve(targets)
    except (ValueError, FloatingPointError):
        return None
    if found is None or not math.isfinite(found["error"]) or found["error"] > MAX_FIT_ERROR:
        return None
    return found


def _logit(p: float) -> float:
    p = min(max(p, CLAMP), 1 - CLAMP)
    return math.log(p / (1 - p))


def logit_distance(p: float, q: float) -> float:
    """How far apart two chances are on the log-odds scale, both kept inside [0.001, 0.999]."""
    return abs(_logit(p) - _logit(q))
