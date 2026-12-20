"""New-markets bench (D158, plan 2026-12-18-new-markets-bench task 3): ``half-split.v1``.

Dixon–Coles full-time goal means from the bench's ratings (results only), split by each league's fitted first-half
share (``half_shares.json``, home and away apart), each team's goals in each half an independent Poisson. Prices the
goal markets of the new list; ``chance`` returns None for any other market.

A forecast is the four half means, not a fixed dict of options: each match is priced on its own lines, so
``chance(forecast, market, side, line)`` answers whatever line the market offered. ``market_split`` uses the same.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

import numpy as np
from scipy.stats import poisson

from ..half_shares import load
from .dixon_coles import PRIOR, DixonColes

VERSION = "half-split.v1"
MAX_GOALS = 15
DEFAULT_SHARE = 0.45  # a league the shares file does not hold (all ten hold 0.43–0.46)
GOAL_MARKETS = frozenset({"home_goals", "away_goals", "h1_goals", "h2_goals", "h1_home_goals", "h1_away_goals",
                          "h2_home_goals", "h2_away_goals", "highest_half", "h1_moneyline", "h2_moneyline",
                          "double_chance", "h1_spreads", "h1_btts", "h2_btts"})


@dataclass(frozen=True)
class HalfForecast:
    h1: Tuple[float, float]  # (home, away) goal means before half time
    h2: Tuple[float, float]


def shares_of(shares: Mapping[str, Mapping[str, float]], competition: str) -> Tuple[float, float]:
    found = shares.get(competition) or {}
    return (found.get("h1_share_home") or DEFAULT_SHARE, found.get("h1_share_away") or DEFAULT_SHARE)


def split(home: float, away: float, share: Tuple[float, float]) -> HalfForecast:
    return HalfForecast(h1=(home * share[0], away * share[1]), h2=(home * (1 - share[0]), away * (1 - share[1])))


def _pmf(mean: float) -> np.ndarray:
    found = poisson.pmf(np.arange(MAX_GOALS + 1), mean)
    return found / found.sum()


def _half(line) -> bool:
    return line is not None and abs(abs(float(line)) % 1 - 0.5) < 1e-9


def _over(pmf: np.ndarray, side: str, line) -> Optional[float]:
    if not _half(line):
        return None
    over = float(pmf[np.arange(len(pmf)) > line].sum())
    return over if side == "over" else 1 - over if side == "under" else None


def _three(home: np.ndarray, away: np.ndarray) -> Tuple[float, float, float]:
    """P(home > away), P(equal), P(away > home) for two independent counts."""
    m = np.outer(home, away)
    return float(np.tril(m, -1).sum()), float(np.trace(m)), float(np.triu(m, 1).sum())


def _difference(home: np.ndarray, away: np.ndarray) -> dict:
    m = np.outer(home, away)
    i, j = np.indices(m.shape)
    return {d: float(m[(i - j) == d].sum()) for d in range(-(len(away) - 1), len(home))}


def handicap(home: np.ndarray, away: np.ndarray, side: str, line) -> Optional[float]:
    """The side's own line: home wins when (home - away) + line > 0, away when (away - home) + line > 0."""
    if not _half(line):
        return None
    diffs = _difference(home, away)
    return sum(p for d, p in diffs.items() if (d > -line if side == "home" else d < line))


def chance(forecast: Optional[HalfForecast], market: str, side: str, line) -> Optional[float]:
    if forecast is None or market not in GOAL_MARKETS:
        return None
    (h1h, h1a), (h2h, h2a) = forecast.h1, forecast.h2
    single = {"home_goals": h1h + h2h, "away_goals": h1a + h2a, "h1_goals": h1h + h1a, "h2_goals": h2h + h2a,
              "h1_home_goals": h1h, "h1_away_goals": h1a, "h2_home_goals": h2h, "h2_away_goals": h2a}
    if market in single:
        return _over(_pmf(single[market]), side, line)
    if market == "highest_half":
        first, equal, second = _three(_pmf(h1h + h1a), _pmf(h2h + h2a))
        return {"first": first, "second": second, "equal": equal}.get(side)
    if market in ("h1_moneyline", "h2_moneyline"):
        home, away = (h1h, h1a) if market == "h1_moneyline" else (h2h, h2a)
        won, draw, lost = _three(_pmf(home), _pmf(away))
        return {"home": won, "draw": draw, "away": lost}.get(side)
    if market == "double_chance":
        won, draw, lost = _three(_pmf(h1h + h2h), _pmf(h1a + h2a))
        return {"home_draw": won + draw, "home_away": won + lost, "draw_away": draw + lost}.get(side)
    if market == "h1_spreads":
        return handicap(_pmf(h1h), _pmf(h1a), side, line)
    home, away = (h1h, h1a) if market == "h1_btts" else (h2h, h2a)
    yes = (1 - float(np.exp(-home))) * (1 - float(np.exp(-away)))
    return yes if side == "yes" else 1 - yes if side == "no" else None


class HalfSplit(DixonColes):
    name = "half-split"

    def __init__(self, shares: Optional[Mapping[str, Mapping[str, float]]] = None, **kwargs):
        super().__init__(**kwargs)
        self.shares = shares if shares is not None else load()["competitions"]

    def means(self, match) -> Tuple[float, float]:
        """The full-time goal means the ratings give, from what they knew before the match's day."""
        if self.fitted is None:
            return PRIOR
        return tuple(self.fitted.means_for(match.competition, match.home, match.away, self.is_new(match, match.home),
                                           self.is_new(match, match.away), *self.features(match)))

    def _forecast(self, match) -> HalfForecast:
        return split(*self.means(match), shares_of(self.shares, match.competition))
