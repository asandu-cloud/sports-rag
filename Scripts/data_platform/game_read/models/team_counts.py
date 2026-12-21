"""New-markets bench (D158, plan 2026-12-18-new-markets-bench task 3): ``team-counts.v1``.

Each team's corners (and cards, on Spix's count: a yellow 1, a red 2) for and against, as running averages that
weigh recent matches more, scaled against the league's own home and away averages: tonight's home mean is the
league's home average × the home side's attack × the away side's defence. Each team's count is a negative binomial
with its league's fitted extra spread (``half_shares.json``); the two teams are independent. Prices the corners and
cards markets of the new list; ``chance`` returns None for any other market.

``counts`` holds each bench match's corners and cards by match id, read from the bench's file (``counts_from``);
the model learns a match's counts only on its day, after predicting it.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import nbinom, poisson

from .. import history
from ..half_shares import load
from .half_split import _half, _over, handicap

VERSION = "team-counts.v1"
STATS = ("corners", "cards")
TEAM_DECAY = 0.5 ** (1 / 10)  # a team's matches: weight halves every 10 matches
LEAGUE_DECAY = 0.5 ** (1 / 190)  # the league's averages: about half a season
PRIOR_MATCHES = 5.0  # a team's rate starts at the league's and leans on it until it has a few matches
MAX_COUNT = 40
MARKETS = frozenset({"home_corners", "away_corners", "corners_spreads", "cards", "cards_spreads", "home_cards",
                     "away_cards"})  # the card handicap and team cards joined on 21 Dec


@dataclass(frozen=True)
class CountForecast:
    corners: Optional[Tuple[float, float]]  # (home, away) means
    cards: Optional[Tuple[float, float]]
    corners_alpha: float
    cards_alpha: float


def counts_from(path: Path = history.BENCH_DB) -> Dict[int, Dict[str, Tuple[int, int]]]:
    with closing(history.connect(path)) as conn:
        rows = conn.execute("SELECT id, hc, ac, hy, ay, hr, ar FROM matches").fetchall()
    out: Dict[int, Dict[str, Tuple[int, int]]] = {}
    for match_id, hc, ac, hy, ay, hr, ar in rows:
        found = {}
        if hc is not None and ac is not None:
            found["corners"] = (hc, ac)
        if None not in (hy, ay, hr, ar):
            found["cards"] = (hy + 2 * hr, ay + 2 * ar)
        if found:
            out[match_id] = found
    return out


def _pmf(mean: float, alpha: float) -> np.ndarray:
    goals = np.arange(MAX_COUNT + 1)
    if alpha <= 0:
        found = poisson.pmf(goals, mean)
    else:
        size = 1 / alpha
        found = nbinom.pmf(goals, size, size / (size + mean))
    return found / found.sum()


def chance(forecast: Optional[CountForecast], market: str, side: str, line) -> Optional[float]:
    if forecast is None or market not in MARKETS:
        return None
    stat = "cards" if market.startswith("cards") or market.endswith("_cards") else "corners"
    means = getattr(forecast, stat)
    if means is None:
        return None
    alpha = getattr(forecast, f"{stat}_alpha")
    home, away = _pmf(means[0], alpha), _pmf(means[1], alpha)
    if market in ("home_corners", "home_cards"):
        return _over(home, side, line)
    if market in ("away_corners", "away_cards"):
        return _over(away, side, line)
    if market in ("corners_spreads", "cards_spreads"):
        return handicap(home, away, side, line)
    if not _half(line):
        return None
    total = np.convolve(home, away)
    return _over(total, side, line)


class TeamCounts:
    name = "team-counts"

    def __init__(self, counts: Mapping[int, Mapping[str, Tuple[int, int]]],
                 shares: Optional[Mapping[str, Mapping[str, float]]] = None):
        self.counts = counts
        self.shares = shares if shares is not None else load()["competitions"]
        self._team: Dict[tuple, list] = defaultdict(lambda: [0.0, 0.0, 0.0])  # (stat, team) -> for, against, weight
        self._league: Dict[tuple, list] = defaultdict(lambda: [0.0, 0.0, 0.0])  # (stat, league) -> home, away, weight

    def _means(self, stat: str, match: history.Match) -> Optional[Tuple[float, float]]:
        home_sum, away_sum, weight = self._league[(stat, match.competition)]
        if weight <= 0:
            return None
        home_avg, away_avg = home_sum / weight, away_sum / weight
        average = (home_avg + away_avg) / 2
        if average <= 0:
            return None

        def rate(team: str, slot: int) -> float:
            found = self._team[(stat, team)]
            return (found[slot] + PRIOR_MATCHES * average) / (found[2] + PRIOR_MATCHES) / average

        return (home_avg * rate(match.home, 0) * rate(match.away, 1),
                away_avg * rate(match.away, 0) * rate(match.home, 1))

    def forecast(self, match: history.Match) -> CountForecast:
        spread = self.shares.get(match.competition) or {}
        return CountForecast(corners=self._means("corners", match), cards=self._means("cards", match),
                             corners_alpha=float(spread.get("corners_alpha") or 0.0),
                             cards_alpha=float(spread.get("cards_alpha") or 0.0))

    def predict(self, matches: Sequence[history.Match]) -> list:
        return [self.forecast(match) for match in matches]

    def learn(self, matches: Sequence[history.Match]) -> None:
        for match in matches:
            for stat, (home, away) in (self.counts.get(match.id) or {}).items():
                league = self._league[(stat, match.competition)]
                league[:] = [league[0] * LEAGUE_DECAY + home, league[1] * LEAGUE_DECAY + away,
                             league[2] * LEAGUE_DECAY + 1]
                for team, scored, conceded in ((match.home, home, away), (match.away, away, home)):
                    found = self._team[(stat, team)]
                    found[:] = [found[0] * TEAM_DECAY + scored, found[1] * TEAM_DECAY + conceded,
                                found[2] * TEAM_DECAY + 1]
