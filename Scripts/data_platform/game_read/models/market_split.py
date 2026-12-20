"""New-markets bench (D158, plan 2026-12-18-new-markets-bench task 3): ``market-split.v1``.

Tonight's full-time market goal model (M1, ``market_goals.solve``) from football-data's own market prices before
kickoff (the result, over/under 2.5 and the main Asian handicap, margin removed as the bench does), split by each
league's fitted first-half share as ``half-split`` is. It asks whether the half and team markets are priced the way
the main markets imply. It learns nothing; a match without enough prices gets no opinion (None).
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

from ... import market_goals
from .. import history
from ..half_shares import load
from .half_split import HalfForecast, chance, shares_of, split  # noqa: F401 (chance is this model's too)

VERSION = "market-split.v1"


def targets(pre: history.Prices) -> dict:
    found: dict = {"totals": {}, "handicaps": {}}
    result = history.market_result(pre)
    if result:
        found["1x2"] = list(result)
    over = history.market_over25(pre)
    if over:
        found["totals"][2.5] = over[0]
    handicap = history.market_handicap(pre)
    if handicap and pre.handicap_line is not None:
        found["handicaps"][float(pre.handicap_line)] = handicap[0]
    return found


class MarketSplit:
    name = "market-split"

    def __init__(self, shares: Optional[Mapping[str, Mapping[str, float]]] = None):
        self.shares = shares if shares is not None else load()["competitions"]

    def forecast(self, match: history.Match) -> Optional[HalfForecast]:
        fit = market_goals.solve(targets(match.pre))
        if fit is None:
            return None
        return split(fit["home"], fit["away"], shares_of(self.shares, match.competition))

    def predict(self, matches: Sequence[history.Match]) -> list:
        return [self.forecast(match) for match in matches]

    def learn(self, matches: Sequence[history.Match]) -> None:
        return None
