"""Fixture-level model figures read from a Match Read's canonical results.

The briefing fact pack and the delivery card both describe the same numbers:
projected match totals, the team-goal split and the home/draw/away balance.
They are read here, once, from the persisted canonical market results so the
website never has to recover a figure from editorial prose.  Nothing in this
module runs or changes a model.
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Dict, Mapping, Optional, Sequence


def match_metrics(canonical_results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Return the projected figures carried by a fixture's canonical results.

    Only figures that are present and finite are included; a missing market
    leaves its key absent rather than becoming zero.
    """
    markets = {
        _text(_mapping(result.get("market")).get("group")).lower(): result
        for result in canonical_results
        if isinstance(result, Mapping) and _text(_mapping(result.get("market")).get("group"))
    }
    metrics: Dict[str, Any] = {}

    for group, label in (("goals", "goals"), ("corners", "corners"), ("cards", "cards"), ("sot", "shots_on_target")):
        market_total = (_finite(_goal_figures(markets.get(group, {})).get("total_goals")) if group == "goals"
                        else market_corners(markets.get(group, {})) if group == "corners" else None)
        if market_total is not None:
            metrics[label] = {"projected": _round(market_total), "source": "market"}
            continue
        projection = _mapping(markets.get(group, {}).get("projection"))
        value = _finite(projection.get("value"))
        if value is None:
            continue
        metric: Dict[str, Any] = {"projected": _round(value)}
        season = _finite(projection.get("season_component"))
        recent = _finite(projection.get("recent_component"))
        if season is not None:
            metric["season_baseline"] = _round(season)
        if recent is not None:
            metric["recent_baseline"] = _round(recent)
        metrics[label] = metric

    for group in ("btts", "moneyline"):
        components = _mapping(_mapping(markets.get(group, {}).get("projection")).get("components"))
        if group == "btts":
            figures = _goal_figures(markets.get(group, {}))
            market = [_finite(figures.get(key)) for key in ("home_goals", "away_goals", "btts_yes")]
            if None not in market:
                metrics["team_goals"] = {**{key: _round(value) for key, value in zip(
                    ("home", "away", "both_teams_score_probability"), market)}, "source": "market"}
                continue
            home_goals = _finite(components.get("home_goals"))
            away_goals = _finite(components.get("away_goals"))
            both_score = _finite(components.get("yes_probability"))
            if any(value is not None for value in (home_goals, away_goals, both_score)):
                metrics["team_goals"] = {
                    key: _round(value)
                    for key, value in (
                        ("home", home_goals),
                        ("away", away_goals),
                        ("both_teams_score_probability", both_score),
                    )
                    if value is not None
                }
        else:
            # Under the market anchor (A3.7 stage 3, D21) the decision prices on the market's consensus, so that is
            # the balance published; the projection keeps Spix's own (research reads it there).
            anchored = _mapping(_mapping(_mapping(markets.get(group, {}).get("context")).get("market_anchor")).get("market"))
            market = [_finite(anchored.get(key)) for key in ("home", "draw", "away")]
            if None not in market:
                metrics["result_probabilities"] = {
                    **{key: _round(value) for key, value in zip(("home", "draw", "away"), market)}, "source": "market"}
                continue
            home = _finite(components.get("home_probability"))
            draw = _finite(components.get("draw_probability"))
            away = _finite(components.get("away_probability"))
            if any(value is not None for value in (home, draw, away)):
                metrics["result_probabilities"] = {
                    key: _round(value)
                    for key, value in (("home", home), ("draw", draw), ("away", away))
                    if value is not None
                }
    return metrics


def _goal_figures(result: Mapping[str, Any]) -> Dict[str, Any]:
    """M1's figures, recorded when the goal markets price from it (A3.7 stage 4, D29); empty otherwise.

    The projection keeps Spix's own (research reads it there), so under stage 4 these are the numbers published.
    """
    return _mapping(_mapping(_mapping(result.get("context")).get("market_anchor")).get("goal_figures"))


def _mapping(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _text(value: Any) -> str:
    return str(value or "").strip()


def market_corners(result: Mapping[str, Any]) -> Optional[float]:
    """The corners average the bookmakers' lines imply (D141), as goals take theirs from the market's goal model.

    Under the full market anchor each corners line carries its consensus fair chance of Over (``market_over``, the
    median of the bookmakers' own fair prices, D35). The average is the mean whose count distribution, with the read's
    own spread (its variance over its mean; Poisson when it has none), comes closest to those chances. Half lines
    only, as the anchor keeps them. None without such a line: the read then shows Spix's own statistical number.
    """
    anchor = _mapping(_mapping(_mapping(result).get("context")).get("market_anchor"))
    lines = []
    for point, entry in _mapping(anchor.get("lines")).items():
        line, over = _finite(point), _finite(_mapping(entry).get("market_over"))
        if line is not None and over is not None and 0 < over < 1 and line % 1 == 0.5:
            lines.append((line, over))
    if not lines:
        return None
    projection = _mapping(_mapping(result).get("projection"))
    value, variance = _finite(projection.get("value")), _finite(projection.get("variance"))
    spread = variance / value if value and variance and variance > value else 1.0
    return _fit_mean(tuple(sorted(lines)), spread)


@lru_cache(maxsize=4096)
def _fit_mean(lines: tuple, spread: float) -> float:
    """``market_corners``' fit, kept per set of lines: a served card asks for it up to three times, and every board
    refresh serves each read again (about 4 ms a fit)."""
    def error(mean: float) -> float:
        return sum((_over(mean, line, mean * spread) - over) ** 2 for line, over in lines)

    best = min((0.5 + step * 0.25 for step in range(160)), key=error)  # 0.5 to 40.25 corners
    low, high = max(0.25, best - 0.25), best + 0.25
    for _ in range(40):
        left, right = low + (high - low) / 3, high - (high - low) / 3
        low, high = (low, right) if error(left) <= error(right) else (left, high)
    return round((low + high) / 2, 2)


def _over(mean: float, line: float, variance: float) -> float:
    """P(count > line) for a negative binomial with this mean and variance, Poisson when it is not over-dispersed."""
    top = math.floor(line)
    if variance > mean:
        r, p = mean * mean / (variance - mean), mean / variance
        terms = (math.lgamma(k + r) - math.lgamma(r) - math.lgamma(k + 1) + r * math.log(p) + k * math.log(1 - p)
                 for k in range(top + 1))
    else:
        terms = (-mean + k * math.log(mean) - math.lgamma(k + 1) for k in range(top + 1))
    return 1.0 - sum(math.exp(term) for term in terms)


def _finite(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _round(value: float) -> float:
    return round(value, 4)
