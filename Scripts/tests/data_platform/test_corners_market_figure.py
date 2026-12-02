"""D141: the corners figure comes from the bookmakers' lines, as goals do; the stats number only without them."""
from __future__ import annotations

import math

import pytest


def _over(mean, line, variance=None):
    k = math.floor(line)
    if variance is not None and variance > mean:
        r, p = mean * mean / (variance - mean), mean / variance
        pmf = [math.exp(math.lgamma(i + r) - math.lgamma(r) - math.lgamma(i + 1) + r * math.log(p)
                        + i * math.log(1 - p)) for i in range(k + 1)]
    else:
        pmf = [math.exp(-mean + i * math.log(mean) - math.lgamma(i + 1)) for i in range(k + 1)]
    return 1 - sum(pmf)


def corners(lines=None, value=8.6, variance=None):
    result = {"market": {"group": "corners"}, "projection": {"value": value, "variance": variance},
              "context": {}}
    if lines is not None:
        result["context"]["market_anchor"] = {"scope": "full", "lines": {
            str(point): {"market_over": over, "books": 7} for point, over in lines.items()}}
    return result


def test_the_figure_is_the_average_the_corners_lines_imply():
    from data_platform.services.match_read_metrics import market_corners

    lines = {point: _over(10.3, point) for point in (8.5, 9.5, 10.5, 11.5)}
    assert market_corners(corners(lines)) == pytest.approx(10.3, abs=0.02)


def test_the_fit_keeps_the_reads_own_spread():
    from data_platform.services.match_read_metrics import market_corners

    lines = {point: _over(10.3, point, 10.3 * 1.4) for point in (8.5, 9.5, 10.5)}
    assert market_corners(corners(lines, value=9.0, variance=9.0 * 1.4)) == pytest.approx(10.3, abs=0.02)


def test_one_line_is_enough_and_broken_lines_are_left_out():
    from data_platform.services.match_read_metrics import market_corners

    lines = {9.5: _over(9.8, 9.5), 10.0: 0.4, 11.5: 1.0, "x": 0.5}
    assert market_corners(corners(lines)) == pytest.approx(9.8, abs=0.02)
    assert market_corners(corners({})) is None
    assert market_corners(corners()) is None
    assert market_corners({}) is None


def test_metrics_say_which_figure_they_carry():
    from data_platform.services.match_read_metrics import match_metrics

    market = match_metrics([corners({9.5: _over(10.3, 9.5)})])["corners"]
    assert market["source"] == "market" and market["projected"] == pytest.approx(10.3, abs=0.02)
    assert "season_baseline" not in market
    stats = match_metrics([{**corners(), "projection": {"value": 8.6, "season_component": 8.9}}])["corners"]
    assert stats == {"projected": 8.6, "season_baseline": 8.9}


def test_the_why_line_and_the_story_use_the_market_figure():
    from data_platform import recommendations as rec
    from data_platform.services.pick_evidence_service import _corners

    results = [corners({9.5: _over(10.3, 9.5)})]
    assert _corners(results) == pytest.approx(10.3, abs=0.02)
    assert rec.corners_figure(results) == pytest.approx(10.3, abs=0.02)
    assert _corners([corners()]) == 8.6 and rec.corners_figure([corners()]) == 8.6


def test_each_reads_lines_are_fitted_once_however_often_the_card_is_served():
    from data_platform.services import match_read_metrics as m

    m._fit_mean.cache_clear()
    result = corners({9.5: _over(10.3, 9.5), 10.5: _over(10.3, 10.5)})
    first = [m.market_corners(result) for _ in range(3)] + [m.match_metrics([result])["corners"]["projected"]]
    info = m._fit_mean.cache_info()
    assert len(set(first)) == 1 and info.misses == 1 and info.hits == 3
