"""New-markets bench, task 3: the models (D158, plan 2026-12-18-new-markets-bench). Each walks forward like the
bench's other models and prices the new markets from what it knew before the match's day."""
from __future__ import annotations

from datetime import date, timedelta

import pytest
from scipy.stats import poisson

from Scripts.data_platform.game_read import history, walkforward
from Scripts.data_platform.game_read.models import half_split, market_split, team_counts

SHARES = {"EPL": {"h1_share_home": 0.45, "h1_share_away": 0.40, "corners_alpha": 0.08, "cards_alpha": 0.03}}
TEAMS = [f"England:T{i}" for i in range(8)]


def matches(n=160, start=date(2025, 8, 1)):
    out = []
    for i in range(n):
        home, away = TEAMS[i % 8], TEAMS[(i * 3 + 1) % 8]
        if home == away:
            away = TEAMS[(i + 4) % 8]
        out.append(history.Match(id=i + 1, competition="EPL", country="England", season=2025,
                                 day=start + timedelta(days=i // 4), home=home, away=away, home_goals=(i * 7) % 4,
                                 away_goals=(i * 5) % 3, pre=history.Prices(), close=history.Prices()))
    return out


def counts(found, bump=0):
    return {m.id: {"corners": (4 + m.id % 6 + bump, 3 + m.id % 4), "cards": (1 + m.id % 3, 2 + m.id % 2)}
            for m in found}


def test_no_future_match_used():
    """A forecast for a day is the same whatever happens on later days, for both learning models."""
    found = matches()
    cut = found[100].day
    later = [m if m.day < cut else history.Match(**{**m.__dict__, "home_goals": 5, "away_goals": 5}) for m in found]
    same = lambda rows: [(m.id, f) for m, f in rows if m.day < cut]  # noqa: E731
    first = walkforward.run(half_split.HalfSplit(shares=SHARES), found, score_from=2025)
    second = walkforward.run(half_split.HalfSplit(shares=SHARES), later, score_from=2025)
    assert same(first) == same(second)
    seen = counts(found)
    bumped = {k: (v if next(m for m in found if m.id == k).day < cut else counts([m for m in found if m.id == k], 9)[k])
              for k, v in seen.items()}
    a = walkforward.run(team_counts.TeamCounts(seen, shares=SHARES), found, score_from=2025)
    b = walkforward.run(team_counts.TeamCounts(bumped, shares=SHARES), found, score_from=2025)
    assert same(a) == same(b)
    day = [f for m, f in a if m.day == cut]  # the day itself is predicted before it is learned
    assert day == [f for m, f in walkforward.run(team_counts.TeamCounts(bumped, shares=SHARES), found,
                                                   score_from=2025) if m.day == cut]


def test_half_split_halves_sum_to_full_time():
    model = half_split.HalfSplit(shares=SHARES)
    rows = walkforward.run(model, matches(), score_from=2025)
    match, forecast = rows[-1]
    h, a = model.means(match)
    assert forecast.h1[0] + forecast.h2[0] == pytest.approx(h) and forecast.h1[1] + forecast.h2[1] == pytest.approx(a)
    assert forecast.h1[0] == pytest.approx(0.45 * h) and forecast.h1[1] == pytest.approx(0.40 * a)
    over = half_split.chance(forecast, "home_goals", "over", 1.5)
    assert over == pytest.approx(1 - poisson.cdf(1, h))
    h2 = half_split.chance(forecast, "h2_goals", "over", 0.5)
    assert h2 > half_split.chance(forecast, "h1_goals", "over", 0.5)  # more goals after half time
    dc = [half_split.chance(forecast, "double_chance", s, None) for s in ("home_draw", "home_away", "draw_away")]
    assert sum(dc) == pytest.approx(2)
    assert half_split.chance(forecast, "corners_spreads", "home", -1.5) is None  # not a goal market: no opinion


def test_market_split_matches_market_on_full_time():
    pre = history.Prices(result_avg=(2.10, 3.40, 3.60), over25_avg=(1.95, 1.90), handicap_line=-0.25,
                         handicap_avg=(1.95, 1.95))
    match = history.Match(id=1, competition="EPL", country="England", season=2026, day=date(2026, 3, 1),
                          home="England:T0", away="England:T1", home_goals=1, away_goals=1, pre=pre, close=pre)
    forecast = market_split.MarketSplit(shares=SHARES).predict([match])[0]
    h, a = forecast.h1[0] + forecast.h2[0], forecast.h1[1] + forecast.h2[1]
    market = history.market_result(pre)
    goals = poisson.pmf(range(13), h)[:, None] * poisson.pmf(range(13), a)[None, :]
    import numpy as np
    model = (float(np.tril(goals, -1).sum()), float(np.trace(goals)), float(np.triu(goals, 1).sum()))
    assert model == pytest.approx(market, abs=0.03)
    unpriced = history.Match(**{**match.__dict__, "pre": history.Prices()})
    assert market_split.MarketSplit(shares=SHARES).predict([unpriced]) == [None]  # no prices: no opinion


def test_team_counts_sides_sum_to_one():
    found = matches()
    rows = walkforward.run(team_counts.TeamCounts(counts(found), shares=SHARES), found, score_from=2025)
    _, forecast = rows[-1]
    for market, line in (("home_corners", 4.5), ("away_corners", 3.5), ("cards", 4.5)):
        over = team_counts.chance(forecast, market, "over", line)
        assert 0 < over < 1 and over + team_counts.chance(forecast, market, "under", line) == pytest.approx(1)
    home = team_counts.chance(forecast, "corners_spreads", "home", -1.5)
    assert home + team_counts.chance(forecast, "corners_spreads", "away", 1.5) == pytest.approx(1)
    assert team_counts.chance(forecast, "h1_goals", "over", 0.5) is None



# The owner's list of 21 Dec (D158): the models price the 14 new markets and nothing else.
def test_retired_markets_get_no_chance():
    model = half_split.HalfSplit(shares=SHARES)
    _, forecast = walkforward.run(model, matches(), score_from=2025)[-1]
    for market, side, line in (("highest_half", "first", None), ("h1_btts", "yes", None), ("h2_btts", "no", None),
                               ("h1_spreads", "home", -0.5), ("h1_home_goals", "over", 0.5),
                               ("h2_away_goals", "under", 0.5)):
        assert half_split.chance(forecast, market, side, line) is None, market
    assert half_split.GOAL_MARKETS == {"home_goals", "away_goals", "h1_goals", "h2_goals", "h1_moneyline",
                                       "h2_moneyline", "double_chance"}


def test_team_counts_prices_team_cards_and_the_card_handicap():
    found = matches()
    rows = walkforward.run(team_counts.TeamCounts(counts(found), shares=SHARES), found, score_from=2025)
    _, forecast = rows[-1]
    for market, line in (("home_cards", 1.5), ("away_cards", 2.5)):
        over = team_counts.chance(forecast, market, "over", line)
        assert 0 < over < 1 and over + team_counts.chance(forecast, market, "under", line) == pytest.approx(1)
    home = team_counts.chance(forecast, "cards_spreads", "home", -0.5)
    assert 0 < home < 1 and home + team_counts.chance(forecast, "cards_spreads", "away", 0.5) == pytest.approx(1)
    assert team_counts.chance(forecast, "cards_spreads", "home", -1.0) is None  # whole lines push: not scored
    # each team's own cards mean, not its corners
    for market, mean in (("home_cards", forecast.cards[0]), ("away_cards", forecast.cards[1])):
        expected = 1 - team_counts._pmf(mean, forecast.cards_alpha)[:2].sum()
        assert team_counts.chance(forecast, market, "over", 1.5) == pytest.approx(expected)
