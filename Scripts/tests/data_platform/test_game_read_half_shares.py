"""New-markets bench, task 2: each league's first-half goal shares and the spread of team corners and cards (D158,
plan 2026-12-18-new-markets-bench). Fitted once on seasons before the judged year and committed."""
from __future__ import annotations

import pytest

from Scripts.data_platform.game_read import half_shares


def row(season, fthg, ftag, hthg, htag, hc=5, ac=4, hy=2, ay=2, hr=0, ar=0, competition="EPL", home="A", away="B"):
    return {"competition": competition, "season": season, "home": home, "away": away, "fthg": fthg, "ftag": ftag,
            "hthg": hthg, "htag": htag, "hc": hc, "ac": ac, "hy": hy, "ay": ay, "hr": hr, "ar": ar}


def test_shares_from_tuning_seasons_only():
    rows = [row(2020, 2, 2, 1, 0)] * 10 + [row(2016, 4, 0, 4, 0)] * 50 + [row(2025, 4, 4, 4, 4)] * 50
    fitted = half_shares.fit(rows, seasons=(2019, 2024))["EPL"]
    assert fitted["h1_share_home"] == pytest.approx(0.5) and fitted["h1_share_away"] == pytest.approx(0.0)
    assert fitted["matches"] == 10
    assert half_shares.fit(rows, seasons=(2019, 2024), dispersion_seasons=(2019, 2024))["EPL"]["matches"] == 10


def test_dispersion_above_poisson():
    # team-season means of 5 corners at home with a spread well above 5: a negative binomial, alpha > 0
    corners = [1, 9, 2, 8, 5, 5, 0, 10, 3, 7] * 5
    rows = [row(2020, 1, 1, 0, 0, hc=c, ac=c, hy=c // 2, ay=c // 2) for c in corners]
    fitted = half_shares.fit(rows, seasons=(2019, 2024))["EPL"]
    assert fitted["corners_alpha"] > 0 and fitted["cards_alpha"] > 0
    flat = [row(2020, 1, 1, 0, 0, hc=5, ac=5, hy=2, ay=2) for _ in range(50)]
    assert half_shares.fit(flat, seasons=(2019, 2024))["EPL"]["corners_alpha"] == 0.0  # no spread: Poisson's floor


def test_committed_file_loads():
    found = half_shares.load()
    assert found["seasons"] == {"shares": [2019, 2024], "dispersion": [2017, 2024]}
    epl = found["competitions"]["EPL"]
    assert 0.35 < epl["h1_share_home"] < 0.5 and 0.35 < epl["h1_share_away"] < 0.5
    assert 0 < epl["corners_alpha"] < 1 and epl["cards_alpha"] >= 0
