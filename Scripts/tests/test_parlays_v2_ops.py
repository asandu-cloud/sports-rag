"""The parlays' second rules: the one-time exam and the replay (D179)."""
from __future__ import annotations

import numpy as np
import pytest

from Scripts.data_platform.services import mixed_parlays_v2 as rules
from Scripts.ops import parlays_v2_exam as exam


def sides(slope, count=40_000):
    """Goals drawn from the market's expected goals, moved by ``slope`` times what the model said."""
    random = np.random.default_rng(179)
    expected, home, move = random.uniform(0.8, 2.2, count), random.integers(0, 2, count), random.normal(0, 0.06, count)
    return random.poisson(expected * np.exp(0.02 * home + slope * move)), expected, home, move


def test_the_slope_finds_a_planted_model():
    found = exam.slope(*sides(0.8))
    assert found["low"] < 0.8 < found["high"] and found["low"] > 0 and found["sides"] == 40_000


def test_the_slope_of_nothing_covers_zero():
    found = exam.slope(*sides(0.0))
    assert found["low"] < 0 < found["high"]


def test_the_weights_are_learned_as_they_were():
    random = np.random.default_rng(1)
    values = random.normal(0, 1, (60_000, len(rules.SIGNALS)))
    values[::7, 3] = np.nan
    truth = np.array([0.05, -0.05] + [0.0] * (len(rules.SIGNALS) - 2))
    expected = random.uniform(0.8, 2.2, len(values))
    goals = random.poisson(expected * np.exp(np.nan_to_num(values) @ truth))
    usual, weights = exam.learn(goals, expected, random.integers(0, 2, len(values)), values)
    assert weights == pytest.approx(truth, abs=0.01) and usual == pytest.approx(np.nanmean(values, axis=0))


def test_the_exam_refuses_a_second_run(tmp_path):
    result = tmp_path / "exam.json"
    result.write_text("{}")
    with pytest.raises(SystemExit, match="exam.json"):
        exam.main(["--out", str(result), "--history", str(tmp_path / "none.sqlite3")])


def test_the_locked_seasons_stay_shut_when_the_old_ones_differ(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(exam, "load", lambda path, first, last: asked.append((first, last)) or exam.Sides(*[None] * 3, np.ones((2, 11)), *[None] * 3))
    monkeypatch.setattr(exam, "learn", lambda *a: (np.zeros(11), np.zeros(11)))
    with pytest.raises(SystemExit, match="2013"):
        exam.main(["--out", str(tmp_path / "exam.json"), "--history", "x"])
    assert asked == [(2013, 2022)] and not (tmp_path / "exam.json").exists()


def test_drift_is_the_furthest_the_two_sets_of_weights_part():
    usual, weights = (np.array([row[at] for row in rules.SIGNALS]) for at in (3, 4))
    values = np.array([usual + 1, usual])
    values[1, 0] = np.nan
    assert exam.drift(values, usual, weights) == 0
    assert exam.drift(values, usual, weights + 0.01) == pytest.approx(0.11)


def test_the_replay_compares_bets_and_parlays(tmp_path, monkeypatch, capsys):
    import json

    from Scripts.data_platform.services.mixed_parlays import Bet, Parlay
    from Scripts.ops import parlays_v2_replay as again

    one, two = (Bet(number, "other", 5, "Under", 2.5, 0.5, 0.6, 1.8, 5, {"kind": "form"}) for number in (1, 2))
    made = {"2026-12-26": [Parlay("mixed_double", (two, one), 0.36, 3.24, 2.84)]}
    monkeypatch.setattr(again, "replay", lambda folder: ({"2026-12-26": {"card": [], "other": [one, two]}}, made))
    test = {"others": [["2026-12-26", n, 5, "Under", 2.5, 0.6, 1.8] for n in (1, 2)],
            "parlays": [{"day": "2026-12-26", "kind": "mixed_double", "ids": [1, 2]}]}
    (tmp_path / "same.json").write_text(json.dumps({"as_designed": test}))
    assert again.main(["--expected", str(tmp_path / "same.json")]) == 0
    (tmp_path / "other.json").write_text(json.dumps({"as_designed": {**test, "parlays": []}}))
    assert again.main(["--expected", str(tmp_path / "other.json")]) == 1
    assert "mixed_double: 0 the same, 0 missing, 1 extra" in capsys.readouterr().out
