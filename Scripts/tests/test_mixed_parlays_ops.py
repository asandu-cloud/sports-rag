"""The mixed parlays' one-time exam, replay and report (D171)."""
from __future__ import annotations

import numpy as np
import pytest


def sides(effect, count=40_000):
    """Goals drawn from the market's expected goals, moved by the goals run by ``effect``."""
    random = np.random.default_rng(171)
    expected, home = random.uniform(0.8, 2.2, count), random.integers(0, 2, count)
    run, shots = random.normal(0, 0.6, count), random.normal(0, 1.5, count)
    goals = random.poisson(expected * np.exp(0.02 * home + effect * run + 0.01 * shots))
    return list(zip(goals.tolist(), expected.tolist(), home.tolist(), run.tolist(), shots.tolist()))


def test_run_effect_finds_a_planted_effect():
    from Scripts.ops.mixed_parlays_exam import run_effect

    found = run_effect(sides(-0.06))
    assert found["low"] < -0.06 < found["high"] < 0 and found["sides"] == 40_000


def test_run_effect_of_nothing_covers_zero():
    from Scripts.ops.mixed_parlays_exam import run_effect

    found = run_effect(sides(0.0))
    assert found["low"] < 0 < found["high"]


def test_the_exam_refuses_a_second_run(tmp_path):
    from Scripts.ops import mixed_parlays_exam

    result = tmp_path / "exam.json"
    result.write_text("{}")
    with pytest.raises(SystemExit, match="exam.json"):
        mixed_parlays_exam.main(["--out", str(result), "--history", str(tmp_path / "none.sqlite3")])


def test_the_exam_stops_before_the_locked_seasons_when_it_cannot_repeat_the_old_ones(tmp_path, monkeypatch):
    from Scripts.ops import mixed_parlays_exam as exam

    asked = []
    monkeypatch.setattr(exam, "load_sides", lambda path, first, last: asked.append((first, last)) or [])
    monkeypatch.setattr(exam, "run_effect", lambda rows: {"effect": -0.02, "low": -0.03, "high": -0.01, "sides": 9})
    with pytest.raises(SystemExit, match="2012"):
        exam.main(["--out", str(tmp_path / "exam.json"), "--history", "x"])
    assert asked == [(2012, 2022)] and not (tmp_path / "exam.json").exists()


def test_compare_reports_missing_and_extra():
    from Scripts.ops.mixed_parlays_replay import compare

    ours = [("2026-12-26", "mixed_double", (1, 2)), ("2026-12-26", "mixed_double", (3, 4))]
    theirs = [("2026-12-26", "mixed_double", (1, 2)), ("2026-12-26", "mixed_treble", (3, 4, 5))]
    assert compare(ours, theirs) == {"same": 1, "missing": [("2026-12-26", "mixed_treble", (3, 4, 5))],
                                     "extra": [("2026-12-26", "mixed_double", (3, 4))]}
