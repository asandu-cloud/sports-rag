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


def recorded(path, *, won, lost, void=0, market=0.60, named=9, offered=10, later=(), days=1):
    """A file with ``won + lost + void`` card bets and one double per ``later`` entry (its odds three hours on)."""
    import sqlite3

    from Scripts.data_platform.services import mixed_parlays_store as store

    with sqlite3.connect(path) as db:
        db.executescript(store.SCHEMA)
        for day in range(days):
            db.execute("INSERT INTO days VALUES (?, 'parlays.v1', 'x', 'published', 12, ?, ?)", (f"d{day}", offered, named))
        db.execute("INSERT INTO days VALUES ('late', 'parlays.v1', 'x', 'missed', 0, 0, 0)")
        for number, result in enumerate(["won"] * won + ["lost"] * lost + ["void"] * void):
            db.execute("INSERT INTO bets VALUES (?, 'parlays.v1', 'card', ?, 'k', 80, 'Over', 3.5, ?, 0.66, 1.6, 2, '{}', "
                       "'t', ?)", (f"d{number % days}", number, market, result))
        for number, odds in enumerate(later):
            db.execute("INSERT INTO parlays VALUES (?, 'd0', 'parlays.v1', 'mixed_double', ?, 0.5, 2.1, 2.04, ?, ?)",
                       (number, number, "won" if number == 0 else "lost", 2.1 if number == 0 else 0.0))
            db.execute("INSERT INTO later_odds VALUES (?, 'three_hours', ?)", (number, odds))
    return path


def test_bars_read_pass_fail_or_too_early(tmp_path):
    from Scripts.ops.mixed_parlays_report import summary

    def card_bar(name, **bets):
        return summary(recorded(tmp_path / name, **bets))["bars"]["card_bets"]
    early = card_bar("a", won=126, lost=73)
    assert early["verdict"] == "too early" and early["count"] == 199
    ok = card_bar("b", won=126, lost=74)  # 63.0% against 60%
    assert ok["verdict"] == "pass" and ok["value"] == pytest.approx(0.03)
    assert card_bar("c", won=126, lost=74, market=0.601)["verdict"] == "fail"


def test_void_bets_are_left_out_of_the_share_won(tmp_path):
    from Scripts.ops.mixed_parlays_report import summary

    found = summary(recorded(tmp_path / "x", won=126, lost=74, void=30))["bars"]["card_bets"]
    assert found["count"] == 200 and found["value"] == pytest.approx(0.03)


def test_referees_and_later_odds_have_their_bars(tmp_path):
    from Scripts.ops.mixed_parlays_report import summary

    found = summary(recorded(tmp_path / "x", won=1, lost=1, named=8, later=(2.1, 2.0, 2.0, 1.9)))
    assert found["bars"]["referees"] == {"value": 0.8, "bar": 0.8, "count": 10, "verdict": "pass"}
    assert found["bars"]["later_odds"] == {"value": 0.75, "bar": 0.75, "count": 4, "verdict": "pass"}
    gone = summary(recorded(tmp_path / "y", won=1, lost=1, named=7, later=(2.1, None)))["bars"]
    assert gone["referees"]["verdict"] == "fail" and gone["later_odds"]["value"] == 0.5  # a bet no longer offered
    assert found["missed"] == 1 and found["kinds"]["mixed_double"]["settled"] == 4
    assert found["kinds"]["mixed_double"]["return"] == pytest.approx(2.1 / 4 - 1)


def test_an_empty_file_reads_as_no_days_yet(tmp_path, capsys):
    from Scripts.ops import mixed_parlays_report as report

    assert report.summary(tmp_path / "none.sqlite3") == {"days": 0}
    assert report.main(["--file", str(tmp_path / "none.sqlite3")]) == 0
    assert "No days recorded yet" in capsys.readouterr().out
    recorded(tmp_path / "some", won=3, lost=1, later=(2.1,))
    assert report.main(["--file", str(tmp_path / "some")]) == 0
    printed = capsys.readouterr().out
    assert "too early" in printed and "Mixed doubles" in printed
