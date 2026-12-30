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
    """A file from 5 January on with ``won + lost + void`` card bets, a missed day, and one double per ``later`` entry
    (its odds three hours on; "unseen" when the archive did not see them again)."""
    import sqlite3
    from datetime import date, timedelta

    from Scripts.data_platform.services import mixed_parlays_store as store

    day = [str(date(2027, 1, 5) + timedelta(days=n)) for n in range(days + 1)]
    with sqlite3.connect(path) as db:
        db.executescript(store.SCHEMA)
        for name in day[:-1]:
            db.execute("INSERT INTO days VALUES (?, 'parlays.v1', 'x', 'published', 12, ?, ?)", (name, offered, named))
        db.execute("INSERT INTO days VALUES (?, 'parlays.v1', 'x', 'missed', 0, 0, 0)", (day[-1],))
        for number, result in enumerate(["won"] * won + ["lost"] * lost + ["void"] * void):
            db.execute("INSERT INTO bets VALUES (?, 'parlays.v1', 'card', ?, 'k', 80, 'Over', 3.5, ?, 0.66, 1.6, 2, '{}', "
                       "'t', ?)", (day[number % days], number, market, result))
        for number, odds in enumerate(later):
            db.execute("INSERT INTO parlays VALUES (?, ?, 'parlays.v1', 'mixed_double', ?, 0.5, 2.1, 2.04, ?, ?)",
                       (number, day[0], number, "won" if number == 0 else "lost", 2.1 if number == 0 else 0.0))
            db.execute("INSERT INTO later_odds VALUES (?, 'three_hours', ?, ?)",
                       (number, None if odds == "unseen" else odds, odds != "unseen"))
    return path


def bars(path, today="2027-03-02", **bets):
    from datetime import date

    from Scripts.ops.mixed_parlays_report import summary

    return summary(recorded(path, **bets), today=date.fromisoformat(today))["bars"]


def test_bars_read_pass_fail_or_too_early(tmp_path):
    early = bars(tmp_path / "a", won=126, lost=73)["card_bets"]
    assert early["verdict"] == "too early" and early["count"] == 199
    ok = bars(tmp_path / "b", won=126, lost=74)["card_bets"]  # 63.0% against 60%
    assert ok["verdict"] == "pass" and ok["value"] == pytest.approx(0.03)
    assert bars(tmp_path / "c", won=126, lost=74, market=0.601)["card_bets"]["verdict"] == "fail"


def test_no_bar_has_a_verdict_before_eight_weeks_and_200_card_bets(tmp_path):
    """Looking every week and stopping on a good one would make the bars worthless."""
    enough = dict(won=126, lost=74, later=(2.1,))
    assert {b["verdict"] for b in bars(tmp_path / "a", today="2027-03-01", **enough).values()} == {"too early"}  # day 55
    assert {b["verdict"] for b in bars(tmp_path / "b", today="2027-03-02", **enough).values()} == {"pass"}  # 56 days on
    few = bars(tmp_path / "c", won=3, lost=1, later=(2.1,))
    assert {b["verdict"] for b in few.values()} == {"too early"} and few["referees"]["value"] == 0.9


def test_void_bets_are_left_out_of_the_share_won(tmp_path):
    found = bars(tmp_path / "x", won=126, lost=74, void=30)["card_bets"]
    assert found["count"] == 200 and found["value"] == pytest.approx(0.03)


def test_referees_and_later_odds_have_their_bars(tmp_path):
    from datetime import date

    from Scripts.ops.mixed_parlays_report import summary

    many = dict(won=126, lost=74)
    found = bars(tmp_path / "x", **many, named=8, later=(2.1, 2.0, 2.0, 1.9, "unseen"))
    assert found["referees"] == {"value": 0.8, "bar": 0.8, "count": 10, "verdict": "pass"}
    assert found["later_odds"] == {"value": 0.75, "bar": 0.75, "count": 4, "verdict": "pass"}  # the unseen one is out
    gone = bars(tmp_path / "y", **many, named=7, later=(2.1, None))  # no longer offered: it did not hold
    assert gone["referees"]["verdict"] == "fail" and gone["later_odds"]["value"] == 0.5
    whole = summary(tmp_path / "x", today=date(2027, 3, 2))
    assert whole["missed"] == 1 and whole["unseen"] == 1 and whole["no_record"] == 54  # 5 Jan to 1 Mar is 56 days
    assert whole["kinds"]["mixed_double"]["settled"] == 5
    assert whole["kinds"]["mixed_double"]["return"] == pytest.approx(2.1 / 5 - 1)
    assert whole["kinds"]["mixed_double"]["low"] is None  # one day of results has no range


def test_an_empty_file_reads_as_no_days_yet(tmp_path, capsys):
    from Scripts.ops import mixed_parlays_report as report

    assert report.summary(tmp_path / "none.sqlite3") == {"days": 0}
    assert report.main(["--file", str(tmp_path / "none.sqlite3")]) == 0
    assert "No days recorded yet" in capsys.readouterr().out
    recorded(tmp_path / "some", won=30, lost=10, days=12, later=(2.1,))
    assert report.main(["--file", str(tmp_path / "some")]) == 0
    printed = capsys.readouterr().out
    assert "too early" in printed and "Mixed doubles" in printed


def test_the_report_reads_the_two_versions_apart(tmp_path, capsys):
    import sqlite3

    from Scripts.ops import mixed_parlays_report as report

    path = recorded(tmp_path / "x", won=30, lost=10)
    assert report.main(["--file", str(path)]) == 0
    assert "parlays.v2" not in capsys.readouterr().out  # no days of its own yet
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO days VALUES ('2027-01-06', 'parlays.v2', 'x', 'published', 12, 10, 9)")
        db.execute("INSERT INTO bets VALUES ('2027-01-06', 'parlays.v2', 'card', 1, 'k', 80, 'Over', 3.5, 0.6, 0.66, 1.6, 2, '{}', "
                   "'t', 'won')")
    assert report.main(["--file", str(path)]) == 0
    second, first = capsys.readouterr().out.split("Mixed parlays, ")[1:]
    assert second.startswith("parlays.v2, since 2027-01-06: 1 days") and "Card bets: 1 settled" in second
    assert first.startswith("parlays.v1, since 2027-01-05: 2 days") and "Card bets: 40 settled" in first
