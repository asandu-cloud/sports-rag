"""Spix's picks phase 0, task 5 (D156): what each candidate rule would have picked from each read, shown nowhere."""
from __future__ import annotations

import json
import sqlite3


def option(market, side, line, chance, price):
    return {"market": market, "side": side, "line": line, "chance": chance, "typical_price": price}


MARKETS = [
    {"market": "moneyline", "options": [option("moneyline", "home", None, 0.55, 1.72),
                                        option("moneyline", "draw", None, 0.25, 3.6),
                                        option("moneyline", "away", None, 0.20, 4.5)]},
    {"market": "goals", "options": [option("goals", "over", 1.5, 0.76, 1.30), option("goals", "under", 1.5, 0.24, 3.9),
                                    option("goals", "over", 2.5, 0.53, 1.84), option("goals", "under", 2.5, 0.47, 2.05)]},
    {"market": "btts", "options": [option("btts", "yes", None, 0.56, 1.70), option("btts", "no", None, 0.44, 2.1)]},
    {"market": "corners", "options": [option("corners", "over", 8.5, 0.62, 1.55),
                                      option("corners", "under", 8.5, 0.38, 2.4)]},
]


def matches_file(tmp_path, reads=((7, 9209), (8, None))):
    from data_platform.services import match_before_kickoff

    path = tmp_path / "prices.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript(match_before_kickoff.SCHEMA)
        for fixture_id, read_id in reads:
            db.execute("INSERT INTO matches (fixture_id, kickoff_utc, last_read_id, markets_json, built_at) "
                       "VALUES (?, '2026-12-02T19:30:00+00:00', ?, ?, 'x')",
                       (fixture_id, read_id, json.dumps(MARKETS) if read_id else None))
    return path


def shadow(path):
    with sqlite3.connect(path) as db:
        return db.execute("SELECT fixture_id, read_id, rule, position, market, side, line, chance, price FROM shadow "
                          "ORDER BY rule, position").fetchall()


def test_each_rule_is_recorded_per_read(tmp_path):
    from data_platform import recommendations as rec
    from data_platform.services import shadow_picks

    out = tmp_path / "shadow.sqlite3"
    counts = shadow_picks.record(out, matches_path=matches_file(tmp_path))
    assert counts == {"reads": 1, "picks": 6}
    found = shadow(out)
    options = [o for m in MARKETS for o in m["options"]]
    likeliest = rec.most_likely(rec.suggestion(m["options"]) for m in MARKETS)
    fairest = rec.best_bets(options)
    assert [(r[4], r[5], r[6]) for r in found if r[2] == "likeliest"] == [(o["market"], o["side"], o["line"])
                                                                         for o in likeliest]
    assert [(r[4], r[5], r[6]) for r in found if r[2] == "fairest"] == [(o["market"], o["side"], o["line"])
                                                                       for o in fairest]
    assert [r[4:7] for r in found if r[2] == "likeliest"] == [("goals", "over", 1.5), ("corners", "over", 8.5),
                                                              ("btts", "yes", None)]
    assert found[0][:4] == (7, 9209, "fairest", 1) and found[0][7:] == (fairest[0]["chance"],
                                                                         fairest[0]["typical_price"])


def test_a_read_is_recorded_once(tmp_path):
    from data_platform.services import shadow_picks

    out, source = tmp_path / "shadow.sqlite3", matches_file(tmp_path)
    assert shadow_picks.record(out, matches_path=source)["reads"] == 1
    assert shadow_picks.record(out, matches_path=source) == {"reads": 0, "picks": 0}
    assert len(shadow(out)) == 6


def test_a_new_rule_is_recorded_for_reads_already_seen(tmp_path):
    from data_platform.services import shadow_picks

    out, source = tmp_path / "shadow.sqlite3", matches_file(tmp_path)
    shadow_picks.record(out, matches_path=source)
    rules = {**shadow_picks.RULES, "corners_only": lambda markets: [o for m in markets if m["market"] == "corners"
                                                                    for o in m["options"]][:1]}
    assert shadow_picks.record(out, matches_path=source, rules=rules) == {"reads": 1, "picks": 1}
    with sqlite3.connect(out) as db:
        assert db.execute("SELECT rule, picks FROM recorded ORDER BY rule").fetchall() == [
            ("corners_only", 1), ("fairest", 3), ("likeliest", 3)]


def test_the_command_records_and_a_failure_is_a_warning(tmp_path, monkeypatch, capsys):
    from data_platform import cli
    from data_platform.services import shadow_picks

    calls = []
    monkeypatch.setattr(shadow_picks, "record", lambda path: calls.append(path) or {"reads": 5, "picks": 28})
    assert cli.main(["shadow-picks", "--out", str(tmp_path / "s.sqlite3")]) == 0
    assert calls == [tmp_path / "s.sqlite3"]
    assert "5 reads recorded, 28 picks" in capsys.readouterr().out
    monkeypatch.setattr(shadow_picks, "record", lambda path: 1 / 0)
    assert cli.main(["shadow-picks"]) == 1
