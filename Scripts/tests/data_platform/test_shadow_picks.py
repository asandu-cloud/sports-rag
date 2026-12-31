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
    assert counts == {"reads": 1, "picks": 9}  # three rules (D158 added fairest-wide)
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
    assert len(shadow(out)) == 9


def test_a_new_rule_is_recorded_for_reads_already_seen(tmp_path):
    from data_platform.services import shadow_picks

    out, source = tmp_path / "shadow.sqlite3", matches_file(tmp_path)
    shadow_picks.record(out, matches_path=source)
    rules = {**shadow_picks.RULES, "corners_only": lambda markets: [o for m in markets if m["market"] == "corners"
                                                                    for o in m["options"]][:1]}
    assert shadow_picks.record(out, matches_path=source, rules=rules) == {"reads": 1, "picks": 1}
    with sqlite3.connect(out) as db:
        assert db.execute("SELECT rule, picks FROM recorded ORDER BY rule").fetchall() == [
            ("corners_only", 1), ("fairest", 3), ("fairest-wide", 3), ("likeliest", 3)]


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


WIDE = MARKETS + [
    {"market": "double_chance", "options": [option("double_chance", "home_draw", None, 0.74, 1.35),
                                            option("double_chance", "home_away", None, 0.70, 1.42),
                                            option("double_chance", "draw_away", None, 0.56, 1.78)]},
    {"market": "h1_goals", "options": [option("h1_goals", "over", 0.5, 0.71, 1.40),
                                       option("h1_goals", "under", 0.5, 0.29, 3.45)]},
]


def test_fairest_wide_recorded_per_read(tmp_path):
    """D158: ``fairest-wide`` picks over every market the read stored, one bet a family."""
    from data_platform import recommendations as rec
    from data_platform.services import match_before_kickoff, shadow_picks

    path = tmp_path / "prices.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript(match_before_kickoff.SCHEMA)
        db.execute("INSERT INTO matches (fixture_id, kickoff_utc, last_read_id, markets_json, built_at) "
                   "VALUES (7, '2026-12-20T15:00:00+00:00', 9300, ?, 'x')", (json.dumps(WIDE),))
    out = tmp_path / "shadow.sqlite3"
    shadow_picks.record(out, matches_path=path)
    wide = rec.best_bets((o for m in WIDE for o in m["options"]), wide=True)
    assert wide and [r[4:7] for r in shadow(out) if r[2] == "fairest-wide"] == [
        (o["market"], o["side"], o["line"]) for o in wide]
    assert {r[4] for r in shadow(out) if r[2] == "fairest-wide"} & {"double_chance", "h1_goals"}


def test_fairest_stays_on_five_markets():
    from data_platform import recommendations as rec
    from data_platform.services import shadow_picks

    fairest = shadow_picks.RULES["fairest"](WIDE)
    assert fairest == rec.best_bets(o for m in MARKETS for o in m["options"])
    assert {o["market"] for o in fairest} <= set(rec.MARKETS)
    likeliest = shadow_picks.RULES["likeliest"](WIDE)
    assert {o["market"] for o in likeliest} <= set(rec.LIKELIEST_WIDE)
    assert shadow_picks.RULES["likeliest"](MARKETS) == rec.most_likely(rec.suggestion(m["options"]) for m in MARKETS)


def test_the_shown_picks_and_the_new_rules_are_recorded_from_the_read(tmp_path):
    """D181: what the board showed and what the rule by price would have, both kept with the match before kickoff."""
    from data_platform.services import shadow_picks

    out, source = tmp_path / "shadow.sqlite3", matches_file(tmp_path, reads=((7, 9209), (9, 9300)))
    shown, new = [option("goals", "over", 1.5, 0.76, 1.30)], [option("btts", "yes", None, 0.56, 1.70), option("goals", "over", 2.5, 0.53, 1.84)]
    with sqlite3.connect(source) as db:
        db.execute("UPDATE matches SET shadow_json = ? WHERE fixture_id = 9", (json.dumps({"shown": shown, "reasoned": new}),))
    assert shadow_picks.record(out, matches_path=source)["picks"] == 9 + 9 + 3
    found = [r for r in shadow(out) if r[2] in ("shown", "reasoned")]
    assert [(r[1], r[2], r[4]) for r in found] == [(9300, "reasoned", "btts"), (9300, "reasoned", "goals"), (9300, "shown", "goals")]
    assert shadow_picks.record(out, matches_path=source) == {"reads": 0, "picks": 0}


def test_a_table_from_before_the_column_still_records(tmp_path):
    from data_platform.services import shadow_picks

    source = matches_file(tmp_path)
    with sqlite3.connect(source) as db:
        db.execute("ALTER TABLE matches DROP COLUMN shadow_json")
    assert shadow_picks.record(tmp_path / "shadow.sqlite3", matches_path=source)["picks"] == 9
