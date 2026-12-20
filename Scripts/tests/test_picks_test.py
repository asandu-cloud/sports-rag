"""Spix's picks phase 0, task 6 (D156): the picks test, with Most likely and the fairest rule as baselines."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

import pytest

NOW = datetime(2026, 12, 10, tzinfo=timezone.utc)


def football_data(tmp_path, matches):
    """``matches``: (id, season, date, home goals, away goals, closing, prices) with prices
    {(market, selection, line): price} for the season's average bookmaker."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "fd.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE matches (id INTEGER PRIMARY KEY, competition TEXT, season INTEGER, match_date TEXT,
                                  fthg INTEGER, ftag INTEGER);
            CREATE TABLE odds (match_id INTEGER, market TEXT, bookmaker TEXT, closing INTEGER, selection TEXT,
                               line REAL, price REAL, source_column TEXT, suspect INTEGER);""")
        for match_id, season, day, home, away, closing, prices in matches:
            db.execute("INSERT INTO matches VALUES (?, 'EPL', ?, ?, ?, ?)", (match_id, season, day, home, away))
            book = "BetBrain average" if season <= 2018 else "Market average"
            db.executemany("INSERT INTO odds VALUES (?, ?, ?, ?, ?, ?, ?, '', 0)",
                           [(match_id, market, book, closing, sel, line, price)
                            for (market, sel, line), price in prices.items()])
    return path


PRICES = {("1x2", "home", None): 1.50, ("1x2", "draw", None): 4.20, ("1x2", "away", None): 6.50,
          ("ou25", "over", None): 1.75, ("ou25", "under", None): 2.10,
          ("ah", "home", -0.5): 1.95, ("ah", "away", -0.5): 1.95}


def test_history_options_and_results(tmp_path):
    from Scripts.ops import picks_test

    path = football_data(tmp_path, [(1, 2020, "2020-10-03", 2, 1, 0, PRICES)])
    (match,) = picks_test.history_matches(path, range(2020, 2021))
    assert match["day"] == "2020-10-03"
    by = {(o["market"], o["side"], o["line"]): o for m in match["markets"] for o in m["options"]}
    assert sum(by[("moneyline", s, None)]["chance"] for s in ("home", "draw", "away")) == pytest.approx(1)
    assert by[("moneyline", "home", None)]["typical_price"] == 1.50
    assert by[("moneyline", "home", None)]["result"] == "won" and by[("moneyline", "draw", None)]["result"] == "lost"
    assert by[("goals", "over", 2.5)]["result"] == "won"
    assert by[("spreads", "home", -0.5)]["result"] == "won"
    assert by[("spreads", "away", 0.5)]["result"] == "lost"  # the away side's own line
    quarter = {**{k: v for k, v in PRICES.items() if k[0] != "ah"}, ("ah", "home", -0.75): 1.9,
               ("ah", "away", -0.75): 2.0}
    (match,) = picks_test.history_matches(football_data(tmp_path / "q", [(2, 2020, "2020-10-04", 2, 1, 0, quarter)]),
                                          range(2020, 2021))
    assert [m["market"] for m in match["markets"]] == ["moneyline", "goals"]  # half lines only, as the live options


def test_no_future_matches(tmp_path):
    from Scripts.ops import picks_test

    closing_only = football_data(tmp_path, [(1, 2020, "2020-10-03", 2, 1, 1, PRICES)])
    assert picks_test.history_matches(closing_only, range(2020, 2021)) == []  # closing prices are never used

    from data_platform.services import market_results, match_before_kickoff, price_table
    table = tmp_path / "prices.sqlite3"
    markets = [{"market": "goals", "options": [{"market": "goals", "side": "over", "line": 2.5, "chance": 0.55,
                                                "typical_price": 1.75}]}]
    with sqlite3.connect(table) as db:
        db.executescript(price_table.SCHEMA + market_results.SCHEMA + match_before_kickoff.SCHEMA)
        for fixture_id, kickoff, graded in ((7, "2026-12-02T19:30:00+00:00", True),
                                            (8, "2026-12-11T19:30:00+00:00", True),   # after now
                                            (9, "2026-12-03T19:30:00+00:00", False)):  # not graded yet
            db.execute("INSERT INTO matches (fixture_id, kickoff_utc, last_read_id, markets_json, built_at) "
                       "VALUES (?, ?, 1, ?, 'x')", (fixture_id, kickoff, json.dumps(markets)))
            if graded:
                db.execute("INSERT INTO results VALUES (?, 5, 'Over', 2.5, NULL, 'won')", (fixture_id,))
                db.execute("INSERT INTO graded VALUES (?, 'FT', 'x', 1, 0)", (fixture_id,))
    found = picks_test.fresh_matches(table, now=NOW)
    assert [m["key"] for m in found] == ["7"]
    assert found[0]["markets"][0]["options"][0]["result"] == "won" and found[0]["day"] == "2026-12-02"


def test_return_at_one_unit_and_the_bookmakers_keep():
    from Scripts.ops import picks_test

    rows = [{"day": "d1", "chance": 0.6, "price": 1.80, "result": "won"},
            {"day": "d1", "chance": 0.6, "price": 1.60, "result": "lost"},
            {"day": "d2", "chance": 0.5, "price": 2.00, "result": "half_won"},
            {"day": "d2", "chance": 0.5, "price": 1.90, "result": "push"},
            {"day": "d3", "chance": 0.5, "price": 1.90, "result": "void"}]
    summary = picks_test.summarise(rows, matches=2)
    assert summary["picks"] == 4 and summary["picks_per_match"] == 2.0  # a void is no bet
    assert summary["profit"] == pytest.approx(0.8 - 1 + 0.5 + 0)
    assert summary["return"] == pytest.approx(0.3 / 4)
    assert summary["hit"] == pytest.approx((1 + 0 + 0.5) / 3)  # a push counts neither way
    assert summary["said"] == pytest.approx((0.6 + 0.6 + 0.5) / 3)
    assert summary["keeps"] == pytest.approx(sum(1 - c * p for c, p in ((0.6, 1.8), (0.6, 1.6), (0.5, 2.0), (0.5, 1.9))) / 4)
    assert summary["return_low"] <= summary["return"] <= summary["return_high"]


def history(tmp_path, seasons=range(2013, 2026)):
    rows = []
    for n, season in enumerate(seasons):
        for k in range(4):
            rows.append((n * 10 + k, season, f"{season}-10-0{k + 1}", k % 3, 1, 0, PRICES))
    return football_data(tmp_path, rows)


def test_baselines_are_reported_beside_the_rule(tmp_path):
    from Scripts.ops import picks_test

    path = history(tmp_path)
    rules = {**picks_test.RULES, "home_only": lambda markets: [o for m in markets if m["market"] == "moneyline"
                                                               for o in m["options"] if o["side"] == "home"]}
    report = picks_test.run("tuning", "home_only", out=tmp_path / "out", history_path=path,
                            price_table_path=tmp_path / "none.sqlite3", now=NOW, rules=rules, versions={"home_only": "1"})
    assert list(report["rules"]) == ["home_only", "likeliest", "fairest"]
    assert report["rules"]["home_only"]["picks"] == 40 and report["matches"] == 40
    assert (tmp_path / "out" / "tuning-home_only-v1.json").exists()
    assert "likeliest" in (tmp_path / "out" / "report.md").read_text()


def test_locked_runs_once(tmp_path):
    from Scripts.ops import picks_test

    args = dict(history_path=history(tmp_path), price_table_path=tmp_path / "none.sqlite3", now=NOW)
    picks_test.run("locked", "fairest", out=tmp_path / "picks-test-2026-12-16", **args)
    with pytest.raises(picks_test.AlreadyRun):
        picks_test.run("locked", "fairest", out=tmp_path / "picks-test-2026-12-17", **args)
    picks_test.run("tuning", "fairest", out=tmp_path / "picks-test-2026-12-17", **args)
    picks_test.run("tuning", "fairest", out=tmp_path / "picks-test-2026-12-18", **args)  # tuning may rerun


def wide_table(tmp_path):
    """One graded match: the read stored goals only; the price table also has double chance from two bookmakers."""
    from data_platform.services import market_results, match_before_kickoff, price_table

    table = tmp_path / "prices.sqlite3"
    markets = [{"market": "goals", "options": [{"market": "goals", "side": "over", "line": 2.5, "chance": 0.55,
                                                "typical_price": 1.75}]}]
    with sqlite3.connect(table) as db:
        db.executescript(price_table.SCHEMA + market_results.SCHEMA + match_before_kickoff.SCHEMA)
        db.execute("INSERT INTO matches (fixture_id, kickoff_utc, last_read_id, markets_json, built_at) "
                   "VALUES (7, '2026-12-02T19:30:00+00:00', 1, ?, 'x')", (json.dumps(markets),))
        db.execute("INSERT INTO built VALUES (7, '2026-12-02T19:30:00+00:00', '2026-12-02T19:00:00+00:00', 'x', 6)")
        db.executemany("INSERT INTO books VALUES (?, ?)", [(1, "A"), (2, "B")])
        db.execute("INSERT INTO bets VALUES (12, 'Double Chance')")
        db.executemany("INSERT INTO prices VALUES (7, ?, 12, ?, NULL, NULL, ?)",
                       [(book, sel, price) for book, prices in ((1, (1.33, 1.36, 1.85)), (2, (1.34, 1.35, 1.86)))
                        for sel, price in zip(("Home/Draw", "Home/Away", "Draw/Away"), prices)])
        db.executemany("INSERT INTO results VALUES (7, ?, ?, ?, NULL, ?)",
                       [(5, "Over", 2.5, "won"), (12, "Home/Draw", None, "won"), (12, "Home/Away", None, "won"),
                        (12, "Draw/Away", None, "lost")])
        db.execute("INSERT INTO graded VALUES (7, 'FT', 'x', 4, 0)")
    return table


def test_fresh_block_builds_wide_options_from_prices(tmp_path):
    from Scripts.ops import picks_test

    (match,) = picks_test.fresh_matches(wide_table(tmp_path), now=NOW)
    assert [m["market"] for m in match["markets"]] == ["goals"]  # the read's own markets, as before
    wide = {m["market"]: m["options"] for m in match["wide_markets"]}
    assert set(wide) == {"goals", "double_chance"}
    home_draw = next(o for o in wide["double_chance"] if o["side"] == "home_draw")
    assert home_draw["result"] == "won" and home_draw["typical_price"] == 1.34  # median 1.335, half up
    assert next(o for o in wide["double_chance"] if o["side"] == "draw_away")["result"] == "lost"


def test_fairest_wide_reported_beside_baselines(tmp_path):
    from Scripts.ops import picks_test

    assert picks_test.VERSIONS["fairest-wide"] == "1"
    report = picks_test.run("fresh", "fairest-wide", out=tmp_path / "out", price_table_path=wide_table(tmp_path),
                            now=NOW)
    assert list(report["rules"]) == ["fairest-wide", "likeliest", "fairest"]
    assert report["rules"]["fairest-wide"]["picks"] == 2  # goals and double chance: two families
    assert report["rules"]["fairest"]["picks"] == 1
