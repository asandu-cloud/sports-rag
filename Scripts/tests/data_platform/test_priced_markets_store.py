"""Priced like this for the new markets (D158, plan 2026-12-18-priced-like-this-new-markets task 2): one row per past
match and new-market bet, its chance from that bet's real prices, its result graded."""
from __future__ import annotations

import sqlite3
from contextlib import closing, nullcontext

import pytest

from data_platform.services import market_results, oddspapi_history, price_table
from data_platform.services import priced_markets_store as store

META = {101: {"date": "2026-10-18", "season": 2026, "competition": "EPL", "home_id": 1, "away_id": 2,
              "home": "Alpha", "away": "Beta"},
        202: {"date": "2026-02-01", "season": 2025, "competition": "EPL", "home_id": 2, "away_id": 3,
              "home": "Beta", "away": "Gamma"}}
FACTS = {101: {"status": "FT", "home_goals": 2, "away_goals": 1, "ht": (1, 0), "corners": (6, 4), "cards": (2, 1)},
         202: {"status": "FT", "home_goals": 0, "away_goals": 0, "ht": (0, 0), "corners": (3, 5), "cards": (1, 1)}}

# Two bookmakers on double chance, first-half goals 0.5, and one bookmaker alone on home corners 4.5.
PT_ROWS = [("A", 12, "Home/Draw", None, 1.30), ("A", 12, "Home/Away", None, 1.33), ("A", 12, "Draw/Away", None, 1.75),
           ("B", 12, "Home/Draw", None, 1.28), ("B", 12, "Home/Away", None, 1.30), ("B", 12, "Draw/Away", None, 1.72),
           ("A", 6, "Over", 0.5, 1.40), ("A", 6, "Under", 0.5, 2.90), ("B", 6, "Over", 0.5, 1.42),
           ("B", 6, "Under", 0.5, 2.80), ("A", 57, "Over", 4.5, 1.90), ("A", 57, "Under", 4.5, 1.90),
           ("A", 1, "Home", None, 2.0)]  # today's market: not a new-market row


def price_table_file(tmp_path, fixtures=(101,), graded=()):
    path = tmp_path / "price_table.sqlite3"
    path.unlink(missing_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.executescript(price_table.SCHEMA)
        db.executescript(market_results.SCHEMA)
        db.executemany("INSERT INTO books VALUES (?, ?)", [(1, "A"), (2, "B")])
        for fixture_id in fixtures:
            db.execute("INSERT INTO built VALUES (?, ?, ?, ?, ?)",
                       (fixture_id, "2026-10-18T14:00:00+00:00", "x", "x", len(PT_ROWS)))
            db.executemany("INSERT INTO prices VALUES (?, ?, ?, ?, ?, ?, ?)",
                           [(fixture_id, 1 if b == "A" else 2, bet, sel, line, None, p) for b, bet, sel, line, p in PT_ROWS])
        for fixture_id, bet_id, selection, line, result in graded:
            db.execute("INSERT INTO results VALUES (?, ?, ?, ?, ?, ?)", (fixture_id, bet_id, selection, line, None, result))
        db.commit()
    return path


def oddspapi_file(tmp_path, fixture_id, rows):
    path = tmp_path / "oddspapi_history.sqlite3"
    conn = oddspapi_history.open_store(path)
    conn.execute("INSERT INTO matches VALUES (?, ?, ?, ?, ?, ?)", (fixture_id, "id", "EPL", "2026-02-01T15:00:00+00:00",
                                                                   "Beta", "Gamma"))
    conn.executemany("INSERT INTO prices VALUES (?, ?, ?, ?, ?, ?, ?)",
                     [(fixture_id, b, bet, sel, line, p, "2026-02-01T14:00:00+00:00") for b, bet, sel, line, p in rows])
    conn.commit()
    conn.close()
    return path


def loader(ids):
    return {i: {**META[i], **FACTS[i]} for i in ids if i in META}


def build(tmp_path, **kw):
    out = tmp_path / "priced_markets.sqlite3"
    if "price_table_path" not in kw:
        kw["price_table_path"] = price_table_file(tmp_path)
    kw.setdefault("oddspapi_path", tmp_path / "none.sqlite3")
    summary = store.build(out, loader=loader, gate=nullcontext, **kw)
    return out, summary


def test_one_row_per_match_and_bet(tmp_path):
    out, summary = build(tmp_path)
    dc = store.read(out, "double_chance")
    assert [(r["fixture_id"], r["side"], r["line"]) for r in dc] == [(101, "home_draw", None), (101, "home_away", None),
                                                                     (101, "draw_away", None)]
    assert sum(r["chance"] for r in dc) == pytest.approx(2.0)
    first = dc[0]
    assert {k: first[k] for k in ("date", "season", "competition", "home_id", "away_id", "home", "away")} == META[101]
    assert [r["side"] for r in store.read(out, "h1_goals")] == ["over", "under"]
    assert store.read(out, "home_corners") == []  # one bookmaker alone is not a chance
    assert store.read(out, "moneyline") == []  # today's markets keep their own path
    assert summary["rows"] == 5 and summary["matches"] == 1


def test_price_table_wins_over_oddspapi(tmp_path):
    papi = oddspapi_file(tmp_path, 101, [("Pinnacle", 12, "Home/Draw", None, 1.10), ("Pinnacle", 12, "Home/Away", None, 1.10),
                                          ("Pinnacle", 12, "Draw/Away", None, 3.0), ("1xBet", 12, "Home/Draw", None, 1.11),
                                          ("1xBet", 12, "Home/Away", None, 1.12), ("1xBet", 12, "Draw/Away", None, 3.1)])
    out, summary = build(tmp_path, oddspapi_path=papi)
    other = tmp_path / "price-table-only"
    other.mkdir()
    pt_only, _ = build(other)
    assert store.read(out, "double_chance") == store.read(pt_only, "double_chance")
    assert summary["sources"] == {"price_table": 1, "oddspapi": 0}


def test_results_from_grader(tmp_path):
    """The price table's own result where it graded the bet, else ``market_results.grade`` on the stored match."""
    # the stored result wins where there is one (set wrong here to show it), the grader gives the rest
    pt = price_table_file(tmp_path, graded=[(101, 6, "Over", 0.5, "lost")])
    papi = oddspapi_file(tmp_path, 202, [(b, 12, sel, None, p) for b in ("Pinnacle", "1xBet")
                                         for sel, p in (("Home/Draw", 1.3), ("Home/Away", 1.3), ("Draw/Away", 1.8))])
    out, summary = build(tmp_path, price_table_path=pt, oddspapi_path=papi)
    h1 = {r["side"]: r["result"] for r in store.read(out, "h1_goals") if r["fixture_id"] == 101}
    assert h1 == {"over": "lost", "under": "lost"}  # over: the stored row; under 0.5 on 1-0 at half time: the grader
    dc = {(r["fixture_id"], r["side"]): r["result"] for r in store.read(out, "double_chance")}
    assert dc[(101, "home_draw")] == "won" and dc[(101, "draw_away")] == "lost"
    assert dc[(202, "home_draw")] == "won" and dc[(202, "home_away")] == "lost"  # 0-0
    assert summary["sources"] == {"price_table": 1, "oddspapi": 1}


def test_void_and_unknown_results(tmp_path):
    facts = dict(FACTS)
    try:
        FACTS[101] = {"status": "PST", "home_goals": None, "away_goals": None}
        out, _ = build(tmp_path)
        assert {r["result"] for r in store.read(out, "double_chance")} == {"void"}
        FACTS[101] = {"status": "NS", "home_goals": None, "away_goals": None}
        out, summary = build(tmp_path)
        assert store.read(out, "double_chance") == [] and summary["rows"] == 0  # not finished: nothing to learn yet
    finally:
        FACTS.clear()
        FACTS.update(facts)


def test_swap_in_leaves_readers_a_whole_file(tmp_path):
    out, _ = build(tmp_path)
    reader = sqlite3.connect(f"file:{out}?mode=ro", uri=True)
    before = reader.execute("SELECT count(*) FROM chances").fetchone()[0]
    build(tmp_path)  # rebuilt while a reader holds the old file
    assert reader.execute("SELECT count(*) FROM chances").fetchone()[0] == before
    reader.close()
    assert not list(tmp_path.glob("priced_markets.sqlite3.*"))  # no half-written file left beside it
    meta = dict(sqlite3.connect(out).execute("SELECT key, value FROM meta").fetchall())
    assert {"built_at", "rows", "since"} <= set(meta) and meta["since"] == "2026-10-18"


def test_missing_oddspapi_file_is_fine(tmp_path):
    out, summary = build(tmp_path, oddspapi_path=tmp_path / "missing" / "oddspapi_history.sqlite3")
    assert summary["sources"] == {"price_table": 1, "oddspapi": 0} and len(store.read(out, "double_chance")) == 3
    assert store.read(tmp_path / "never-built.sqlite3", "double_chance") == []


def test_card_markets_come_from_the_price_table(tmp_path):
    """The owner's list of 21 Dec (D158): the card handicap and team cards are priced and graded from the price table;
    the OddsPapi file carries none of them, and its rows for markets that left the list are not read."""
    cards = [("A", 81, "Home", -0.5, 2.08), ("A", 81, "Away", -0.5, 1.72), ("B", 81, "Home", -0.5, 2.07),
             ("B", 81, "Away", -0.5, 1.70), ("A", 82, "Over", 1.5, 1.85), ("A", 82, "Under", 1.5, 1.95),
             ("B", 82, "Over", 1.5, 1.86), ("B", 82, "Under", 1.5, 1.94)]
    path = tmp_path / "pt.sqlite3"
    with closing(sqlite3.connect(price_table_file(tmp_path))) as db:
        db.executemany("INSERT INTO prices VALUES (?, ?, ?, ?, ?, ?, ?)",
                       [(101, 1 if b == "A" else 2, bet, sel, line, None, p) for b, bet, sel, line, p in cards])
        db.commit()
    papi = oddspapi_file(tmp_path, 202, [("pinnacle", 34, "Yes", None, 2.4), ("pinnacle", 34, "No", None, 1.6),
                                         ("1xbet", 34, "Yes", None, 2.5), ("1xbet", 34, "No", None, 1.55)])
    out, _ = build(tmp_path, price_table_path=tmp_path / "price_table.sqlite3", oddspapi_path=papi)
    handicap = store.read(out, "cards_spreads")
    assert [(r["side"], r["line"], r["result"]) for r in handicap] == [("home", -0.5, "won"), ("away", 0.5, "lost")]
    assert [(r["side"], r["result"]) for r in store.read(out, "home_cards")] == [("over", "won"), ("under", "lost")]
    assert store.read(out, "h1_btts") == []
    del path
