"""New-markets bench, task 1: 2026's bets with their market chance and result (D158, plan
2026-12-18-new-markets-bench). The chance from the price table (or the OddsPapi backfill), the result graded on
football-data's own scores, half-time scores, corners and cards."""
from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from Scripts.data_platform.game_read import new_markets_data as data
from Scripts.data_platform.services import market_results, oddspapi_history, price_table

# football-data rows as ``data.load`` gives them: 101 is in the price table, 202 only in the backfill
ROW_101 = {"id": 1, "date": "2026-10-18", "competition": "EPL", "fixture_api_id": 101, "fthg": 2, "ftag": 1,
           "hthg": 1, "htag": 0, "hc": 6, "ac": 4, "hy": 2, "ay": 1, "hr": 0, "ar": 1}
ROW_202 = {**ROW_101, "id": 2, "date": "2026-02-01", "fixture_api_id": 202, "fthg": 0, "ftag": 0, "hthg": 0,
           "htag": 0}
TWO_BOOKS = [("A", 6, "Over", 0.5, 1.40), ("A", 6, "Under", 0.5, 2.90), ("B", 6, "Over", 0.5, 1.42),
             ("B", 6, "Under", 0.5, 2.80),
             ("A", 16, "Over", 1.5, 1.90), ("A", 16, "Under", 1.5, 1.90), ("B", 16, "Over", 1.5, 1.85),
             ("B", 16, "Under", 1.5, 1.95)]
ONE_BOOK = [("A", 57, "Over", 4.5, 1.90), ("A", 57, "Under", 4.5, 1.90)]  # home corners: one bookmaker alone


def price_table_file(path, rows, graded=()):
    with closing(sqlite3.connect(path)) as db:
        db.executescript(price_table.SCHEMA)
        db.executescript(market_results.SCHEMA)
        db.executemany("INSERT INTO books VALUES (?, ?)", [(1, "A"), (2, "B")])
        db.execute("INSERT INTO built VALUES (101, '2026-10-18T14:00:00+00:00', 'x', 'x', 0)")
        db.executemany("INSERT INTO prices VALUES (101, ?, ?, ?, ?, NULL, ?)",
                       [(1 if b == "A" else 2, bet, sel, line, p) for b, bet, sel, line, p in rows])
        db.executemany("INSERT INTO results VALUES (101, ?, ?, ?, NULL, ?)", list(graded))
        db.commit()
    return path


def backfill_file(path, rows):
    conn = oddspapi_history.open_store(path)
    with conn:
        conn.executemany("INSERT INTO prices VALUES (202, ?, ?, ?, ?, ?, '2026-02-01T14:00:00+00:00')", rows)
    conn.close()
    return path


def test_bets_only_where_priced_by_two_books(tmp_path):
    pt = price_table_file(tmp_path / "pt.sqlite3", TWO_BOOKS + ONE_BOOK)
    papi = backfill_file(tmp_path / "papi.sqlite3", [(b, 6, s, 0.5, p) for b, s, p in
                                                     (("Pinnacle", "Over", 1.5), ("Pinnacle", "Under", 2.6),
                                                      ("1xBet", "Over", 1.52), ("1xBet", "Under", 2.5))])
    bets = data.bets([ROW_101, ROW_202], price_table_path=pt, oddspapi_path=papi)
    keys = {(b.match_id, b.market, b.side, b.line) for b in bets}
    assert keys == {(1, "h1_goals", "over", 0.5), (1, "h1_goals", "under", 0.5), (1, "home_goals", "over", 1.5),
                    (1, "home_goals", "under", 1.5), (2, "h1_goals", "over", 0.5), (2, "h1_goals", "under", 0.5)}
    assert not any(b.market == "home_corners" for b in bets)
    first = next(b for b in bets if (b.match_id, b.market, b.side) == (1, "h1_goals", "over"))
    assert first.date == "2026-10-18" and first.competition == "EPL" and 0.6 < first.chance < 0.75
    assert first.typical_price == pytest.approx(1.41, abs=0.02) and first.result == "won"  # 1-0 at half time
    assert next(b for b in bets if (b.match_id, b.side) == (2, "over")).result == "lost"  # 0-0
    assert data.bets([dict(ROW_101, date="2025-12-31")], price_table_path=pt, oddspapi_path=papi) == []


def test_grades_agree_with_price_table(tmp_path):
    """Where the price table graded a bet from API-Football's facts, football-data's fields give the same result."""
    rows = TWO_BOOKS + [(b, 80, s, 3.5, p) for b in "AB" for s, p in (("Over", 1.8), ("Under", 2.0))]
    stored = {"status": "FT", "home_goals": 2, "away_goals": 1, "ht": (1, 0), "corners": (6, 4), "cards": (2, 3)}
    graded = [(bet, sel, line, market_results.grade(bet, sel, line, None, stored))
              for bet, sel, line in {(bet, sel, line) for _, bet, sel, line, _ in rows}]
    pt = price_table_file(tmp_path / "pt.sqlite3", rows, graded)
    bets = data.bets([ROW_101], price_table_path=pt, oddspapi_path=tmp_path / "none.sqlite3")
    agreed = data.agreement(bets, pt, [ROW_101])
    assert agreed["compared"] == len(bets) == 6 and agreed["differ"] == 0
    assert {b.market for b in bets} == {"h1_goals", "home_goals", "cards"}


def test_half_time_fields_from_football_data():
    fields = data.match_fields(ROW_101)
    assert fields == {"status": "FT", "home_goals": 2, "away_goals": 1, "ht": (1, 0), "corners": (6, 4),
                      "cards": (2, 3)}  # cards on Spix's count: a yellow 1, a red 2
    bare = data.match_fields({**ROW_101, "hthg": None, "hc": None, "hr": None})
    assert bare == {"status": "FT", "home_goals": 2, "away_goals": 1}  # a missing fact is left out, never guessed
