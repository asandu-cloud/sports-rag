"""OddsPapi history backfill: the coverage and agreement report (D158, plan 2026-12-18-oddspapi-history-backfill
task 4). Coverage per league and month and per bet; on the matches the price table also holds, how far the two
files' consensus chances sit apart, cards shown alone."""
from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from Scripts.data_platform.services import oddspapi_history, price_table
from Scripts.ops import oddspapi_history_report as report

UPDATED = "2026-01-01T00:00:00+00:00"


def backfill(path):
    conn = oddspapi_history.open_store(path)
    with conn:
        conn.executemany("INSERT INTO windows VALUES (?, ?, ?, ?, ?)",
                         [("EPL", "2026-01-01", "2026-01-31", UPDATED, 40), ("EPL", "2026-02-01", "2026-03-03", UPDATED, 38),
                          ("LaLiga", "2026-01-01", "2026-01-31", UPDATED, 35)])
        conn.executemany("INSERT INTO matches VALUES (?, ?, ?, ?, ?, ?)",
                         [(1, "a", "EPL", "2026-01-10T15:00:00+00:00", "A", "B"),
                          (2, "b", "EPL", "2026-01-17T15:00:00+00:00", "C", "D"),
                          (3, "c", "EPL", "2026-02-07T15:00:00+00:00", "E", "F"),
                          (4, "d", "LaLiga", "2026-01-11T20:00:00+00:00", "G", "H"),
                          (9, "z", "EPL", "2026-10-18T14:00:00+00:00", "Alpha", "Beta")])
        conn.executemany("INSERT INTO done VALUES (?, ?, ?, ?)",
                         [(1, "priced", 6, UPDATED), (2, "no_history", 0, UPDATED), (3, "priced", 2, UPDATED),
                          (9, "priced", 10, UPDATED)])  # 4: matched, not asked yet
        rows = []
        for book in ("Pinnacle", "1xBet"):  # match 1: two books on over/under 2.5 and the 1X2
            rows += [(1, book, 5, "Over", 2.5, 1.90), (1, book, 5, "Under", 2.5, 1.95),
                     (1, book, 1, "Home", None, 2.0)]
        rows += [(3, "Pinnacle", 5, "Over", 2.5, 1.8), (3, "Pinnacle", 5, "Under", 2.5, 2.0)]  # one book alone
        for book, over in (("Pinnacle", 2.0), ("1xBet", 2.0)):  # match 9, shared with the price table
            rows += [(9, book, 5, "Over", 2.5, over), (9, book, 5, "Under", 2.5, 2.0),
                     (9, book, 80, "Over", 4.5, 1.8), (9, book, 80, "Under", 4.5, 2.0)]
        conn.executemany("INSERT INTO prices VALUES (?, ?, ?, ?, ?, ?, ?)", [(*r, UPDATED) for r in rows])
    conn.close()
    return path


def table(path):
    with closing(sqlite3.connect(path)) as db:
        db.executescript(price_table.SCHEMA)
        db.executemany("INSERT INTO books VALUES (?, ?)", [(1, "Bet365"), (2, "Unibet")])
        db.execute("INSERT INTO built VALUES (9, '2026-10-18T14:00:00+00:00', 'x', 'x', 8)")
        rows = []
        for book in (1, 2):  # over 2.5 at evens there too; cards priced differently
            rows += [(9, book, 5, "Over", 2.5, None, 1.5), (9, book, 5, "Under", 2.5, None, 3.0),
                     (9, book, 80, "Over", 4.5, None, 2.0), (9, book, 80, "Under", 4.5, None, 2.0)]
        db.executemany("INSERT INTO prices VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        db.commit()
    return path


def test_report_counts_per_league_and_month(tmp_path):
    found = report.coverage(backfill(tmp_path / "history.sqlite3"))
    by = {(r["league"], r["month"]): r for r in found["months"]}
    assert by[("EPL", "2026-01")] == {"league": "EPL", "month": "2026-01", "listed": 40, "matched": 2, "priced": 1,
                                       "no_history": 1, "waiting": 0}
    assert by[("EPL", "2026-02")]["listed"] == 38 and by[("EPL", "2026-02")]["priced"] == 1
    assert by[("LaLiga", "2026-01")] == {"league": "LaLiga", "month": "2026-01", "listed": 35, "matched": 1,
                                          "priced": 0, "no_history": 0, "waiting": 1}
    goals = found["bets"][5]  # priced matches: 1, 3, 9; two books on 1 and 9
    assert goals["priced"] == 3 and goals["with_two"] == 2 and goals["share"] == pytest.approx(2 / 3)
    assert goals["median_books"] == 2
    assert found["bets"][1]["with_two"] == 0  # the 1X2 lacks its draw and away: no book prices it whole
    text = report.report(found, None)
    assert "Premier League" in text and "2026-01" in text


def test_agreement_on_shared_matches(tmp_path):
    found = report.agreement(backfill(tmp_path / "history.sqlite3"), table(tmp_path / "price_table.sqlite3"))
    goals = found[5]  # evens against 1/1.5 and 1/3 made fair: 0.5 against 2/3 on over, the same on under
    assert goals["compared"] == 2 and goals["median_abs"] == pytest.approx(1 / 6, abs=1e-6)
    cards = found[80]
    assert cards["compared"] == 2 and cards["median_abs"] > 0
    text = report.report(report.coverage(tmp_path / "history.sqlite3"), found)
    agreeing, cards_part = text.split("## Agreement")[1].split("## Cards")
    goals_line = next(line for line in agreeing.splitlines() if line.startswith("| 5 "))
    assert "0.167" in goals_line
    assert "| 80 " in cards_part and "| 80 " not in agreeing


def test_rows_already_fetched_for_retired_markets_keep_their_names():
    """The backfill fetched the 8 markets that left the list on 21 Dec before then; the report still names them."""
    from Scripts.ops import oddspapi_history_report as report

    assert report.BET_NAMES[105] == "Home team's goals, first half" and report.BET_NAMES[11] == "Highest-scoring half"
    assert report.BET_NAMES[81] == "Cards handicap"
