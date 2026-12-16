"""D144: the Fixtures tab's prices from the odds archive, frozen at the last update before kickoff."""
from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
import zlib

import pytest

KICKOFF = "2026-12-02T19:30:00+00:00"


def book(name, home, draw, away, over=None, under=None, yes=None, no=None, corners=None):
    bets = [{"id": 1, "name": "Match Winner", "values": [{"value": "Home", "odd": str(home)},
                                                         {"value": "Draw", "odd": str(draw)},
                                                         {"value": "Away", "odd": str(away)}]}]
    if over:
        bets.append({"id": 5, "values": [{"value": "Over 2.5", "odd": str(over)}, {"value": "Under 2.5", "odd": str(under)},
                                         {"value": "Over 3.5", "odd": "3.1"}, {"value": "Under 3.5", "odd": "1.35"}]})
    if yes:
        bets.append({"id": 8, "values": [{"value": "Yes", "odd": str(yes)}, {"value": "No", "odd": str(no)}]})
    if corners:
        bets.append({"id": 45, "values": [{"value": f"{side} {line}", "odd": str(odd)}
                                          for line, pair in corners.items() for side, odd in zip(("Over", "Under"), pair)]})
    return {"id": zlib.crc32(name.encode()) % 100_000, "name": name, "bets": bets}  # stable: hash() varies per run


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "odds.sqlite3"
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE raw_bodies(sha256 TEXT PRIMARY KEY, body_gzip BLOB NOT NULL);
        CREATE TABLE requests(id TEXT PRIMARY KEY, requested_at TEXT NOT NULL, raw_sha256 TEXT);
        CREATE TABLE fixture_snapshots(request_id TEXT NOT NULL, ordinal INTEGER NOT NULL, fixture_id INTEGER,
            kickoff_utc TEXT, source_updated_at TEXT, quote_count INTEGER NOT NULL, PRIMARY KEY(request_id, ordinal));""")
    count = {"n": 0}

    def add(updated_at, fixtures, quotes=1):
        count["n"] += 1
        body = json.dumps({"response": [{"fixture": {"id": fid}, "bookmakers": books} for fid, books in fixtures.items()]})
        sha = hashlib.sha256(body.encode()).hexdigest()
        db.execute("INSERT OR IGNORE INTO raw_bodies VALUES (?, ?)", (sha, gzip.compress(body.encode())))
        rid = f"r{count['n']}"
        db.execute("INSERT INTO requests VALUES (?, ?, ?)", (rid, updated_at, sha))
        for ordinal, fid in enumerate(fixtures):
            db.execute("INSERT INTO fixture_snapshots VALUES (?, ?, ?, ?, ?, ?)",
                       (rid, ordinal, fid, KICKOFF, updated_at, quotes))
        db.commit()
    add("2026-11-28T10:00:00+00:00", {99: [book("A", 1.70, 3.9, 5.0), book("B", 1.66, 4.0, 5.2)]})
    add("2026-12-02T18:00:15+00:00", {99: [book("A", 1.60, 4.4, 5.0, 1.52, 2.54, 1.55, 2.30, {"9.5": (1.70, 2.10), "10.5": (1.95, 1.85)}),
                                           book("B", 1.65, 4.67, 5.29, 1.55, 2.60, 1.62, 2.38, {"10.5": (1.90, 1.90)}),
                                           book("C", 1.62, 4.5, 5.1)],
                                      77: [book("A", 2.0, 3.5, 3.6)]})
    add("2026-12-02T20:10:00+00:00", {99: [book("A", 9.0, 9.0, 9.0)]})  # in play: never counts
    add("2026-12-02T18:30:00+00:00", {99: []}, quotes=0)  # no quotes: skipped
    db.close()
    from data_platform.services.fixture_prices import Archive
    return Archive(path)


def test_the_row_price_is_the_last_update_before_kickoff_middle_and_best(archive):
    block = archive.day_prices([{"event_id": "99", "kickoff": KICKOFF}], now_iso="2026-12-03T09:00:00+00:00")["99"]
    assert block["as_of"] == "2026-12-02T18:00:15+00:00" and block["frozen"] is True
    assert block["home"] == {"middle": 1.62, "best": 1.65, "books": 3}
    assert block["away"] == {"middle": 5.1, "best": 5.29, "books": 3}


def test_before_kickoff_the_latest_update_counts_and_nothing_is_frozen(archive):
    block = archive.day_prices([{"event_id": "77", "kickoff": KICKOFF}], now_iso="2026-12-02T19:00:00+00:00")["77"]
    assert block["frozen"] is False and block["draw"]["middle"] == 3.5


def test_a_match_with_no_archived_price_is_left_out(archive):
    assert archive.day_prices([{"event_id": "5", "kickoff": KICKOFF}], now_iso="2026-12-03T09:00:00+00:00") == {}


def test_the_panel_has_four_markets_with_the_first_price_and_a_history(archive):
    prices = archive.match_prices("99", KICKOFF, now_iso="2026-12-03T09:00:00+00:00")
    markets = prices["markets"]
    assert markets["result"]["home"]["first"] == 1.68 and markets["result"]["home"]["first_at"] == "2026-11-28T10:00:00+00:00"
    assert markets["goals"]["line"] == 2.5 and markets["goals"]["over"]["middle"] == 1.535
    assert markets["btts"]["yes"]["best"] == 1.62
    assert markets["corners"]["line"] == 10.5 and markets["corners"]["over"]["books"] == 2  # most books quote 10.5
    assert [point["at"] for point in prices["history"]] == ["2026-11-28T10:00:00+00:00", "2026-12-02T18:00:15+00:00"]
    assert prices["history"][-1]["home"] == 1.62 and prices["frozen"] is True


def test_history_keeps_ten_evenly_spaced_points(tmp_path):
    from data_platform.services.fixture_prices import spaced
    assert spaced(list(range(40)), 10) == [0, 4, 9, 13, 17, 22, 26, 30, 35, 39]
    assert spaced([1, 2], 10) == [1, 2]


def test_last_books_before_kickoff_ignores_in_play_updates(archive):
    books = archive.last_books_before(99, KICKOFF)
    assert len(books) == 3 and books[0]["corners"] == {"9.5": {"over": 1.70, "under": 2.10},
                                                       "10.5": {"over": 1.95, "under": 1.85}}
    assert archive.last_books_before(12345, KICKOFF) == []
