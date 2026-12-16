"""Spix's picks phase 0, task 2 (D156): every bookmaker's price before kickoff, for every bet, from the archive."""
from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
from datetime import datetime, timezone

from Scripts.tests.data_platform.test_fixture_prices import KICKOFF, archive  # noqa: F401  (the archive fixture)

AFTER = datetime(2026, 12, 3, tzinfo=timezone.utc)


def rows(path, fixture_id):
    from data_platform.services import price_table

    return price_table.read(path, fixture_id)


def test_names_and_times_live_once_per_match_not_per_price(archive, tmp_path):  # noqa: F811
    from data_platform.services import price_table

    out = tmp_path / "prices.sqlite3"
    price_table.build(out, archive_path=archive.path, now=AFTER)
    with sqlite3.connect(out) as db:
        columns = [r[1] for r in db.execute("pragma table_info(prices)")]
    assert columns == ["fixture_id", "book_id", "bet_id", "selection", "line", "player", "price"]


def test_last_price_before_kickoff_per_book_and_value(archive, tmp_path):  # noqa: F811
    from data_platform.services import price_table

    out = tmp_path / "prices.sqlite3"
    counts = price_table.build(out, archive_path=archive.path, now=AFTER)
    assert counts["fixtures"] == 2
    found = rows(out, 99)
    assert {r["bookmaker"] for r in found} == {"A", "B", "C"}
    home = {r["bookmaker"]: r["price"] for r in found if r["bet_id"] == 1 and r["selection"] == "Home"}
    assert home == {"A": 1.60, "B": 1.65, "C": 1.62}
    assert {r["updated_at"] for r in found} == {"2026-12-02T18:00:15+00:00"}
    over = [r for r in found if r["bookmaker"] == "A" and r["bet_id"] == 45 and r["selection"] == "Over"]
    assert sorted(r["line"] for r in over) == [9.5, 10.5]
    assert all(r["kickoff_utc"] == KICKOFF for r in found)


def test_updates_after_kickoff_are_left_out(archive, tmp_path):  # noqa: F811
    from data_platform.services import price_table

    out = tmp_path / "prices.sqlite3"
    price_table.build(out, archive_path=archive.path, now=AFTER)
    assert 9.0 not in {r["price"] for r in rows(out, 99)}


def small_archive(path, bets, kickoff=KICKOFF, updated="2026-12-02T18:00:00+00:00"):
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE raw_bodies(sha256 TEXT PRIMARY KEY, body_gzip BLOB NOT NULL);
        CREATE TABLE requests(id TEXT PRIMARY KEY, requested_at TEXT NOT NULL, raw_sha256 TEXT);
        CREATE TABLE fixture_snapshots(request_id TEXT NOT NULL, ordinal INTEGER NOT NULL, fixture_id INTEGER,
            kickoff_utc TEXT, source_updated_at TEXT, quote_count INTEGER NOT NULL, PRIMARY KEY(request_id, ordinal));""")
    body = json.dumps({"response": [{"fixture": {"id": 5}, "bookmakers": [{"id": 8, "name": "Bet365", "bets": bets}]}]})
    sha = hashlib.sha256(body.encode()).hexdigest()
    db.execute("INSERT INTO raw_bodies VALUES (?, ?)", (sha, gzip.compress(body.encode())))
    db.execute("INSERT INTO requests VALUES ('r1', ?, ?)", (updated, sha))
    db.execute("INSERT INTO fixture_snapshots VALUES ('r1', 0, 5, ?, ?, 3)", (kickoff, updated))
    db.commit(); db.close()
    return path


def test_lines_and_players_are_parsed(tmp_path):
    from data_platform.services import price_table

    bets = [{"id": 4, "name": "Asian Handicap", "values": [{"value": "Home -1.25", "odd": "4.40"}]},
            {"id": 240, "name": "Home Player Shots", "values": [{"value": "Adrian Benedyczak - 1", "odd": "1.14"}]},
            {"id": 92, "name": "Anytime Goal Scorer", "values": [{"value": "Ibrahim Sabra", "odd": "3.00"}]},
            {"id": 93, "name": "First Goal Scorer", "values": [{"value": "No Goalscorer", "odd": "12.00"}]},
            {"id": 38, "name": "Exact Goals Number", "values": [{"value": 0, "odd": "10.00"}]},
            {"id": 12, "name": "Double Chance", "values": [{"value": "Home/Draw", "odd": "1.44"},
                                                           {"value": "Away", "odd": "not a price"}]}]
    out = tmp_path / "prices.sqlite3"
    price_table.build(out, archive_path=small_archive(tmp_path / "a.sqlite3", bets), now=AFTER)
    found = {(r["bet_id"], r["selection"], r["line"], r["player"]): r["price"] for r in rows(out, 5)}
    assert found == {(4, "Home", -1.25, None): 4.40, (240, "Over", 0.5, "Adrian Benedyczak"): 1.14,
                     (92, "Yes", None, "Ibrahim Sabra"): 3.00, (93, "No Goalscorer", None, None): 12.00,
                     (38, "0", None, None): 10.00, (12, "Home/Draw", None, None): 1.44}


def test_finished_fixtures_are_not_rebuilt_and_future_ones_wait(tmp_path):
    from data_platform.services import price_table

    bets = [{"id": 1, "name": "Match Winner", "values": [{"value": "Home", "odd": "2.0"}]}]
    source = small_archive(tmp_path / "a.sqlite3", bets)
    out = tmp_path / "prices.sqlite3"
    before = datetime(2026, 12, 2, 19, tzinfo=timezone.utc)
    assert price_table.build(out, archive_path=source, now=before)["fixtures"] == 0  # not kicked off yet
    assert price_table.build(out, archive_path=source, now=AFTER)["fixtures"] == 1
    assert price_table.build(out, archive_path=source, now=AFTER)["fixtures"] == 0
    assert len(rows(out, 5)) == 1


def test_a_postponed_match_waits_for_its_new_kickoff(tmp_path):
    """Final review: a match moved to a later date is priced before its new kickoff, not frozen at the old one."""
    from data_platform.services import price_table

    old, new = "2026-12-02T19:30:00+00:00", "2026-12-16T19:30:00+00:00"
    source = small_archive(tmp_path / "a.sqlite3", [{"id": 1, "name": "Match Winner",
                                                     "values": [{"value": "Home", "odd": "2.0"}]}], kickoff=old,
                           updated="2026-12-02T18:00:00+00:00")
    body = json.dumps({"response": [{"fixture": {"id": 5}, "bookmakers": [{"id": 8, "name": "Bet365", "bets": [
        {"id": 1, "name": "Match Winner", "values": [{"value": "Home", "odd": "2.4"}]}]}]}]})
    sha = hashlib.sha256(body.encode()).hexdigest()
    with sqlite3.connect(source) as db:
        db.execute("INSERT INTO raw_bodies VALUES (?, ?)", (sha, gzip.compress(body.encode())))
        db.execute("INSERT INTO requests VALUES ('r2', '2026-12-10T12:00:00+00:00', ?)", (sha,))
        db.execute("INSERT INTO fixture_snapshots VALUES ('r2', 0, 5, ?, '2026-12-10T12:00:00+00:00', 3)", (new,))
    out = tmp_path / "prices.sqlite3"
    assert price_table.build(out, archive_path=source, now=datetime(2026, 12, 12, tzinfo=timezone.utc))["fixtures"] == 0
    assert price_table.build(out, archive_path=source, now=datetime(2026, 12, 17, tzinfo=timezone.utc))["fixtures"] == 1
    (row,) = rows(out, 5)
    assert (row["price"], row["kickoff_utc"]) == (2.4, new)
