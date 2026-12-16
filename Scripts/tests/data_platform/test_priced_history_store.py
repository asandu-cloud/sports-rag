"""Priced like this (D156): the past-prices file, built from football-data and swapped in whole."""
import sqlite3

import pytest

from data_platform import priced_history
from data_platform.services import priced_history_store as store

FD_SCHEMA = """
CREATE TABLE matches (id INTEGER PRIMARY KEY, file TEXT, div TEXT, competition TEXT, season INTEGER, match_date TEXT,
  kickoff_time TEXT, home_name TEXT, away_name TEXT, home_team_api_id INTEGER, away_team_api_id INTEGER,
  fixture_api_id INTEGER, link_status TEXT, fthg INTEGER, ftag INTEGER, ftr TEXT, hthg INTEGER, htag INTEGER, htr TEXT,
  hs INTEGER, as_ INTEGER, hst INTEGER, ast INTEGER, hf INTEGER, af INTEGER, hc INTEGER, ac INTEGER, hy INTEGER,
  ay INTEGER, hr INTEGER, ar INTEGER, referee TEXT);
CREATE TABLE odds (match_id INTEGER, market TEXT, bookmaker TEXT, closing INTEGER, selection TEXT, line REAL,
  price REAL, source_column TEXT, suspect INTEGER);
"""


def add_match(db, match_id, season, *, book, prices=True, competition="EPL"):
    db.execute("insert into matches (id, competition, season, match_date, home_name, away_name, home_team_api_id,"
               " away_team_api_id, fthg, ftag, hc, ac) values (?, ?, ?, ?, 'Home FC', 'Away FC', 40, 52, 2, 1, 6, 4)",
               (match_id, competition, season, f"{season}-10-0{match_id % 9 + 1}"))
    rows = [("1x2", "home", None, 1.8), ("1x2", "draw", None, 3.6), ("1x2", "away", None, 4.6),
            ("ou25", "over", None, 1.85), ("ou25", "under", None, 1.95), ("ah", "home", -0.5, 1.82),
            ("ah", "away", -0.5, 2.02)]
    if not prices:
        rows = [r for r in rows if r[0] != "1x2"]
    for market, selection, line, price in rows:
        db.execute("insert into odds values (?, ?, ?, 0, ?, ?, ?, '', 0)", (match_id, market, book, selection, line, price))
        db.execute("insert into odds values (?, ?, 'Pinnacle', 0, ?, ?, ?, '', 0)",
                   (match_id, market, selection, line, price * 1.5))  # another book, never read


@pytest.fixture
def football_data(tmp_path):
    path = tmp_path / "football_data.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript(FD_SCHEMA)
        add_match(db, 1, 2024, book="Market average")
        add_match(db, 2, 2024, book="Market average", prices=False)
        add_match(db, 3, 2018, book="BetBrain average")
        add_match(db, 4, 2019, book="BetBrain average")  # the wrong average for 2019: no prices read
    return path


def test_football_data_rows_fit_and_left_out(football_data):
    rows = {r["match_key"]: r for r in store.football_data_rows(football_data)}
    clean = rows["fd:1"]
    assert clean["home_mean"] > clean["away_mean"] > 0 and clean["fit_error"] <= priced_history.MAX_FIT_ERROR
    assert (clean["date"], clean["season"], clean["competition"], clean["home_id"], clean["away_id"]) == (
        "2024-10-02", "2024/25", "EPL", 40, 52)
    assert (clean["home_goals"], clean["away_goals"], clean["corners"]) == (2, 1, 10)
    assert rows["fd:2"]["home_mean"] is None  # no 1X2


def test_bookmaker_by_season(football_data):
    rows = {r["match_key"]: r for r in store.football_data_rows(football_data)}
    assert rows["fd:3"]["home_mean"] is not None  # 2018 reads BetBrain average
    assert rows["fd:4"]["home_mean"] is None      # 2019 reads only the market average


def test_build_is_atomic_and_reuses_football_data_part(football_data, tmp_path, monkeypatch):
    out = tmp_path / "priced_history.sqlite3"
    counts = store.build(out, football_data=football_data)
    assert counts["football_data"] == 4 and counts["fitted"] == 2 and counts["left_out"] == 2
    rows = store.read(out)
    assert len(rows) == 4 and all(r["corners_over"] == {} for r in rows)
    assert {"home_mean", "away_mean", "home_goals", "corners", "competition"} <= set(rows[0])

    def refit(*_):
        raise AssertionError("refitted although football-data did not change")

    monkeypatch.setattr(store.priced_history, "fit", refit)
    assert store.build(out, football_data=football_data)["fitted"] == 2
    assert not list(tmp_path.glob("*.tmp"))


def test_build_keeps_fresh_rows_and_corners_lines(football_data, tmp_path):
    out = tmp_path / "priced_history.sqlite3"
    fresh = {"source": "platform", "match_key": "af:9001", "date": "2026-11-29", "season": "2026/27",
             "competition": "EPL", "home_id": 40, "away_id": 52, "home": "Home FC", "away": "Away FC",
             "home_goals": 0, "away_goals": 0, "corners": 11, "home_mean": 1.3, "away_mean": 1.0, "fit_error": 0.0,
             "corners_over": {8.5: 0.71, 9.5: 0.58}}
    assert store.build(out, football_data=football_data, fresh_rows=[fresh])["platform"] == 1
    found = next(r for r in store.read(out) if r["date"] == "2026-11-29")
    assert found["corners_over"] == {8.5: 0.71, 9.5: 0.58} and found["corners"] == 11


def test_read_ignores_unknown_schema(tmp_path):  # Review Focus 3
    path = tmp_path / "priced_history.sqlite3"
    assert store.read(path) == []
    with sqlite3.connect(path) as db:
        db.execute("create table meta (key text primary key, value text)")
        db.execute("insert into meta values ('schema', 'other')")
    assert store.read(path) == []


def test_cli_priced_history_prints_counts(football_data, tmp_path, monkeypatch, capsys):
    from data_platform import cli

    monkeypatch.setattr(store, "FOOTBALL_DATA", football_data)
    out = tmp_path / "ph.sqlite3"
    assert cli.main(["priced-history", "--football-data-only", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "[priced-history]" in printed and "4 football-data matches" in printed and out.exists()



def _api_book(name, home, draw, away, over, under, ah_home, ah_away):
    return {"id": hash(name) % 1000, "name": name, "bets": [
        {"id": 1, "name": "Match Winner", "values": [{"value": "Home", "odd": str(home)},
                                                     {"value": "Draw", "odd": str(draw)},
                                                     {"value": "Away", "odd": str(away)}]},
        {"id": 5, "name": "Goals Over/Under", "values": [{"value": "Over 2.5", "odd": str(over)},
                                                         {"value": "Under 2.5", "odd": str(under)}]},
        {"id": 4, "name": "Asian Handicap", "values": [{"value": "Home -0.5", "odd": str(ah_home)},
                                                       {"value": "Away -0.5", "odd": str(ah_away)}]}]}


class FakeRepository:
    def __init__(self, gate_state=None):
        self.gate_state = gate_state

    def _check(self):
        assert self.gate_state is None or self.gate_state["inside"], "read outside the refresh gate"

    def finished(self, *, after_season, competitions, with_kickoff=False):
        self._check()
        assert after_season == 2025 and with_kickoff
        return [{"event_id": "1001", "date": "2026-10-10", "kickoff": "2026-10-10T15:00:00+00:00",
                 "season": "2026/27", "competition": "EPL", "home_id": 40, "away_id": 52, "home": "Liverpool",
                 "away": "Crystal Palace", "home_goals": 2, "away_goals": 1, "corners": 10},
                {"event_id": "1002", "date": "2026-10-11", "kickoff": "2026-10-11T15:00:00+00:00",
                 "season": "2026/27", "competition": "EPL", "home_id": 52, "away_id": 65, "home": "Crystal Palace",
                 "away": "Nottingham Forest", "home_goals": 0, "away_goals": 0, "corners": None}]

    def final_payloads(self, event_ids):
        self._check()
        books = [_api_book("A", 1.50, 4.30, 6.20, 1.80, 2.00, 1.55, 2.45),
                 _api_book("B", 1.52, 4.20, 6.00, 1.83, 1.97, 1.57, 2.40)]
        return {"1001": {"response": [{"fixture": {"id": 1001}, "bookmakers": books}]}}


class FakeArchive:
    def last_books_before(self, event_id, kickoff):
        assert kickoff == {1001: "2026-10-10T15:00:00+00:00", 1002: "2026-10-11T15:00:00+00:00"}[event_id]
        if event_id != 1001:
            return []
        return [{"corners": {"8.5": {"over": 1.36, "under": 3.10}, "9.5": {"over": 1.70, "under": 2.10}}},
                {"corners": {"8.5": {"over": 1.38, "under": 3.00}}}]


def test_platform_rows_fit_from_snapshot_and_corners_lines():
    rows = {r["match_key"]: r for r in store.platform_rows(repository=FakeRepository(), archive=FakeArchive(),
                                                            after_season=2025)}
    played = rows["af:1001"]
    assert played["source"] == "platform" and played["home_mean"] > played["away_mean"] > 0
    assert played["fit_error"] <= priced_history.MAX_FIT_ERROR
    assert set(played["corners_over"]) == {8.5}  # 9.5 has one book only
    assert played["corners_over"][8.5] == pytest.approx(priced_history.corners_over_chance(
        FakeArchive().last_books_before(1001, "2026-10-10T15:00:00+00:00"), 8.5))
    unpriced = rows["af:1002"]
    assert unpriced["home_mean"] is None and unpriced["corners_over"] == {} and unpriced["corners"] is None


def test_platform_rows_read_inside_gate():
    from contextlib import contextmanager

    state = {"inside": False}

    @contextmanager
    def gate():
        state["inside"] = True
        try:
            yield
        finally:
            state["inside"] = False

    rows = store.platform_rows(repository=FakeRepository(state), archive=FakeArchive(), after_season=2025, gate=gate)
    assert len(rows) == 2 and not state["inside"]
