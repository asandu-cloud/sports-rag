"""Owner dashboard (D67): the Most likely log and the Value picks, read from platform.db, kept in its own file."""
import json
import sqlite3
from contextlib import nullcontext
from datetime import date, datetime, timezone

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

from Scripts.data_platform.models import Base
from Scripts.data_platform.services.refresh_coordination import RefreshBusy
from Scripts.ops.owner_dashboard import store, sync

NOW = datetime(2026, 11, 4, 12, 0, tzinfo=timezone.utc)
HOME, AWAY = "Lyon", "Lens"


def option(key, side, point, odds, book, team=None):
    return {"market_key": key, "side": side, "team": team, "point": point, "odds": odds, "bookmaker": book}


def result(group, options):
    return {"market": {"group": group, "key": group}, "fixture": {"home_team": HOME, "away_team": AWAY},
            "projection": {"value": 2.9, "components": {}}, "decision": {"status": "no_bet"},
            "context": {"decision_audit": {"input_options": options, "candidates": []}}}


def priced_read():
    """Two books price Over/Under 2.5 goals: Over 2.5 at about 64% is the read's one Most likely pick."""
    goals = [option("totals", side, 2.5, odds, book) for book, pair in {"A": (1.50, 2.60), "B": (1.48, 2.65)}.items()
             for side, odds in zip(("over", "under"), pair)]
    return {"canonical_results": [result("goals", goals)], "selections": []}


def unpriced_read():
    return {"canonical_results": [result("goals", [option("totals", "over", 2.5, 1.5, "A")])], "selections": []}


@pytest.fixture()
def platform(tmp_path):
    path = tmp_path / "platform.db"
    Base.metadata.create_all(create_engine(f"sqlite:///{path}"))
    return path


def add_fixture(path, api_id, kickoff, status="FT", home_goals=2, away_goals=1):
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO fixtures (api_football_id, competition_id, season_id, home_team_id, away_team_id, "
                   "kickoff_utc, status, home_goals, away_goals, created_at, updated_at) "
                   "VALUES (?, 1, 1, 1, 2, ?, ?, ?, ?, ?, ?)",
                   (api_id, kickoff, status, home_goals, away_goals, kickoff, kickoff))


def add_read(path, api_id, evaluated_at, kickoff, read, *, stage="pre_match", status="recommended"):
    with sqlite3.connect(path) as db:
        version = db.execute("SELECT count(*) + 1 FROM match_reads WHERE fixture_api_id = ? AND stage = ?",
                             (str(api_id), stage)).fetchone()[0]
        cursor = db.execute(
            "INSERT INTO match_reads (read_key, fixture_api_id, league, home_team, away_team, kickoff, stage, version, "
            "status, thesis, input_snapshot_id, pipeline_version, evaluated_at, read_json, created_at, updated_at) "
            "VALUES (?, ?, 'Ligue1', ?, ?, ?, ?, ?, ?, '', 's', 'p', ?, ?, ?, ?)",
            (f"{api_id}-{evaluated_at}", str(api_id), HOME, AWAY, kickoff, stage, version, status, evaluated_at,
             json.dumps(read), evaluated_at, evaluated_at))
        return cursor.lastrowid


@pytest.fixture()
def conn(tmp_path):
    return store.connect(tmp_path / "owner_dashboard.db")


def test_a_finished_match_logs_the_most_likely_of_its_last_read_before_kickoff_once(platform, conn):
    add_fixture(platform, 101, "2026-11-03 20:00:00.000000")
    add_read(platform, 101, "2026-11-03 10:00:00.000000", "2026-11-03T20:00:00Z", unpriced_read())
    last = add_read(platform, 101, "2026-11-03 18:00:00.000000", "2026-11-03T20:00:00Z", priced_read(),
                    stage="confirmed_lineups")
    add_read(platform, 101, "2026-11-03 21:00:00.000000", "2026-11-03T20:00:00Z", unpriced_read())  # after kickoff
    assert sync.log_most_likely(conn, platform, now=NOW, gate=nullcontext) == {
        "logged": 1, "picks": 1, "skipped_busy": False}
    match = conn.execute("SELECT * FROM matches").fetchone()
    assert (match["fixture_api_id"], match["read_id"], match["home"], match["league"]) == ("101", last, HOME, "Ligue1")
    pick = conn.execute("SELECT * FROM most_likely").fetchone()
    assert (pick["market"], pick["side"], pick["line"], pick["label"]) == ("goals", "over", 2.5, "Over 2.5 goals")
    assert 0.6 < pick["chance"] < 0.7 and pick["version"] == "recommendations.v1" and pick["outcome"] is None
    assert sync.log_most_likely(conn, platform, now=NOW, gate=nullcontext)["logged"] == 0  # logged once


def test_a_match_not_over_waits_and_a_postponed_one_logs_its_new_read(platform, conn):
    add_fixture(platform, 102, "2026-11-04 20:00:00.000000", status="NS")
    add_read(platform, 102, "2026-11-04 09:00:00.000000", "2026-11-04T20:00:00Z", priced_read())
    add_fixture(platform, 103, "2026-11-02 18:00:00.000000", status="PST")
    add_read(platform, 103, "2026-10-25 09:00:00.000000", "2026-10-25T18:00:00Z", priced_read())  # first date
    assert sync.log_most_likely(conn, platform, now=NOW, gate=nullcontext)["logged"] == 0
    with sqlite3.connect(platform) as db:  # played on the new date
        db.execute("UPDATE fixtures SET status = 'FT' WHERE api_football_id = 103")
    new = add_read(platform, 103, "2026-11-02 12:00:00.000000", "2026-11-02T18:00:00Z", priced_read())
    assert sync.log_most_likely(conn, platform, now=NOW, gate=nullcontext)["logged"] == 1
    assert conn.execute("SELECT read_id FROM matches WHERE fixture_api_id = '103'").fetchone()[0] == new


def test_an_unavailable_read_is_not_the_one_logged(platform, conn):
    add_fixture(platform, 104, "2026-11-03 20:00:00.000000")
    kept = add_read(platform, 104, "2026-11-03 12:00:00.000000", "2026-11-03T20:00:00Z", priced_read())
    add_read(platform, 104, "2026-11-03 19:00:00.000000", "2026-11-03T20:00:00Z", {"canonical_results": []},
             status="unavailable")
    sync.log_most_likely(conn, platform, now=NOW, gate=nullcontext)
    assert conn.execute("SELECT read_id FROM matches").fetchone()[0] == kept


def test_a_read_with_no_priced_market_marks_the_match_seen_with_no_picks(platform, conn, monkeypatch):
    add_fixture(platform, 105, "2026-11-03 20:00:00.000000")
    add_read(platform, 105, "2026-11-03 12:00:00.000000", "2026-11-03T20:00:00Z", unpriced_read())
    assert sync.log_most_likely(conn, platform, now=NOW, gate=nullcontext) == {
        "logged": 1, "picks": 0, "skipped_busy": False}
    fetched = []
    real = sync._read_json
    monkeypatch.setattr(sync, "_read_json", lambda db, ids: fetched.append(ids) or real(db, ids))
    assert sync.log_most_likely(conn, platform, now=NOW, gate=nullcontext)["logged"] == 0
    assert fetched == []  # its read is never fetched again


def test_a_busy_gate_stops_the_update_and_keeps_what_it_wrote(platform, conn):
    for n in range(25):
        add_fixture(platform, 200 + n, "2026-11-03 20:00:00.000000")
        add_read(platform, 200 + n, "2026-11-03 12:00:00.000000", "2026-11-03T20:00:00Z", priced_read())
    entries = []

    def gate():  # the scan, then the first batch of 20, then the refresh takes the gate
        entries.append(1)
        if len(entries) == 3:
            raise RefreshBusy("refresh running")
        return nullcontext()
    assert sync.log_most_likely(conn, platform, now=NOW, gate=gate) == {
        "logged": 20, "picks": 20, "skipped_busy": True}
    assert sync.log_most_likely(conn, platform, now=NOW, gate=nullcontext)["logged"] == 5


def add_team_stats(path, api_id, *, is_home, corners, shots_on=4, yellow=2, red=0):
    with sqlite3.connect(path) as db:
        fixture = db.execute("SELECT id FROM fixtures WHERE api_football_id = ?", (api_id,)).fetchone()[0]
        db.execute("INSERT INTO fixture_team_stats (fixture_id, team_id, opponent_team_id, is_home, corners, shots_on, "
                   "yellow_cards, red_cards, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'x', 'x')",
                   (fixture, 1 if is_home else 2, 2 if is_home else 1, is_home, corners, shots_on, yellow, red))


def log_pick(conn, api_id, market, side, line, position=0):
    with conn:
        conn.execute("INSERT OR IGNORE INTO matches (fixture_api_id, league, home, away, read_id) "
                     "VALUES (?, 'Ligue1', ?, ?, 1)", (str(api_id), HOME, AWAY))
        conn.execute("INSERT INTO most_likely (fixture_api_id, position, market, side, line, label, chance, version) "
                     "VALUES (?, ?, ?, ?, ?, 'x', 0.6, 'recommendations.v1')", (str(api_id), position, market, side, line))


def outcomes(conn, api_id):
    return {(r["market"], r["side"], r["line"]): (r["outcome"], r["pending_reason"]) for r in conn.execute(
        "SELECT * FROM most_likely WHERE fixture_api_id = ?", (str(api_id),))}


def test_goal_markets_grade_from_the_score_and_corners_from_both_teams(platform, conn):
    add_fixture(platform, 301, "2026-11-03 20:00:00.000000", home_goals=2, away_goals=1)
    add_team_stats(platform, 301, is_home=True, corners=6, shots_on=5, yellow=1, red=1)
    add_team_stats(platform, 301, is_home=False, corners=5, shots_on=3, yellow=3)
    picks = [("goals", "over", 2.5), ("btts", "no", None), ("moneyline", "home", None), ("spreads", "home", -0.5),
             ("corners", "over", 9.5), ("corners", "under", 9.5)]
    for position, (market, side, line) in enumerate(picks):
        log_pick(conn, 301, market, side, line, position)
    assert sync.grade(conn, platform, now=NOW, gate=nullcontext) == {"graded": 6, "pending": 0, "skipped_busy": False}
    assert outcomes(conn, 301) == {
        ("goals", "over", 2.5): ("hit", None), ("btts", "no", None): ("miss", None),
        ("moneyline", "home", None): ("hit", None), ("spreads", "home", -0.5): ("hit", None),
        ("corners", "over", 9.5): ("hit", None), ("corners", "under", 9.5): ("miss", None)}
    facts = conn.execute("SELECT * FROM matches WHERE fixture_api_id = '301'").fetchone()
    assert (facts["status"], facts["home_goals"], facts["away_goals"]) == ("FT", 2, 1)
    assert (facts["corners_home"], facts["corners_away"], facts["sot_home"], facts["sot_away"]) == (6, 5, 5, 3)
    assert (facts["yellow_home"], facts["yellow_away"], facts["red_home"], facts["red_away"]) == (1, 3, 1, 0)


def test_extra_time_and_missing_corners_stay_pending_and_grade_when_the_corners_arrive(platform, conn):
    add_fixture(platform, 302, "2026-11-03 20:00:00.000000", status="AET")
    log_pick(conn, 302, "goals", "over", 2.5)
    add_fixture(platform, 303, "2026-11-03 20:00:00.000000")
    add_team_stats(platform, 303, is_home=True, corners=6)
    log_pick(conn, 303, "corners", "over", 9.5)
    assert sync.grade(conn, platform, now=NOW, gate=nullcontext)["pending"] == 2
    assert outcomes(conn, 302) == {("goals", "over", 2.5): (None, "extra time")}
    assert outcomes(conn, 303) == {("corners", "over", 9.5): (None, "corners not in yet")}
    add_team_stats(platform, 303, is_home=False, corners=3)
    assert sync.grade(conn, platform, now=NOW, gate=nullcontext)["graded"] == 1
    assert outcomes(conn, 303) == {("corners", "over", 9.5): ("miss", None)}


def test_a_value_picks_match_gets_its_facts_without_a_most_likely_log(platform, conn):
    add_fixture(platform, 304, "2026-11-03 20:00:00.000000", home_goals=0, away_goals=0)
    add_team_stats(platform, 304, is_home=True, corners=4)
    add_team_stats(platform, 304, is_home=False, corners=7)
    with conn:
        conn.execute("INSERT INTO value_picks (selection_key, fixture_api_id, kickoff, league, home, away, market) "
                     "VALUES ('k', '304', '2026-11-03T20:00:00Z', 'EPL', 'Everton', 'Coventry', 'corners')")
    sync.grade(conn, platform, now=NOW, gate=nullcontext)
    facts = conn.execute("SELECT * FROM matches WHERE fixture_api_id = '304'").fetchone()
    assert (facts["home"], facts["league"], facts["corners_home"], facts["corners_away"], facts["read_id"]) == (
        "Everton", "EPL", 4, 7, None)


def value_row(key, *, rec_id=1, role="initial", policy="market_value", outcome=None, actual=None, market="corners",
              side="under", line=10.0, pick="Under 10", home="Everton", away="Coventry", published="2026-11-03T09:00:00Z"):
    return {"selection_key": key, "recommendation_id": rec_id, "publication_role": role, "fixture_id": "401",
            "kickoff": "2026-11-06T20:00:00Z", "league": "EPL", "home_team": home, "away_team": away,
            "market": market, "side": side, "line": line, "pick": pick, "odds": 1.7, "bookmaker": "Pinnacle",
            "model_prob": 0.618, "outcome": outcome, "actual_result": actual, "published_at": published,
            "tracking": {"engine_switches": {"SPIX_SELECTION_POLICY": policy}}}


def test_only_stage_4_picks_each_selection_once_and_outcomes_update(conn):
    asked = []
    rows = [value_row("a", rec_id=1), value_row("a", rec_id=2, role="amendment"),
            value_row("legacy", policy="legacy"), value_row("old", policy=None)]
    load = lambda days: asked.append(days) or rows
    assert sync.log_value(conn, load_rows=load, today=date(2026, 11, 4)) == {"picks": 1}
    stored = conn.execute("SELECT * FROM value_picks").fetchall()
    assert [(r["selection_key"], r["label"], r["said"], r["outcome"]) for r in stored] == [
        ("a", "Under 10 corners", 0.618, None)]
    rows[0] = value_row("a", rec_id=1, outcome="hit", actual=8.0)
    sync.log_value(conn, load_rows=load, today=date(2026, 11, 7))
    assert [tuple(r) for r in conn.execute("SELECT outcome, actual_result FROM value_picks")] == [("hit", 8.0)]
    assert asked == [3, 5]  # from 1 Nov, then from the unsettled pick published 3 Nov, a day early


def test_once_every_pick_is_settled_the_window_starts_at_the_newest_pick(conn):
    asked = []
    rows = [value_row("a", outcome="miss", published="2026-11-05T09:00:00Z")]
    sync.log_value(conn, load_rows=lambda days: asked.append(days) or rows, today=date(2026, 11, 20))
    sync.log_value(conn, load_rows=lambda days: asked.append(days) or rows, today=date(2026, 11, 20))
    assert asked == [19, 16]  # 1 Nov, then 4 Nov (a day before the newest pick), never the whole history


def test_value_labels_use_the_layers_words():
    assert sync.value_label("spreads", "As Roma", -1.5, "AS Roma", "Sassuolo", "As Roma -1.5") == "AS Roma −1.5"
    assert sync.value_label("corners", "under", 10.0, "Everton", "Coventry", "Under 10") == "Under 10 corners"
    assert sync.value_label("moneyline", "away", None, "Lyon", "Lens", "Away") == "Lens to win"
    assert sync.value_label("cards", "over", 4.5, "Lyon", "Lens", "Over 4.5") == "Over 4.5 cards"
    assert sync.value_label("sot", "under", 8.5, "Lyon", "Lens", "Under 8.5") == "Under 8.5 shots on target"
    assert sync.value_label("spreads", "Lens B", 0.5, "Lyon", "Lens", "Lens B 0.5") == "Lens B 0.5"


def test_value_picks_are_read_inside_the_gate_through_a_read_only_connection(platform):
    entered = []
    gate = lambda: entered.append(1) or nullcontext()
    assert sync._recent_published(3, platform, gate=gate) == [] and entered == [1]
    with sync._read_only_session(platform) as session:
        with pytest.raises(OperationalError, match="readonly"):
            session.execute(text("CREATE TABLE written (a INTEGER)"))
    assert "written" not in {row[0] for row in sqlite3.connect(platform).execute("SELECT name FROM sqlite_master")}


def test_new_market_picks_grade_or_wait():
    """D158: a full-time catalogue pick is graded; a half, corners or cards pick waits with a reason, never an error."""
    from Scripts.ops.owner_dashboard import report, sync
    from Scripts.data_platform import new_markets

    match = {"status": "FT", "home_goals": 1, "away_goals": 1, "corners_home": 5, "corners_away": 4}
    assert sync._outcome({"market": "double_chance", "side": "home_draw", "line": None}, match) == ("hit", None)
    assert sync._outcome({"market": "away_goals", "side": "over", "line": 1.5}, match) == ("miss", None)
    outcome, reason = sync._outcome({"market": "h1_goals", "side": "over", "line": 0.5}, match)
    assert outcome is None and reason
    assert sync._outcome({"market": "cards", "side": "over", "line": 4.5}, match)[0] is None
    for market, side, line in (("cards_spreads", "home", -0.5), ("home_cards", "over", 1.5),
                               ("away_cards", "under", 2.5), ("highest_half", "first", None),
                               ("h1_btts", "yes", None), ("h2_away_goals", "over", 0.5)):  # the last 3 retired 21 Dec
        outcome, reason = sync._outcome({"market": market, "side": side, "line": line}, match)
        assert outcome is None and reason, market
    assert all(name in report.MARKETS for name in new_markets.MARKETS)
    assert report.MARKETS["h1_goals"] == "Goals in the first half"


def add_events(path, api_id, events, home=(1, 41), away=(2, 42)):
    """Events as API-Football gives them, and both teams with their API ids."""
    with sqlite3.connect(path) as db:
        for team_id, api_team in (home, away):
            db.execute("INSERT OR IGNORE INTO teams (id, api_football_id, name, created_at, updated_at) "
                       "VALUES (?, ?, ?, '2026-11-01', '2026-11-01')", (team_id, api_team, f"Team {team_id}"))
        fixture_id = db.execute("SELECT id FROM fixtures WHERE api_football_id = ?", (api_id,)).fetchone()[0]
    from sqlalchemy.orm import Session
    from Scripts.data_platform.models import FixtureEvent
    with Session(create_engine(f"sqlite:///{path}")) as session:
        for index, event in enumerate(events):
            session.add(FixtureEvent(fixture_id=fixture_id, event_index=index,
                                     raw_json=event, fetched_at=NOW))
        session.commit()


def event(minute, kind, detail, team, player):
    return {"time": {"elapsed": minute, "extra": None}, "type": kind, "detail": detail, "team": {"id": team},
            "player": {"id": player}, "assist": {"id": None}}


def test_cards_half_and_team_corner_picks_grade_once_the_events_are_stored(platform, conn):
    """27 Dec: the half-time score and the cards come from the match's events."""
    add_fixture(platform, 310, "2026-11-03 20:00:00.000000", home_goals=2, away_goals=0)
    add_team_stats(platform, 310, is_home=True, corners=6)
    add_team_stats(platform, 310, is_home=False, corners=4)
    for position, pick in enumerate([("cards", "over", 2.5), ("h1_goals", "under", 0.5), ("home_corners", "over", 6.5),
                                     ("home_cards", "over", 1.0)]):
        log_pick(conn, 310, *pick, position)
    sync.grade(conn, platform, now=NOW, gate=nullcontext)
    assert outcomes(conn, 310) == {("cards", "over", 2.5): (None, "cards not in yet"),
                                   ("h1_goals", "under", 0.5): (None, "half-time score not in yet"),
                                   ("home_corners", "over", 6.5): ("miss", None),
                                   ("home_cards", "over", 1.0): (None, "cards not in yet")}
    add_events(platform, 310, [event(20, "Card", "Yellow Card", 41, 1), event(30, "Goal", "Normal Goal", 41, 2),
                               event(60, "Card", "Red Card", 42, 3), event(70, "Goal", "Normal Goal", 41, 2)])
    assert sync.grade(conn, platform, now=NOW, gate=nullcontext)["graded"] == 3
    assert outcomes(conn, 310) == {("cards", "over", 2.5): ("hit", None), ("h1_goals", "under", 0.5): ("miss", None),
                                   ("home_corners", "over", 6.5): ("miss", None),
                                   ("home_cards", "over", 1.0): ("push", None)}


def test_an_older_dashboard_file_gains_the_new_columns(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE matches (fixture_api_id TEXT PRIMARY KEY, status TEXT)")
        db.execute("INSERT INTO matches VALUES ('1', 'FT')")
    for _ in range(2):
        row = store.connect(path).execute("SELECT * FROM matches").fetchone()
        assert (row["status"], row["ht_home"], row["ht_away"], row["cards_home"], row["cards_away"]) == (
            "FT", None, None, None, None)


# ---- Most likely only with Priced like this (D162) -------------------------------------------------------------------

def switched(read, **switches):
    for r in read["canonical_results"]:
        r.setdefault("context", {})["engine_switches"] = {"version": "engine-switches.v1", **switches}
    return read


def test_a_priced_read_logs_only_the_picks_its_check_backs(platform, conn):
    add_fixture(platform, 101, "2026-11-03 20:00:00.000000")
    add_fixture(platform, 102, "2026-11-03 20:00:00.000000")
    add_read(platform, 101, "2026-11-03 18:00:00.000000", "2026-11-03T20:00:00Z",
             switched(priced_read(), SPIX_MOST_LIKELY_PRICED="on"))
    add_read(platform, 102, "2026-11-03 18:00:00.000000", "2026-11-03T20:00:00Z", priced_read())
    asked = []

    def priced_check(fixture):
        asked.append(fixture)
        return lambda option, options: False  # nothing backed

    assert sync.log_most_likely(conn, platform, now=NOW, gate=nullcontext, priced_check=priced_check) == {
        "logged": 2, "picks": 1, "skipped_busy": False}  # 101 logs none, 102 (no switch) its one pick
    assert [f["event_id"] for f in asked] == ["101"]
    assert asked[0] == {"event_id": "101", "league": "Ligue1", "home_team": HOME, "away_team": AWAY,
                        "kickoff": asked[0]["kickoff"]} and asked[0]["kickoff"].startswith("2026-11-03")
    assert [r[0] for r in conn.execute("SELECT fixture_api_id FROM most_likely")] == ["102"]


def test_the_default_check_is_the_websites_service(platform, conn, monkeypatch):
    asked = []

    class Service:
        def check_for(self, fixture, *, now):
            asked.append((fixture["event_id"], now))
            return "unavailable"

    monkeypatch.setattr(sync, "_PRICED", Service())
    add_fixture(platform, 101, "2026-11-03 20:00:00.000000")
    add_read(platform, 101, "2026-11-03 18:00:00.000000", "2026-11-03T20:00:00Z",
             switched(priced_read(), SPIX_MOST_LIKELY_PRICED="on"))
    assert sync.log_most_likely(conn, platform, now=NOW, gate=nullcontext)["picks"] == 0
    assert asked == [("101", NOW)]
