"""Update the dashboard's file from platform.db: read only (``mode=ro``), inside the data gate, short statements.

A match is logged once it is over, from its last read evaluated before its own kickoff (either stage; an
``unavailable`` read carries no prices and is passed over), so a postponed match logs the read for its new date.
Read JSON (~0.7 MB each) is fetched ``BATCH`` at a time, each batch under its own gate, so the refresh can take
the gate between batches; a busy gate ends the update and keeps what it wrote.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Dict, Iterable, List

from Scripts.data_platform import fair_prices as fp, new_markets, read_json_codec, recommendations, scorecard
from Scripts.data_platform.calibration_data import _time
from Scripts.data_platform.services import home_wins
from Scripts.data_platform.services.market_results import half_time_and_cards
from Scripts.data_platform.services.refresh_coordination import RefreshBusy, data_access

from . import store

FINISHED = ("FT", "AET", "PEN")
SCAN = 500   # match_reads metadata rows per statement
BATCH = 20   # read JSON per gate hold
CHUNK = 200  # ids per IN (...) statement


def _platform(path):
    return closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10))


def _iso(value):
    moment = _time(value)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ") if moment else None


def _chunks(items: Iterable, size: int = CHUNK):
    items = list(items)
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _marks(size: int) -> str:
    return ",".join("?" * size)


def _candidates(db, done) -> Dict[str, dict]:
    """Each finished match not yet logged: its last usable read before its kickoff."""
    reads, last = {}, 0
    while chunk := db.execute("SELECT rowid, fixture_api_id, evaluated_at, status, league, home_team, away_team "
                              "FROM match_reads WHERE rowid > ? ORDER BY rowid LIMIT ?", (last, SCAN)).fetchall():
        last = chunk[-1][0]
        for row in chunk:
            if str(row[1]) not in done and row[3] != "unavailable" and str(row[1]).isdigit():
                reads.setdefault(str(row[1]), []).append(row)
    best = {}
    for ids in _chunks(reads):
        for api_id, kickoff, status in db.execute(
                f"SELECT api_football_id, kickoff_utc, status FROM fixtures WHERE api_football_id IN ({_marks(len(ids))}) "
                f"AND status IN ({_marks(len(FINISHED))})", [int(i) for i in ids] + list(FINISHED)):
            cut = _time(kickoff)
            usable = [r for r in reads[str(api_id)] if cut and _time(r[2]) and _time(r[2]) < cut]
            if usable:
                row = max(usable, key=lambda r: (_time(r[2]), r[0]))
                best[str(api_id)] = {"rowid": row[0], "read_at": _iso(row[2]), "league": row[4], "home": row[5],
                                     "away": row[6], "kickoff": _iso(kickoff), "status": status}
    return best


def _read_json(db, ids: List[int]) -> Dict[int, dict]:
    return {rowid: read_json_codec.loads(raw) for rowid, raw in db.execute(
        f"SELECT rowid, read_json FROM match_reads WHERE rowid IN ({_marks(len(ids))})", ids)}


def _store_read(conn, fixture_api_id: str, match: dict, read: dict, now: datetime, priced_check=None) -> int:
    results = read.get("canonical_results") or []
    keep = None
    if recommendations.priced(results):  # D162: the Most likely the site showed, only bets Priced like this backs
        fixture = {"event_id": fixture_api_id, "league": match["league"], "home_team": match["home"],
                   "away_team": match["away"], "kickoff": match["kickoff"]}
        keep = priced_check(fixture) if priced_check else _priced_check(fixture, now)
    picks = recommendations.block(results, selections=[], metrics={}, prices_as_of=match["read_at"],
                                  keep=keep)["most_likely"]
    with conn:
        conn.execute(
            "INSERT INTO matches (fixture_api_id, league, home, away, kickoff, status, read_id, read_at, logged_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (fixture_api_id) DO UPDATE SET league = excluded.league, "
            "home = excluded.home, away = excluded.away, kickoff = excluded.kickoff, status = excluded.status, "
            "read_id = excluded.read_id, read_at = excluded.read_at, logged_at = excluded.logged_at",
            (fixture_api_id, match["league"], match["home"], match["away"], match["kickoff"], match["status"],
             match["rowid"], match["read_at"], _iso(now.isoformat())))
        conn.executemany(
            "INSERT OR IGNORE INTO most_likely (fixture_api_id, position, market, side, line, label, chance, "
            "typical_price, version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(fixture_api_id, position, p["market"], p["side"], p.get("line"), p["label"], p["chance"],
              p.get("typical_price"), recommendations.VERSION) for position, p in enumerate(picks)])
    return len(picks)


FACT_COLUMNS = ("status", "home_goals", "away_goals", "corners_home", "corners_away", "yellow_home", "yellow_away",
                "red_home", "red_away", "sot_home", "sot_away", *store.EVENT_COLUMNS)


def _facts(db, ids: List[str]) -> Dict[str, dict]:
    """Score, status and both teams' corners, cards and shots on target per match (API-Football id), with the
    half-time score and the cards on Spix's count when the match's events give them."""
    found, internal, events, minutes = {}, {}, {}, {}
    for api_id, fixture_id, kickoff, status, home_goals, away_goals in db.execute(
            f"SELECT api_football_id, id, kickoff_utc, status, home_goals, away_goals FROM fixtures "
            f"WHERE api_football_id IN ({_marks(len(ids))})", [int(i) for i in ids]):
        found[str(api_id)] = {"kickoff": _iso(kickoff), "status": status, "home_goals": home_goals,
                              "away_goals": away_goals}
        internal[fixture_id] = str(api_id)
    if internal:
        for fixture_id, is_home, corners, shots_on, yellow, red in db.execute(
                f"SELECT fixture_id, is_home, corners, shots_on, yellow_cards, red_cards FROM fixture_team_stats "
                f"WHERE fixture_id IN ({_marks(len(internal))})", list(internal)):
            end = "home" if is_home else "away"
            found[internal[fixture_id]].update({f"corners_{end}": corners, f"sot_{end}": shots_on,
                                                f"yellow_{end}": yellow, f"red_{end}": red})
        for fixture_id, raw in db.execute(
                f"SELECT fixture_id, raw_json FROM fixture_match_events "
                f"WHERE fixture_id IN ({_marks(len(internal))}) ORDER BY fixture_id, event_index", list(internal)):
            events.setdefault(fixture_id, []).append(json.loads(raw) if raw else {})
        for fixture_id, player, played in db.execute(
                f"SELECT s.fixture_id, p.api_football_id, s.minutes FROM fixture_player_stats s "
                f"JOIN players p ON p.id = s.player_id WHERE s.fixture_id IN ({_marks(len(internal))})", list(internal)):
            minutes.setdefault(fixture_id, {})[player] = played
        for fixture_id, home, away in db.execute(
                f"SELECT f.id, h.api_football_id, a.api_football_id FROM fixtures f "
                f"JOIN teams h ON h.id = f.home_team_id JOIN teams a ON a.id = f.away_team_id "
                f"WHERE f.id IN ({_marks(len(internal))})", list(internal)):
            match = found[internal[fixture_id]]
            played = minutes.get(fixture_id, {})
            bookings = {"booked": {team: (match.get(f"yellow_{end}"), match.get(f"red_{end}"))
                                   for team, end in ((home, "home"), (away, "away"))},
                        "unused": {player for player, value in played.items() if not value}
                        if any(played.values()) else set()}
            extra = half_time_and_cards(events.get(fixture_id), home=home, away=away, home_goals=match["home_goals"],
                                        away_goals=match["away_goals"], bookings=bookings)
            match["ht_home"], match["ht_away"] = extra["ht"] or (None, None)
            match["cards_home"], match["cards_away"] = extra["cards"] or (None, None)
    return found


def _store_facts(conn, fixture_api_id: str, facts: dict) -> None:
    values = [facts.get(column) for column in FACT_COLUMNS]
    with conn:
        if conn.execute("SELECT 1 FROM matches WHERE fixture_api_id = ?", (fixture_api_id,)).fetchone():
            conn.execute(f"UPDATE matches SET {', '.join(f'{c} = ?' for c in FACT_COLUMNS)} WHERE fixture_api_id = ?",
                         values + [fixture_api_id])
            return
        pick = conn.execute("SELECT league, home, away, kickoff FROM value_picks WHERE fixture_api_id = ? LIMIT 1",
                            (fixture_api_id,)).fetchone()
        conn.execute(f"INSERT INTO matches (fixture_api_id, league, home, away, kickoff, {', '.join(FACT_COLUMNS)}) "
                     f"VALUES (?, ?, ?, ?, ?, {_marks(len(FACT_COLUMNS))})",
                     [fixture_api_id, pick["league"] if pick else None, pick["home"] if pick else None,
                      pick["away"] if pick else None, facts.get("kickoff") or (pick["kickoff"] if pick else None)]
                     + values)


def _new_market_outcome(pick, match):
    """A new market's pick (D158), graded as the home page's reel grades it, else which fact it waits for."""
    pick, facts = dict(pick), dict(match)
    for key in ("ht", "cards"):
        pair = facts.get(f"{key}_home"), facts.get(f"{key}_away")
        facts[key] = None if None in pair else pair
    outcome = home_wins.grade(pick, facts)
    if outcome is not None:
        return outcome, None
    if facts.get("home_goals") is None or facts.get("away_goals") is None:
        return None, "score not in yet"
    waits = next((name for name in ("corners", "cards") if name in pick["market"]), "half-time score")
    return None, f"{waits} not in yet"


def _outcome(pick, match):
    """(outcome, None) for a graded Most likely pick, else (None, why it waits)."""
    if match["status"] in ("AET", "PEN"):
        return None, "extra time"  # the stored score includes extra time; these markets settle on 90 minutes
    if match["status"] != "FT":
        return None, "not final"
    if pick["market"] in {**new_markets.MARKETS, **new_markets.RETIRED}:
        return _new_market_outcome(pick, match)
    if pick["market"] == "corners":
        if match["corners_home"] is None or match["corners_away"] is None:
            return None, "corners not in yet"
        total = match["corners_home"] + match["corners_away"]
        won = total > pick["line"] if pick["side"] == "over" else total < pick["line"]
    elif match["home_goals"] is None or match["away_goals"] is None:
        return None, "score not in yet"
    else:
        won = recommendations.wins({"market": pick["market"], "side": pick["side"], "line": pick["line"]},
                                   match["home_goals"], match["away_goals"])
    return ("hit" if won else "miss"), None


def grade(conn, platform_path, *, now: datetime, gate=data_access) -> dict:
    """Refresh the facts of every match with an ungraded Most likely pick or a Value pick still settling, then
    grade the Most likely picks."""
    out = {"graded": 0, "pending": 0, "skipped_busy": False}
    ids = {row[0] for row in conn.execute("SELECT DISTINCT fixture_api_id FROM most_likely WHERE outcome IS NULL")}
    ids |= {row[0] for row in conn.execute(
        "SELECT DISTINCT v.fixture_api_id FROM value_picks v LEFT JOIN matches m USING (fixture_api_id) "
        "WHERE m.fixture_api_id IS NULL OR m.status IS NULL OR m.status NOT IN ('FT', 'AET', 'PEN') "
        "OR m.corners_home IS NULL OR m.corners_away IS NULL OR v.outcome IS NULL")}
    try:
        for chunk in _chunks(sorted(i for i in ids if str(i).isdigit())):
            with gate(), _platform(platform_path) as db:
                facts = _facts(db, chunk)
            for fixture_api_id, values in facts.items():
                _store_facts(conn, fixture_api_id, values)
    except RefreshBusy:
        out["skipped_busy"] = True
    graded_at = _iso(now.isoformat())
    with conn:
        for pick in conn.execute("SELECT p.rowid, p.*, m.status, m.home_goals, m.away_goals, m.corners_home, "
                                 "m.corners_away, m.ht_home, m.ht_away, m.cards_home, m.cards_away "
                                 "FROM most_likely p JOIN matches m USING (fixture_api_id) "
                                 "WHERE p.outcome IS NULL").fetchall():
            outcome, reason = _outcome(pick, pick)
            conn.execute("UPDATE most_likely SET outcome = ?, pending_reason = ?, graded_at = ? WHERE rowid = ?",
                         (outcome, reason, graded_at if outcome else None, pick["rowid"]))
            out["graded" if outcome else "pending"] += 1
    return out


_PRICED = None


def _priced_check(fixture: dict, now: datetime):
    """The website's Priced like this check for one match (D162), its service made once."""
    global _PRICED
    if _PRICED is None:
        from Scripts.data_platform.services.pick_evidence_service import PricedPickEvidence
        _PRICED = PricedPickEvidence()
    return _PRICED.check_for(fixture, now=now)


def log_most_likely(conn, platform_path, *, now: datetime, gate=data_access, priced_check=None) -> dict:
    """Log the Most likely of every finished match not logged yet; ``skipped_busy`` when the refresh held the gate.
    ``priced_check`` (D162) defaults to the website's."""
    out = {"logged": 0, "picks": 0, "skipped_busy": False}
    done = {row[0] for row in conn.execute("SELECT fixture_api_id FROM matches WHERE read_id IS NOT NULL")}
    try:
        with gate(), _platform(platform_path) as db:
            todo = _candidates(db, done)
        for batch in _chunks(sorted(todo, key=lambda f: (todo[f]["kickoff"], f)), BATCH):
            with gate(), _platform(platform_path) as db:
                reads = _read_json(db, [todo[f]["rowid"] for f in batch])
            for fixture_api_id in batch:
                match = todo[fixture_api_id]
                out["picks"] += _store_read(conn, fixture_api_id, match, reads.get(match["rowid"]) or {}, now,
                                            priced_check)
                out["logged"] += 1
    except RefreshBusy:
        out["skipped_busy"] = True
    return out


VALUE_START = date(2026, 11, 1)  # stage 4 went live 3 Nov
TOTALS = {"goals": "goals", "corners": "corners", "cards": "cards", "sot": "shots on target"}
VALUE_COLUMNS = ("selection_key", "fixture_api_id", "kickoff", "league", "home", "away", "market", "side", "line",
                 "label", "pick", "odds", "bookmaker", "said", "outcome", "actual_result", "published_at")


def value_label(market, side, line, home, away, pick) -> str:
    """A Value pick in the layer's words; the engine's own pick text when the side is not one the layer names."""
    side = str(side or "").lower() if market != "spreads" else side
    if market in TOTALS and side in ("over", "under") and line is not None:
        return f"{side.capitalize()} {float(line):g} {TOTALS[market]}"
    if market == "moneyline" and side in ("home", "away", "draw"):
        return "Draw" if side == "draw" else f"{home if side == 'home' else away} to win"
    if market == "btts" and side in ("yes", "no"):
        return "Both teams to score" if side == "yes" else "Not both teams to score"
    if market == "spreads" and line is not None:
        team = {fp.norm(home): home, fp.norm(away): away}.get(fp.norm(side or ""))
        if team:
            return f"{team} {recommendations._signed(float(line))}"
    return pick or ""


def _stage_4(row) -> bool:
    switches = (row.get("tracking") or {}).get("engine_switches") or {}
    return switches.get("SPIX_SELECTION_POLICY") == "market_value"


def _value_window(conn, today: date) -> int:
    """Days back to ask for: a day before the oldest unsettled pick's publication (or the newest pick's, once all
    are settled), so outcomes keep updating and new picks arrive without reading the whole history."""
    oldest, newest = conn.execute(
        "SELECT MIN(CASE WHEN outcome IS NULL THEN published_at END), MAX(published_at) FROM value_picks").fetchone()
    moment = _time(oldest or newest)
    start = moment.date() - timedelta(days=1) if moment else VALUE_START
    return max(0, (today - start).days)


def platform_path() -> Path:
    """The database the data gate guards (the same ``DATABASE_URL`` the jobs use)."""
    from sqlalchemy.engine import make_url
    from Scripts.data_platform import config
    return Path(make_url(config.SETTINGS.database_url).database).resolve()


@contextmanager
def _read_only_session(path):
    """A repository session on ``platform.db`` opened ``mode=ro``: it can read, and any write fails."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    engine = create_engine(f"sqlite:///file:{path}?mode=ro&uri=true", future=True, connect_args={"timeout": 10})
    try:
        with Session(engine) as session:
            yield session
            session.rollback()
    finally:
        engine.dispose()


def _recent_published(days, platform=None, *, gate=data_access):
    """The scorecard's published rows for the last ``days`` days, through a read-only connection, inside the gate."""
    from Scripts.data_platform.repositories.predictions import PredictionRepository
    repository = PredictionRepository(session_factory=partial(_read_only_session, platform or platform_path()))
    with gate():
        return repository.get_recent(days=days, published_only=True, publication_scope="all", limit=10 ** 6)


def log_value(conn, *, load_rows=_recent_published, today: date) -> dict:
    """Store stage 4's published Value picks, each selection once (its first publication), with its outcome."""
    rows = scorecard.cohort([r for r in load_rows(_value_window(conn, today)) if _stage_4(r)], "selections")
    values = [(r["selection_key"], str(r.get("fixture_id")), _iso(r.get("kickoff")), r.get("league"),
               r.get("home_team"), r.get("away_team"), r.get("market"), r.get("side"), r.get("line"),
               value_label(r.get("market"), r.get("side"), r.get("line"), r.get("home_team"), r.get("away_team"),
                           r.get("pick")),
               r.get("pick"), r.get("odds"), r.get("bookmaker"), r.get("model_prob"), r.get("outcome"),
               r.get("actual_result"), _iso(r.get("published_at"))) for r in rows if r.get("selection_key")]
    with conn:
        conn.executemany(
            f"INSERT INTO value_picks ({', '.join(VALUE_COLUMNS)}) VALUES ({_marks(len(VALUE_COLUMNS))}) "
            f"ON CONFLICT (selection_key) DO UPDATE SET "
            f"{', '.join(f'{c} = excluded.{c}' for c in VALUE_COLUMNS[1:])}", values)
    return {"picks": len(values)}
