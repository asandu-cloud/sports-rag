"""Past chances for the new markets (tracker D158, plan 2026-12-18-priced-like-this-new-markets task 2).

Priced like this compares tonight's bet with past matches where the same bet was priced like tonight. Today's five
markets price a past match from a model; the new markets have none, so a past match's chance is that bet's own price
before kickoff, made a chance as the card makes one (``new_markets.options``: power margin removal, the median of at
least two bookmakers, half lines only).

``Index/priced_markets.sqlite3``, table ``chances``: one row per finished past match and new-market bet, with the
match's date, season, competition and teams, the chance, and the result (``won``, ``lost`` or ``void``; a bet the
grader cannot settle is left out). Two sources: phase 0's price table (API-Football's bookmakers, from 6 Oct 2026),
which wins where both price a match, and the OddsPapi backfill (plan 2, from 1 Jan 2026). A result is the price
table's own where it graded the bet, else ``market_results.grade`` on the stored match. Built whole into a new file and
swapped in, so a reader always has a whole file.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from .. import new_markets
from . import market_results, oddspapi_history, price_table

DEFAULT_PATH = price_table.ROOT / "Index" / "priced_markets.sqlite3"
SCHEMA = """
CREATE TABLE chances (fixture_id INTEGER NOT NULL, date TEXT NOT NULL, season INTEGER, competition TEXT,
    home_id INTEGER, away_id INTEGER, home TEXT, away TEXT, market TEXT NOT NULL, side TEXT NOT NULL, line REAL,
    chance REAL NOT NULL, result TEXT NOT NULL);
CREATE INDEX chances_market ON chances (market, date);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
_RESULT = {"won": "won", "lost": "lost", "void": "void", "push": "void"}  # half lines only: no half results
COLUMNS = ("fixture_id", "date", "season", "competition", "home_id", "away_id", "home", "away", "market", "side",
           "line", "chance", "result")


def _price_table_rows(path: Path) -> Dict[int, Dict[str, Any]]:
    """Each built match's new-market rows and the results it graded, by fixture id."""
    if not Path(path).exists():
        return {}
    bets = ", ".join(map(str, sorted(new_markets.BET_IDS)))
    found: Dict[int, Dict[str, Any]] = {}
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        for fixture_id, book, bet_id, selection, line, price in db.execute(
                f"SELECT p.fixture_id, k.name, p.bet_id, p.selection, p.line, p.price FROM prices p "
                f"JOIN books k USING (book_id) WHERE p.player IS NULL AND p.bet_id IN ({bets})"):
            found.setdefault(fixture_id, {"rows": [], "results": {}})["rows"].append(
                {"bookmaker": book, "bet_id": bet_id, "selection": selection, "line": line, "price": price})
        has_results = db.execute("SELECT 1 FROM sqlite_master WHERE name = 'results'").fetchone()
        if has_results:
            for fixture_id, bet_id, selection, line, result in db.execute(
                    f"SELECT fixture_id, bet_id, selection, line, result FROM results "
                    f"WHERE player IS NULL AND bet_id IN ({bets})"):
                if fixture_id in found:
                    found[fixture_id]["results"][(bet_id, selection, line)] = result
    return found


def _oddspapi_rows(path: Path) -> Dict[int, Dict[str, Any]]:
    if not Path(path).exists():
        return {}
    bets = ", ".join(map(str, sorted(new_markets.BET_IDS)))
    found: Dict[int, Dict[str, Any]] = {}
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'prices'").fetchone():
            return {}
        for fixture_id, book, bet_id, selection, line, price in db.execute(
                f"SELECT fixture_id, book, bet_id, selection, line, price FROM prices WHERE bet_id IN ({bets})"):
            found.setdefault(fixture_id, {"rows": [], "results": {}})["rows"].append(
                {"bookmaker": book, "bet_id": bet_id, "selection": selection, "line": line, "price": price})
    return found


def stored_matches(fixture_ids: Iterable[int], *, gate=None, session_factory=None) -> Dict[int, Dict[str, Any]]:
    """Each match's date, season, competition and teams, with ``market_results.stored_matches``'s facts, by its
    API-Football id, read inside the gate."""
    from sqlalchemy import select
    from sqlalchemy.orm import aliased

    from ..db import get_sessionmaker
    from ..models import Competition, Fixture, Season, Team
    from .refresh_coordination import data_access

    ids = sorted({int(i) for i in fixture_ids})
    if not ids:
        return {}
    home, away = aliased(Team), aliased(Team)
    found: Dict[int, Dict[str, Any]] = {}
    with (gate or data_access)(), (session_factory or get_sessionmaker())() as session:
        for row in session.execute(
                select(Fixture.api_football_id, Fixture.kickoff_utc, Season.year, Competition.code,
                       home.api_football_id.label("home_id"), home.name.label("home"),
                       away.api_football_id.label("away_id"), away.name.label("away"))
                .join(Season, Season.id == Fixture.season_id).join(Competition, Competition.id == Fixture.competition_id)
                .join(home, home.id == Fixture.home_team_id).join(away, away.id == Fixture.away_team_id)
                .where(Fixture.api_football_id.in_(ids))):
            found[row.api_football_id] = {
                "date": row.kickoff_utc.date().isoformat() if row.kickoff_utc else None, "season": row.year,
                "competition": row.code, "home_id": row.home_id, "away_id": row.away_id, "home": row.home,
                "away": row.away}
    facts = market_results.stored_matches(ids, gate=gate, session_factory=session_factory)
    return {i: {**meta, **facts.get(i, {})} for i, meta in found.items()}


def _rows_for(fixture_id: int, source: Mapping[str, Any], match: Mapping[str, Any]) -> List[tuple]:
    status = match.get("status")
    if status not in market_results.FINAL | market_results.VOID or not match.get("date"):
        return []  # not finished (extra time settles nothing here either): nothing to learn yet
    out = []
    by_market = new_markets.options(source["rows"], home=str(match.get("home") or "Home"),
                                    away=str(match.get("away") or "Away"))
    for market, options in by_market.items():
        for option in options:
            bet = new_markets.bet_of(option)
            stored = source["results"].get(bet)
            result = _RESULT.get(stored or market_results.grade(*bet, None, match))
            if result is None:
                continue
            out.append((fixture_id, match["date"], match.get("season"), match.get("competition"), match.get("home_id"),
                        match.get("away_id"), match.get("home"), match.get("away"), market, option["side"],
                        option["line"], option["chance"], result))
    return out


def build(path: Path = DEFAULT_PATH, *, price_table_path: Path = price_table.DEFAULT_PATH,
          oddspapi_path: Path = oddspapi_history.DEFAULT_PATH, gate=None,
          loader: Optional[Callable[[List[int]], Mapping[int, Mapping[str, Any]]]] = None,
          now: Optional[datetime] = None) -> Dict[str, Any]:
    """Write the whole file anew and swap it in; returns ``{matches, rows, sources, since}``."""
    from_table, from_papi = _price_table_rows(price_table_path), _oddspapi_rows(oddspapi_path)
    sources = {fixture_id: ("price_table", data) for fixture_id, data in from_table.items()}
    for fixture_id, data in from_papi.items():
        sources.setdefault(fixture_id, ("oddspapi", data))  # the price table wins where both price a match
    matches = (loader or (lambda ids: stored_matches(ids, gate=gate)))(sorted(sources)) if sources else {}
    rows, used = [], {"price_table": 0, "oddspapi": 0}
    for fixture_id, (name, data) in sorted(sources.items()):
        found = _rows_for(fixture_id, data, matches.get(fixture_id) or {})
        if found:
            used[name] += 1
            rows.extend(found)
    since = min((r[1] for r in rows), default=None)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.new")
    try:
        with closing(sqlite3.connect(temporary)) as db:
            db.executescript(SCHEMA)
            db.executemany(f"INSERT INTO chances VALUES ({', '.join('?' * len(COLUMNS))})", rows)
            stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
            db.executemany("INSERT INTO meta VALUES (?, ?)",
                           [("built_at", stamp), ("rows", str(len(rows))), ("since", since or ""),
                            ("price_table_matches", str(used["price_table"])), ("oddspapi_matches", str(used["oddspapi"]))])
            db.commit()
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {"matches": sum(used.values()), "rows": len(rows), "sources": used, "since": since}


def read(path: Path, market: str) -> List[Dict[str, Any]]:
    """One market's past chances, oldest first; [] while the file is not built."""
    if not Path(path).exists():
        return []
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute("SELECT * FROM chances WHERE market = ? ORDER BY date, fixture_id, rowid",
                                            (market,))]


def since(path: Path) -> Optional[str]:
    """The earliest match date in the file, or None."""
    if not Path(path).exists():
        return None
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        row = db.execute("SELECT value FROM meta WHERE key = 'since'").fetchone()
    return row[0] or None if row else None
