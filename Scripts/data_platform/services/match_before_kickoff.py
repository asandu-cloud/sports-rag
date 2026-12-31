"""Each match as it stood before kickoff (Spix's picks phase 0, task 4; tracker D156).

For every match in the price table that has kicked off, table ``matches`` in the same file keeps:
- the league, both teams' API-Football ids and the referee (as the platform database names them);
- the line-ups from the live job's archive (task 1): when both elevens were first named, and the last version seen
  before kickoff (none for matches before the archive started, 16 Dec);
- the read the board showed at kickoff (``home_wins.shown_at_kickoff``, D70): its id, when it was evaluated, its
  figures (metrics and fair prices), Most likely, Value and every market's options with their chances. A read
  evaluated after kickoff is never kept;
- in ``hidden_picks``, today's picks and those of the rule by price from that read (D181), when it kept signals. A table of
  its own, so a release from before it can still write ``matches``.

A match is written once, the first time a build sees it after kickoff. Leagues without public reads get a row with
no read. Its own table, never ``platform.db``.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from .price_table import DEFAULT_PATH, _at

ROOT = Path(__file__).resolve().parents[3]
LINEUPS = ROOT / "Index" / "lineups.sqlite3"
SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (fixture_id INTEGER PRIMARY KEY, kickoff_utc TEXT NOT NULL, league TEXT,
    home_id INTEGER, away_id INTEGER, referee TEXT, lineups_named_at TEXT, sides_json TEXT, last_read_id INTEGER,
    last_read_at TEXT, figures_json TEXT, most_likely_json TEXT, value_json TEXT, markets_json TEXT,
    built_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS hidden_picks (fixture_id INTEGER PRIMARY KEY, read_id INTEGER NOT NULL, picks_json TEXT NOT NULL);
"""


def _lineups(path: Path, fixture_id: int, kickoff: datetime) -> Optional[tuple]:
    """``(first named at, last sides before kickoff)`` from the line-up archive, read only."""
    if not Path(path).exists():
        return None
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)) as db:
        rows = db.execute("SELECT seen_at, sides_json FROM lineups WHERE event_id = ? ORDER BY version",
                          (str(fixture_id),)).fetchall()
    before = [(seen, sides) for seen, sides in rows if seen and _at(seen) < kickoff]
    return (before[0][0], before[-1][1]) if before else None


def _evaluated(card: Mapping[str, Any]) -> Optional[str]:
    return (card.get("provenance") or {}).get("evaluated_at") or card.get("created_at")


def build(path: Path = DEFAULT_PATH, *, load_cards: Callable[[List[date], datetime], Iterable[Mapping[str, Any]]],
          load_fixtures: Callable[[List[int]], Mapping[int, Mapping[str, Any]]], lineups_path: Path = LINEUPS,
          now: Optional[datetime] = None) -> Dict[str, int]:
    """Add every built match that has kicked off and has no row yet; returns ``{matches, with_read, with_lineups}``."""
    now = now or datetime.now(timezone.utc)
    added = {"matches": 0, "with_read": 0, "with_lineups": 0}
    with closing(sqlite3.connect(str(path))) as db:
        db.executescript(SCHEMA)
        due = [(fixture_id, kickoff) for fixture_id, kickoff in db.execute(
            "SELECT fixture_id, kickoff_utc FROM built WHERE fixture_id NOT IN (SELECT fixture_id FROM matches) "
            "ORDER BY kickoff_utc, fixture_id") if _at(kickoff) <= now]
        if not due:
            return added
        days = sorted({_at(kickoff).date() for _, kickoff in due})
        cards: Dict[str, Mapping[str, Any]] = {}
        for item in load_cards(days, now) or ():
            cards[str((item.get("fixture") or {}).get("event_id"))] = item
        info = load_fixtures([fixture_id for fixture_id, _ in due]) or {}
        stamp = now.isoformat()
        for fixture_id, kickoff in due:
            start = _at(kickoff)
            item = cards.get(str(fixture_id))
            evaluated = _evaluated(item) if item else None
            if item is not None and (not evaluated or _at(evaluated) >= start):
                item = None  # never a read made after kickoff
            block = (item or {}).get("recommendations") or {}
            lineups = _lineups(lineups_path, fixture_id, start)
            facts = info.get(fixture_id) or {}
            with db:
                db.execute("INSERT INTO matches VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                    fixture_id, kickoff, facts.get("league"), facts.get("home_id"), facts.get("away_id"),
                    facts.get("referee"), lineups[0] if lineups else None, lineups[1] if lineups else None,
                    item.get("id") if item else None, evaluated if item else None,
                    json.dumps({"metrics": item.get("metrics"), "fair_prices": item.get("fair_prices")})
                    if item else None,
                    json.dumps(block.get("most_likely") or []) if item else None,
                    json.dumps(block.get("value") or []) if item else None,
                    json.dumps(block.get("markets") or []) if item else None, stamp))
                if item and item.get("shadow"):
                    db.execute("INSERT OR REPLACE INTO hidden_picks VALUES (?, ?, ?)", (fixture_id, item["id"], json.dumps(item["shadow"])))
            added["matches"] += 1
            added["with_read"] += item is not None
            added["with_lineups"] += lineups is not None
    return added


def stored_fixtures(fixture_ids: Sequence[int], *, session_factory=None, gate=None) -> Dict[int, Dict[str, Any]]:
    """League code, both teams' API-Football ids and the referee for each match, in one short read inside the gate."""
    from sqlalchemy import select
    from sqlalchemy.orm import aliased

    from ..db import get_sessionmaker
    from ..models import Competition, Fixture, Team
    from .refresh_coordination import data_access

    ids = sorted({int(i) for i in fixture_ids})
    if not ids:
        return {}
    home, away = aliased(Team), aliased(Team)
    with (gate or data_access)(), (session_factory or get_sessionmaker())() as session:
        rows = session.execute(
            select(Fixture.api_football_id, Competition.code, home.api_football_id.label("home_id"),
                   away.api_football_id.label("away_id"), Fixture.referee)
            .join(Competition, Competition.id == Fixture.competition_id)
            .join(home, home.id == Fixture.home_team_id).join(away, away.id == Fixture.away_team_id)
            .where(Fixture.api_football_id.in_(ids))).all()
    return {row.api_football_id: {"league": row.code, "home_id": row.home_id, "away_id": row.away_id,
                                  "referee": row.referee} for row in rows}
