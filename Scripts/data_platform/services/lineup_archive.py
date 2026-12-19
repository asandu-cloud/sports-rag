"""Every named line-up, kept as it was seen (Spix's picks phase 0, task 1; tracker D156).

The live job (``live_feed``) already asks API-Football for each public-league match from an hour before kickoff until
both elevens are named, then every minute while it is played. Its answers carry the line-ups, which it trims away; this
archive keeps them first, in its own file (``Index/lineups.sqlite3``, never ``platform.db``). A version is written when
both elevens are named and they differ from the last version kept (starters, bench, formation, coach), with when it
was seen and the match's status then, so a late change before kickoff stays visible. The players are compared as sets:
API-Football reorders the lists in play. Once a match has started, only a first sighting is kept. Nothing is pruned, no
request is added, and nothing on the site reads it yet. ``SPIX_LINEUPS_ARCHIVE=off`` stops it without a release.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from .lineups import elevens

ROOT = Path(__file__).resolve().parents[3]
NOT_STARTED = frozenset({"NS", "TBD"})
SCHEMA = """
CREATE TABLE IF NOT EXISTS lineups (event_id TEXT NOT NULL, version INTEGER NOT NULL, seen_at TEXT NOT NULL,
    kickoff_utc TEXT, status_short TEXT, home_team_id INTEGER, away_team_id INTEGER, sides_json TEXT NOT NULL,
    PRIMARY KEY (event_id, version));
"""


def enabled() -> bool:
    """On unless ``SPIX_LINEUPS_ARCHIVE`` is ``off``: a kill switch, so no ``.env`` line is needed to run."""
    return os.environ.get("SPIX_LINEUPS_ARCHIVE", "").strip().lower() != "off"


def default_path() -> Path:
    return Path(os.environ.get("SPIX_LINEUPS_DB") or ROOT / "Index" / "lineups.sqlite3")


def _team_id(item: Mapping[str, Any], side: str) -> Optional[int]:
    team = ((item.get("teams") or {}).get(side) or {}) if isinstance(item.get("teams"), Mapping) else {}
    value = team.get("id") if isinstance(team, Mapping) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _players(players: Any) -> List[str]:
    return sorted(json.dumps(p, sort_keys=True) for p in players or [])


def _same(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Whether two versions name the same players, formation and coach, in any order."""
    def key(sides):
        return {name: {**side, "start_xi": _players(side.get("start_xi")), "bench": _players(side.get("bench"))}
                for name, side in sides.items() if isinstance(side, Mapping)}
    return key(a) == key(b)


class LineupArchive:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path is not None else default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=10, isolation_level=None)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def record(self, rows: Iterable[Mapping[str, Any]], now: datetime) -> int:
        """Keep each answer's named elevens when they are new for that match; returns the versions added."""
        added = 0
        stamp = now.astimezone(timezone.utc).isoformat()
        for item in rows:
            if not isinstance(item, Mapping):
                continue
            fixture = item.get("fixture") if isinstance(item.get("fixture"), Mapping) else {}
            event_id = str(fixture.get("id") or "")
            sides = elevens(item) if event_id else None
            if not sides:
                continue
            body = json.dumps(sides, sort_keys=True)
            status = ((fixture.get("status") or {}).get("short") if isinstance(fixture.get("status"), Mapping)
                      else None)
            with self.conn:
                last = self.conn.execute("SELECT version, sides_json FROM lineups WHERE event_id = ? "
                                         "ORDER BY version DESC LIMIT 1", (event_id,)).fetchone()
                if last and (status not in NOT_STARTED or _same(json.loads(last[1]), sides)):
                    continue
                self.conn.execute("INSERT INTO lineups VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                  (event_id, (last[0] if last else 0) + 1, stamp, fixture.get("date"), status,
                                   _team_id(item, "home"), _team_id(item, "away"), body))
            added += 1
        return added

    def versions(self, event_id: str) -> List[Dict[str, Any]]:
        rows = self.conn.execute("SELECT version, seen_at, kickoff_utc, status_short, home_team_id, away_team_id, "
                                 "sides_json FROM lineups WHERE event_id = ? ORDER BY version", (str(event_id),))
        return [{"version": v, "seen_at": seen, "kickoff_utc": kickoff, "status_short": status, "home_team_id": home,
                 "away_team_id": away, "sides": json.loads(sides)}
                for v, seen, kickoff, status, home, away, sides in rows.fetchall()]
