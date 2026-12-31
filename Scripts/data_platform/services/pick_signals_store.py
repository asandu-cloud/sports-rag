"""The signals behind Spix's picks (tracker D181): each coming match's form signals and referee, in their own small file.

After every hourly schedule sync (the referees are fresh then) ``build`` works them out for the matches of the next
``DAYS`` days, exactly as the parlays' morning run does, and replaces ``Index/pick_signals.sqlite3`` in one transaction.
The Match Read worker keeps its match's row in the read it makes (``read``), so a card needs nothing but the read. Reads
``platform.db`` in one short read inside the gate; makes no request.
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

SCHEMA = "CREATE TABLE IF NOT EXISTS signals (fixture_id INTEGER PRIMARY KEY, built_at TEXT NOT NULL, signals_json TEXT NOT NULL)"
DAYS = 5  # reads start four days before kickoff
OLDEST = timedelta(hours=24)  # older means the hourly sync has stopped
KEPT = ("signals", "strictness", "referee_average", "referee_matches", "league_cards")


def default_path() -> Path:
    return Path(os.environ.get("SPIX_PICK_SIGNALS_DB") or Path(__file__).resolve().parents[3] / "Index" / "pick_signals.sqlite3")


def build(path: Optional[Path] = None, *, now: Optional[datetime] = None, session_factory=None, gate=None) -> Dict[str, Any]:
    """Write the coming matches' signals; ``busy`` leaves the last file as it is, for the next hour."""
    from ..db import session_scope
    from .mixed_parlays_store import day_inputs
    from .mixed_parlays_v2 import form
    from .refresh_coordination import RefreshBusy, read_gate

    now, path = now or datetime.now(timezone.utc), Path(path or default_path())
    try:
        with (gate or read_gate)(), (session_factory or session_scope)() as session:
            past, fixtures = day_inputs(session, now=now, days=DAYS, lead=timedelta(0))  # to kickoff: the last read counts
    except (RefreshBusy, sqlite3.OperationalError):
        return {"status": "busy", "matches": 0}
    found, stamp = form(past, fixtures), now.isoformat()
    rows = [(f.fixture_id, stamp, json.dumps({**{name: found[f.fixture_id].get(name) for name in KEPT},
                                              "referee": f.referee_name, "referee_key": f.referee}, separators=(",", ":")))
            for f in fixtures]
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(path), timeout=5)) as db:
        db.execute(SCHEMA)
        with db:
            db.execute("DELETE FROM signals")
            db.executemany("INSERT INTO signals VALUES (?, ?, ?)", rows)
    return {"status": "built", "matches": len(rows)}


def read(event_id: Any, path: Optional[Path] = None, *, now: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
    """One match's signals by its API-Football id, or None: unknown, too old, or a file that cannot be read. Without the
    time they were built: they are part of the read's identity, and an hourly rebuild alone must not make a new read."""
    path = Path(path or default_path())
    if not str(event_id or "").isdigit() or not path.exists():
        return None
    try:
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2)) as db:
            row = db.execute("SELECT built_at, signals_json FROM signals WHERE fixture_id = ?", (int(event_id),)).fetchone()
        if row is None or (now or datetime.now(timezone.utc)) - datetime.fromisoformat(row[0]) > OLDEST:
            return None
        return json.loads(row[1])
    except (sqlite3.Error, ValueError):
        return None
