"""The past-prices file for Priced like this (tracker D156): ``Index/priced_history.sqlite3``, its own file, never
``platform.db``.

One row per past domestic match: teams, date, result, corners and the market's goal means (M1, fitted to the 1X2,
over/under 2.5 and main handicap), plus each priced corners line's over chance. Football-data's seasons are fitted
once (about 44,000 matches, 4 ms each) and copied over while that file and the margin method stay the same; this
season's rows come in as ``fresh_rows`` (task 5). Every build writes a new file and swaps it in, so a reader never
sees half of one. The website only reads it.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterable, Iterator, List, Optional

from .. import pick_evidence, priced_history

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATH = ROOT / "Index/priced_history.sqlite3"
FOOTBALL_DATA = ROOT / "Index/football_data.sqlite3"
SCHEMA = "priced-history.v1"
LAST_BETBRAIN_SEASON = 2018  # football-data's average: BetBrain's until 2018/19, then its own market average
COLUMNS = ("source", "match_key", "date", "season", "competition", "home_id", "away_id", "home", "away", "home_goals",
           "away_goals", "corners", "home_mean", "away_mean", "fit_error")
DDL = f"""
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE matches ({", ".join(COLUMNS)}, PRIMARY KEY (match_key));
CREATE TABLE corners_over (match_key TEXT NOT NULL, line REAL NOT NULL, chance REAL NOT NULL,
                           PRIMARY KEY (match_key, line));
"""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def devig_method() -> str:
    return os.environ.get("SPIX_DEVIG_METHOD", "").strip().lower() or "default"


def football_data_rows(path: Path) -> Iterator[Dict[str, Any]]:
    """Every domestic match with both team ids and a result, fitted from its pre-closing average prices; a match
    whose prices can't be fitted keeps ``home_mean`` None."""
    leagues = pick_evidence.DOMESTIC
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)) as db:
        rows = db.execute(f"""
            select m.id, m.season, m.match_date, m.competition, m.home_team_api_id, m.away_team_api_id, m.home_name,
                   m.away_name, m.fthg, m.ftag, m.hc + m.ac,
                   max(case when o.market = '1x2' and o.selection = 'home' then o.price end),
                   max(case when o.market = '1x2' and o.selection = 'draw' then o.price end),
                   max(case when o.market = '1x2' and o.selection = 'away' then o.price end),
                   max(case when o.market = 'ou25' and o.selection = 'over' then o.price end),
                   max(case when o.market = 'ou25' and o.selection = 'under' then o.price end),
                   max(case when o.market = 'ah' and o.selection = 'home' then o.line end),
                   max(case when o.market = 'ah' and o.selection = 'home' then o.price end),
                   max(case when o.market = 'ah' and o.selection = 'away' then o.price end)
            from matches m
            left join odds o on o.match_id = m.id and o.closing = 0
                 and o.bookmaker = case when m.season <= ? then 'BetBrain average' else 'Market average' end
            where m.competition in ({','.join('?' * len(leagues))})
              and m.home_team_api_id is not null and m.away_team_api_id is not null
              and m.fthg is not null and m.ftag is not null
            group by m.id order by m.match_date, m.id""", (LAST_BETBRAIN_SEASON, *leagues)).fetchall()
    for (match_id, season, day, competition, home_id, away_id, home, away, hg, ag, corners,
         ph, pd, pa, over, under, ah_line, ah_home, ah_away) in rows:
        found = None
        if ph and pd and pa:
            targets = priced_history.fit_targets([ph, pd, pa], [over, under] if over and under else None,
                                                 (ah_line, ah_home, ah_away) if ah_home and ah_away else None)
            found = priced_history.fit(targets)
        yield {"source": "football_data", "match_key": f"fd:{match_id}", "date": day,
               "season": f"{season}/{(season + 1) % 100:02d}", "competition": competition, "home_id": home_id,
               "away_id": away_id, "home": home, "away": away, "home_goals": hg, "away_goals": ag, "corners": corners,
               "home_mean": found["home"] if found else None, "away_mean": found["away"] if found else None,
               "fit_error": found["error"] if found else None}


def _meta(db: sqlite3.Connection) -> Dict[str, str]:
    try:
        return dict(db.execute("select key, value from meta").fetchall())
    except sqlite3.Error:
        return {}


def _reusable(path: Path, sha: str) -> Optional[List[tuple]]:
    """The football-data rows of an existing file built from the same football-data file and margin method."""
    if not path.exists():
        return None
    try:
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
            meta = _meta(db)
            if (meta.get("schema"), meta.get("football_data_sha256"), meta.get("devig_method")) != (
                    SCHEMA, sha, devig_method()):
                return None
            return db.execute(f"select {', '.join(COLUMNS)} from matches where source = 'football_data'").fetchall()
    except sqlite3.Error:
        return None


def build(path: Path = DEFAULT_PATH, *, football_data: Path = FOOTBALL_DATA,
          fresh_rows: Iterable[Dict[str, Any]] = ()) -> Dict[str, int]:
    """Write the file whole and swap it in; returns ``{football_data, fitted, left_out, platform, corners_lines}``."""
    path, football_data = Path(path), Path(football_data)
    sha = _sha256(football_data)
    old = _reusable(path, sha)
    fd_rows = old if old is not None else [tuple(r[c] for c in COLUMNS) for r in football_data_rows(football_data)]
    fresh = list(fresh_rows)
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    corners_lines = 0
    with closing(sqlite3.connect(tmp)) as db:
        db.executescript(DDL)
        marks = ", ".join("?" * len(COLUMNS))
        db.executemany(f"insert into matches values ({marks})", fd_rows)
        for row in fresh:
            db.execute(f"insert or replace into matches values ({marks})", tuple(row.get(c) for c in COLUMNS))
            lines = [(row["match_key"], float(line), float(p)) for line, p in (row.get("corners_over") or {}).items()]
            db.executemany("insert or replace into corners_over values (?, ?, ?)", lines)
            corners_lines += len(lines)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        db.executemany("insert into meta values (?, ?)", [
            ("schema", SCHEMA), ("football_data_sha256", sha), ("devig_method", devig_method()), ("built_at", now),
            ("fresh_built_at", now if fresh else "")])
        db.commit()
    os.replace(tmp, path)
    fitted = sum(r[COLUMNS.index("home_mean")] is not None for r in fd_rows)
    return {"football_data": len(fd_rows), "fitted": fitted, "left_out": len(fd_rows) - fitted,
            "platform": len(fresh), "corners_lines": corners_lines}


def read(path: Path = DEFAULT_PATH) -> List[Dict[str, Any]]:
    """The history rows ``priced_groups`` reads, or [] when the file is missing or from another schema."""
    path = Path(path)
    if not path.exists():
        return []
    try:
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)) as db:
            if _meta(db).get("schema") != SCHEMA:
                return []
            lines: Dict[str, Dict[float, float]] = {}
            for key, line, chance in db.execute("select match_key, line, chance from corners_over"):
                lines.setdefault(key, {})[line] = chance
            rows = db.execute(f"select {', '.join(COLUMNS)} from matches order by date, match_key").fetchall()
    except sqlite3.Error:
        return []
    out = []
    for values in rows:
        row = dict(zip(COLUMNS, values))
        row["corners_over"] = lines.get(row["match_key"], {})
        out.append(row)
    return out
