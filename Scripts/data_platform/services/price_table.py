"""Every bookmaker's price before kickoff, for every bet (Spix's picks phase 0, task 2; tracker D156).

From the odds archive (``Index/odds_archive/odds.sqlite3``, read only): for each match that has kicked off, the last
archived update before kickoff, every bookmaker in it, every value of every bet. Values are parsed into a selection, a
line and a player: "Over 2.5" is Over at 2.5, "Home -1.25" is Home at −1.25, a player's "Name - 1" (one shot or more)
is Over 0.5 for that player, a scorer's "Name" is Yes for that player. Anything else keeps its own words as the
selection. Players are named as the bookmaker names them; matching them to API-Football ids is the grader's job.

The table is its own file, ``Index/price_table.sqlite3``, never ``platform.db``. A match is written once, in one
transaction, the first time a build sees it after kickoff, so the daily build only adds the newest matches.
"""
from __future__ import annotations

from contextlib import closing
import gzip
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATH = ROOT / "Index" / "price_table.sqlite3"
ARCHIVE = ROOT / "Index" / "odds_archive" / "odds.sqlite3"
SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (fixture_id INTEGER NOT NULL, book_id INTEGER NOT NULL, bet_id INTEGER NOT NULL,
    selection TEXT NOT NULL, line REAL, player TEXT, price REAL NOT NULL);
CREATE INDEX IF NOT EXISTS prices_fixture ON prices (fixture_id, bet_id);
CREATE TABLE IF NOT EXISTS books (book_id INTEGER PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS bets (bet_id INTEGER PRIMARY KEY, name TEXT);
CREATE TABLE IF NOT EXISTS built (fixture_id INTEGER PRIMARY KEY, kickoff_utc TEXT NOT NULL, updated_at TEXT NOT NULL,
    built_at TEXT NOT NULL, rows INTEGER NOT NULL);
"""
_LINE = re.compile(r"^(Over|Under|Home|Away|Draw|Exactly)\s+([+-]?\d+(?:\.\d+)?)$")
_PLAYER_COUNT = re.compile(r"^(.+?)\s+-\s+(\d+)\s*$")
_PLAYER_BET = re.compile(r"player|scorer|assist", re.IGNORECASE)
NOT_PLAYERS = frozenset({"No Goalscorer", "No goal", "No Goal"})


def _at(value: str) -> datetime:
    moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def parse(bet_name: str, value: Any) -> Tuple[str, Optional[float], Optional[str]]:
    """``(selection, line, player)`` for one value of one bet."""
    text = str(value).strip()
    found = _LINE.match(text)
    if found:
        return found.group(1), float(found.group(2)), None
    if _PLAYER_BET.search(bet_name or "") and text not in NOT_PLAYERS:
        count = _PLAYER_COUNT.match(text)
        if count:
            return "Over", int(count.group(2)) - 0.5, count.group(1).strip()
        return "Yes", None, text
    return text, None, None


def _due(source: sqlite3.Connection, done: set, now: datetime) -> Dict[int, Tuple[str, str, str]]:
    """``{fixture_id: (kickoff, updated_at, sha)}``: the last update with quotes before kickoff, for each match that
    has kicked off and is not built yet. The kickoff is the newest snapshot's, so a match moved to a later date waits
    for its new kickoff and is priced before it."""
    rows = source.execute("""SELECT s.fixture_id, s.kickoff_utc, s.source_updated_at, r.raw_sha256
                             FROM fixture_snapshots s JOIN requests r ON r.id = s.request_id
                             WHERE s.quote_count > 0 AND r.raw_sha256 IS NOT NULL AND s.fixture_id IS NOT NULL
                               AND s.kickoff_utc IS NOT NULL AND s.source_updated_at IS NOT NULL
                             ORDER BY r.requested_at, s.source_updated_at""").fetchall()
    kickoff: Dict[int, str] = {}
    for fixture_id, starts, _, _ in rows:
        if fixture_id not in done:
            kickoff[fixture_id] = starts  # oldest request first: the newest snapshot's kickoff wins
    found: Dict[int, Tuple[str, str, str]] = {}
    for fixture_id, _, updated_at, sha in sorted(rows, key=lambda row: (_at(row[2]),)):
        if fixture_id not in kickoff:
            continue
        start = _at(kickoff[fixture_id])
        if start > now or _at(updated_at) > start:
            continue
        found[fixture_id] = (kickoff[fixture_id], updated_at, sha)  # oldest update first: the last one wins
    return found


def _values(item: Dict[str, Any]) -> Iterator[Tuple[int, str, int, str, str, Optional[float], Optional[str], float]]:
    for book in item.get("bookmakers") or []:
        book_id = book.get("id")
        if not isinstance(book_id, int):
            continue
        for bet in book.get("bets") or []:
            bet_id = bet.get("id")
            if not isinstance(bet_id, int):
                continue
            for value in bet.get("values") or []:
                try:
                    price = float(value.get("odd"))
                except (TypeError, ValueError):
                    continue
                if price <= 1.0:
                    continue
                selection, line, player = parse(bet.get("name") or "", value.get("value"))
                yield book_id, str(book.get("name")), bet_id, bet.get("name"), selection, line, player, price


def read(path: Path, fixture_id: int) -> List[Dict[str, Any]]:
    """One match's prices with the bookmaker's and the bet's names and the match's times."""
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute("""
            SELECT p.fixture_id, b.kickoff_utc, b.updated_at, k.name AS bookmaker, p.bet_id, t.name AS bet_name,
                   p.selection, p.line, p.player, p.price
            FROM prices p JOIN built b USING (fixture_id) JOIN books k USING (book_id) LEFT JOIN bets t USING (bet_id)
            WHERE p.fixture_id = ? ORDER BY k.name, p.bet_id, p.selection, p.line, p.player""", (fixture_id,))]


def build(path: Path = DEFAULT_PATH, *, archive_path: Path = ARCHIVE, now: Optional[datetime] = None) -> Dict[str, int]:
    """Add every match that kicked off since the last build; returns ``{fixtures, prices}`` added."""
    now = now or datetime.now(timezone.utc)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    added = {"fixtures": 0, "prices": 0}
    with closing(sqlite3.connect(str(path))) as out, \
            closing(sqlite3.connect(f"file:{archive_path}?mode=ro", uri=True, timeout=5)) as source:
        out.executescript(SCHEMA)
        done = {row[0] for row in out.execute("SELECT fixture_id FROM built")}
        due = _due(source, done, now)
        by_sha: Dict[str, List[int]] = {}
        for fixture_id, (_, _, sha) in due.items():
            by_sha.setdefault(sha, []).append(fixture_id)
        stamp = now.isoformat()
        for sha, fixtures in by_sha.items():
            found = source.execute("SELECT body_gzip FROM raw_bodies WHERE sha256 = ?", (sha,)).fetchone()
            body = json.loads(gzip.decompress(found[0])) if found else {}
            items = {(item.get("fixture") or {}).get("id"): item for item in body.get("response") or []}
            for fixture_id in fixtures:
                kickoff, updated_at, _ = due[fixture_id]
                values = list(_values(items.get(fixture_id) or {}))
                with out:
                    out.executemany("INSERT OR IGNORE INTO books VALUES (?, ?)", {(v[0], v[1]) for v in values})
                    out.executemany("INSERT OR IGNORE INTO bets VALUES (?, ?)", {(v[2], v[3]) for v in values})
                    out.executemany("INSERT INTO prices VALUES (?, ?, ?, ?, ?, ?, ?)",
                                    [(fixture_id, book_id, bet_id, selection, line, player, price)
                                     for book_id, _, bet_id, _, selection, line, player, price in values])
                    out.execute("INSERT INTO built VALUES (?, ?, ?, ?, ?)",
                                (fixture_id, kickoff, updated_at, stamp, len(values)))
                added["fixtures"] += 1
                added["prices"] += len(values)
    return added
