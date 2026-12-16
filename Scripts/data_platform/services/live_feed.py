"""One live poller for the Fixtures tab, shared with the bet tracker and the board (tracker D144).

Behind ``SPIX_FIXTURES_TAB`` the ``fixtures-live`` job asks API-Football's ``/fixtures?ids=`` for the public leagues'
matches: from an hour before kickoff every five minutes until both elevens are named, from kickoff every minute until a
final status, never after six hours. A match still not started half an hour after kickoff goes back to every five
minutes. When any match is due, every live match asked a loop or more ago rides in the same request, so overlapping
kickoffs share one request a minute instead of settling on alternate loops (D154). Twenty matches share one request, and at most ``SPIX_FIXTURES_LIVE_DAILY_CAP``
(default 1,000) go out a UTC day, with an alert to the owner at 80% and at the cap.

Answers are trimmed (no player ratings) and kept in their own file, ``Index/live_feed.db``, never ``platform.db``.
Before trimming, the job's feed hands each answer to the line-up archive (``lineup_archive``, Spix's picks phase 0),
which keeps every named line-up in a file of its own; a failure there never stops the poller. The
Fixtures tab reads them, so a final score survives a website restart until the next morning's refresh stores it. The bet
tracker, run by the same job, takes a match's answer from here when it is fresh and asks only for the rest; the board's
live status (D70) does the same. With the switch off nothing here runs and both behave as before.

``SPIX_FIXTURES_TAB`` keeps its name so ``.env`` needn't change, but since D153 it is only this job's switch: off pauses
all of its API-Football spending (live minutes, tracked bets settling, the board's live answers). The Fixtures tab's
routes answer either way, from stored data while it is off.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time as _time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
BATCH = 20
LEAD = timedelta(minutes=60)
BEFORE_KICKOFF_EVERY = timedelta(minutes=5)
LIVE_EVERY = timedelta(seconds=60)
RIDE_AFTER = timedelta(seconds=25)  # asked on an earlier loop (the job sleeps 30 s), not this one
STALLED = timedelta(minutes=30)  # still NS this long after kickoff: asked like a match before kickoff
GIVE_UP = timedelta(hours=6)
FRESH = timedelta(seconds=55)  # an answer the tracker takes instead of asking
KEEP = timedelta(days=10)
SCHEDULE_EVERY = timedelta(minutes=10)
DAILY_CAP = 1000
FINAL = frozenset({"FT", "AET", "PEN", "PST", "CANC", "ABD", "AWD", "WO"})
KEPT_KEYS = ("fixture", "teams", "goals", "score", "events", "statistics")

SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (event_id TEXT PRIMARY KEY, polled_at TEXT NOT NULL, row_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS request_days (day TEXT PRIMARY KEY, requests INTEGER NOT NULL DEFAULT 0);
"""


def enabled() -> bool:
    """The live job's switch (D153): the poller, and the board taking its answers. Not the tab's routes."""
    return os.environ.get("SPIX_FIXTURES_TAB", "").strip().lower() == "on"


def daily_cap() -> int:
    try:
        return max(1, int(os.environ.get("SPIX_FIXTURES_LIVE_DAILY_CAP") or DAILY_CAP))
    except ValueError:
        return DAILY_CAP


def default_path() -> Path:
    return Path(os.environ.get("SPIX_LIVE_FEED_DB") or ROOT / "Index" / "live_feed.db")


def _utc(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        moment = value
    else:
        try:
            moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)


def trim(row: Mapping[str, Any]) -> Dict[str, Any]:
    """The answer without player ratings, and whether both elevens are named."""
    lineups = row.get("lineups") or []
    named = len(lineups) == 2 and all(len((side or {}).get("startXI") or []) == 11 for side in lineups)
    return {**{key: row.get(key) for key in KEPT_KEYS}, "lineups_confirmed": named}


def short_status(row: Mapping[str, Any]) -> str:
    return str((((row.get("fixture") or {}).get("status")) or {}).get("short") or "").strip().upper()


class Feed:
    def __init__(self, path: Optional[Path] = None, *, archive=None) -> None:
        """``archive`` (the job's line-up archive) gets every answer before it is trimmed; the website passes none."""
        self.path = Path(path) if path is not None else default_path()
        self.archive = archive
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=10, isolation_level=None, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self._lock = threading.Lock()  # the website's threads share one connection

    def close(self) -> None:
        self.conn.close()

    def save(self, rows: Iterable[Mapping[str, Any]], now: datetime) -> None:
        rows = list(rows)
        stamp = now.astimezone(timezone.utc).isoformat()
        with self._lock, self.conn:
            for row in rows:
                event_id = str(((row or {}).get("fixture") or {}).get("id") or "")
                if event_id:
                    self.conn.execute("INSERT INTO answers VALUES (?, ?, ?) ON CONFLICT (event_id) DO UPDATE SET "
                                      "polled_at = excluded.polled_at, row_json = excluded.row_json",
                                      (event_id, stamp, json.dumps(trim(row))))
        if self.archive is not None:
            try:
                self.archive.record(rows, now)
            except Exception as exc:  # the type only; the poller and the tracker carry on
                logger.warning("Line-up archive skipped an answer: %s", type(exc).__name__)

    def latest(self, event_ids: Iterable[str]) -> Dict[str, Dict[str, Any]]:
        ids = [str(event_id) for event_id in event_ids]
        found: Dict[str, Dict[str, Any]] = {}
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            with self._lock:
                rows = self.conn.execute(
                    f"SELECT event_id, polled_at, row_json FROM answers WHERE event_id IN ({','.join('?' * len(chunk))})",
                    chunk).fetchall()
            for event_id, polled_at, row_json in rows:
                found[event_id] = {"polled_at": polled_at, "row": json.loads(row_json)}
        return found

    def fresh(self, event_ids: Iterable[str], now: datetime, max_age: timedelta = FRESH) -> Dict[str, Dict[str, Any]]:
        """``{event_id: answer}`` for answers polled within ``max_age`` of ``now``."""
        return {event_id: kept["row"] for event_id, kept in self.latest(event_ids).items()
                if now - _utc(kept["polled_at"]) <= max_age}

    def prune(self, now: datetime) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM answers WHERE polled_at < ?", ((now - KEEP).isoformat(),))

    def requests_on(self, day: str) -> int:
        row = self.conn.execute("SELECT requests FROM request_days WHERE day = ?", (day,)).fetchone()
        return row[0] if row else 0

    def add_request(self, day: str) -> int:
        with self.conn:
            self.conn.execute("INSERT INTO request_days (day, requests) VALUES (?, 1) "
                              "ON CONFLICT (day) DO UPDATE SET requests = requests + 1", (day,))
        return self.requests_on(day)


def job_feed() -> Feed:
    """The live job's feed: with the line-up archive unless ``SPIX_LINEUPS_ARCHIVE`` is ``off``."""
    from . import lineup_archive

    return Feed(archive=lineup_archive.LineupArchive() if lineup_archive.enabled() else None)


def fetch_fixtures(ids: List[str]) -> List[Dict[str, Any]]:
    from .live_status import fetch_statuses
    return fetch_statuses(ids)


def stored_schedule(now: datetime) -> List[Dict[str, Any]]:
    """Yesterday's, today's and tomorrow's stored fixtures in the public leagues, read inside the refresh gate
    (``RefreshBusy`` while it writes)."""
    import sys
    scripts = str(ROOT / "Scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from web_app.routers.match_reads import PUBLIC_MATCH_READ_LEAGUES

    from ..repositories.fixture_schedule import FixtureScheduleRepository
    from .refresh_coordination import read_gate
    repo, rows = FixtureScheduleRepository(), []
    with read_gate():
        for offset in (-1, 0, 1):
            day: date = (now + timedelta(days=offset)).date()
            rows += repo.list_for_matchday(target_date=day, leagues=PUBLIC_MATCH_READ_LEAGUES)
    return [{**row["fixture"], "status": row.get("status")} for row in rows]


_BOARD_FEED: Optional[Feed] = None


def board_feed(event_ids: List[str], now: datetime) -> Dict[str, Dict[str, Any]]:
    """The board's live status takes these fresh answers instead of asking (D70 + D144); nothing while the switch is
    off, so the board then asks as before and no file is made."""
    global _BOARD_FEED
    if not enabled():
        return {}
    if _BOARD_FEED is None:
        _BOARD_FEED = Feed()
    from .live_status import REFRESH
    return _BOARD_FEED.fresh(event_ids, now, REFRESH)


def _owner_alert(message: str) -> None:
    from .ops_alerts import notify
    notify(message)


class Poller:
    def __init__(self, feed: Feed, *, schedule: Callable[[datetime], List[Mapping[str, Any]]] = stored_schedule,
                 fetch: Callable[[List[str]], Iterable[Mapping[str, Any]]] = fetch_fixtures,
                 alert: Callable[[str], Any] = _owner_alert, cap: Optional[int] = None,
                 schedule_every: timedelta = SCHEDULE_EVERY) -> None:
        self.feed, self._schedule, self.fetch, self.alert = feed, schedule, fetch, alert
        self.cap = cap if cap is not None else daily_cap()
        self._schedule_every = schedule_every
        self._games: List[Mapping[str, Any]] = []
        self._read_at: Optional[datetime] = None
        self._asked: Dict[str, datetime] = {}

    def games(self, now: datetime) -> List[Mapping[str, Any]]:
        if self._read_at is None or now - self._read_at >= self._schedule_every:
            try:
                self._games = list(self._schedule(now))
                self._read_at = now
            except Exception as exc:  # the refresh holds the gate, or the read failed: keep the last schedule
                logger.info("Fixtures live: schedule kept (%s)", type(exc).__name__)
        return self._games

    def due(self, now: datetime) -> List[str]:
        """The matches to ask for now: those due, then live ones asked a loop or more ago, oldest first, in the room
        left in the last request (D154). A rider never costs a request of its own."""
        games = [game for game in self.games(now) if str(game.get("status") or "").upper() not in FINAL]
        kept = self.feed.latest([str(game["event_id"]) for game in games])
        due: List[str] = []
        riders: List[tuple] = []
        for game in games:
            event_id, kickoff = str(game["event_id"]), _utc(game.get("kickoff"))
            if kickoff is None or event_id in due or not kickoff - LEAD <= now <= kickoff + GIVE_UP:
                continue
            answer = (kept.get(event_id) or {}).get("row") or {}
            if short_status(answer) in FINAL:
                continue
            asked = self._asked.get(event_id)
            if now < kickoff:
                if answer.get("lineups_confirmed") or (asked is not None and now - asked < BEFORE_KICKOFF_EVERY):
                    continue
            elif short_status(answer) == "NS" and now - kickoff >= STALLED:
                if asked is not None and now - asked < BEFORE_KICKOFF_EVERY:
                    continue
            elif asked is not None and now - asked < LIVE_EVERY:
                if now - asked >= RIDE_AFTER:
                    riders.append((asked, event_id))
                continue
            due.append(event_id)
        if due:
            room = -len(due) % BATCH
            due += [event_id for _, event_id in sorted(riders)[:room]]
        return due

    def cycle(self, now: datetime) -> Dict[str, int]:
        due, answered = self.due(now), 0
        day = now.date().isoformat()
        for start in range(0, len(due), BATCH):
            if self.feed.requests_on(day) >= self.cap:
                logger.warning("Fixtures live: the daily cap of %s requests is reached", self.cap)
                break
            ids = due[start:start + BATCH]
            used = self.feed.add_request(day)
            if used == int(self.cap * 0.8):
                self.alert(f"Fixtures live: {used} of {self.cap} API-Football requests used today (80%).")
            if used == self.cap:
                self.alert(f"Fixtures live: the daily cap of {self.cap} API-Football requests is reached; the tab's "
                           "live scores stop until tomorrow (UTC).")
            for event_id in ids:
                self._asked[event_id] = now
            try:
                rows = [row for row in self.fetch(ids) if str(((row or {}).get("fixture") or {}).get("id")) in ids]
            except Exception as exc:  # the type only: a transport message can carry the request
                logger.warning("Fixtures live request failed: %s", type(exc).__name__)
                continue
            self.feed.save(rows, now)
            answered += len(rows)
        return {"due": len(due), "answered": answered}


class SharedFetch:
    """The tracker's fetch: fresh answers come from the feed, the rest are asked for and kept there too."""

    def __init__(self, feed: Feed, fetch: Callable[[List[str]], Iterable[Mapping[str, Any]]] = fetch_fixtures, *,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.feed, self._fetch, self._clock = feed, fetch, clock
        self._now: Optional[datetime] = None

    def at(self, now: datetime) -> "SharedFetch":
        self._now = now
        return self

    def needs_request(self, ids: List[str]) -> bool:
        return bool(set(ids) - set(self.feed.fresh(ids, self._now or self._clock())))

    def __call__(self, ids: List[str]) -> List[Mapping[str, Any]]:
        now = self._now or self._clock()
        fresh = self.feed.fresh(ids, now)
        rest = [event_id for event_id in ids if event_id not in fresh]
        rows = list(fresh.values())
        if rest:
            asked = list(self._fetch(rest))
            self.feed.save(asked, now)
            rows += asked
        return rows


def run(*, once: bool = False, sleep: float = 30.0, feed: Optional[Feed] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> int:
    """The job: the poller, then the bet tracker from its answers (when ``SPIX_BET_TRACKER`` is on), every ``sleep``
    seconds. Off unless ``SPIX_FIXTURES_TAB`` is on."""
    if feed is None and not enabled():
        logger.info("Fixtures live is off (SPIX_FIXTURES_TAB).")
        return 0
    from . import bet_tracker
    from .bet_tracker_store import Store

    owned = feed is None
    feed = feed or job_feed()
    poller = Poller(feed)
    shared = SharedFetch(feed)
    store = Store() if bet_tracker.enabled() else None
    tracker = bet_tracker.Tracker(store, fetch=shared) if store is not None else None
    pruned: Optional[date] = None
    try:
        while True:
            now = clock()
            try:
                summary = poller.cycle(now)
                if summary["due"]:
                    logger.info("Fixtures live cycle: %s", summary)
                if tracker is not None:
                    tracker.cycle(now)
                if pruned != now.date():
                    feed.prune(now)
                    pruned = now.date()
            except Exception as exc:
                logger.warning("Fixtures live cycle failed: %s", type(exc).__name__)
            if once:
                return 0
            _time.sleep(sleep)
    finally:
        if store is not None:
            store.close()
        if owned:
            feed.close()
