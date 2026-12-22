"""The bet tracker's own database file (tracker D143): ``Index/bet_tracker.db``, never ``platform.db``.

The daily refresh can hold ``platform.db`` for an hour or more, and a tracker that read it would go quiet in the middle
of matches. So a tracked leg carries everything it needs (match id, teams, kickoff, market, side, line), copied in
when the bet is saved. SQLite in WAL mode: the website, the tracker job and the bot (cyber) each open it.

Tables: tracked bets and their legs, the latest state of each followed match, the outbox of messages, each account's
settings and the day's API-Football requests. No stake and no price is stored. Accounts belong to cyber: ``user_id``
is the account id the website's sign-in gives, kept as text.

The bot reads ``pending_messages`` and reports back with ``mark_sent`` or ``mark_failed``. Whatever is pending is meant
to be sent: the tracker has already applied the member's setting, mutes, pause and quiet hours.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

VERSION = "bet-tracker.v1"
ROOT = Path(__file__).resolve().parents[3]
MODES = ("decisions", "every")
BET_STATUSES = ("tracking", "finished", "stopped")
WON, LOST, VOID = {"won", "half_won"}, {"lost", "half_lost"}, {"void", "stake_back"}
_CLOCK = re.compile(r"(?:[01]\d|2[0-3]):[0-5]\d")
_REASON = re.compile(r"[a-z_]{1,40}")

SCHEMA = """
CREATE TABLE IF NOT EXISTS tracked_bets (
    id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, name TEXT, status TEXT NOT NULL DEFAULT 'tracking',
    muted INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, finished_at TEXT);
CREATE INDEX IF NOT EXISTS tracked_bets_user ON tracked_bets (user_id, status);
CREATE TABLE IF NOT EXISTS tracked_legs (
    id INTEGER PRIMARY KEY, bet_id INTEGER NOT NULL REFERENCES tracked_bets (id), position INTEGER NOT NULL,
    event_id TEXT NOT NULL, league TEXT, home_team TEXT, away_team TEXT, kickoff TEXT,
    market TEXT NOT NULL, side TEXT NOT NULL, line REAL, label TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'waiting', count INTEGER, needed INTEGER, minute INTEGER, match_status TEXT,
    score_home INTEGER, score_away INTEGER, decided_at TEXT, note TEXT, updated_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS tracked_legs_event ON tracked_legs (event_id);
CREATE TABLE IF NOT EXISTS followed_matches (
    event_id TEXT PRIMARY KEY, state_json TEXT, answer_hash TEXT, polled_at TEXT, final_polls INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, bet_id INTEGER, kind TEXT NOT NULL, text TEXT NOT NULL,
    live INTEGER NOT NULL DEFAULT 0, unique_key TEXT NOT NULL UNIQUE, status TEXT NOT NULL DEFAULT 'queued',
    created_at TEXT NOT NULL, sent_at TEXT, telegram_message_id INTEGER, error TEXT);
CREATE INDEX IF NOT EXISTS outbox_status ON outbox (status, id);
CREATE TABLE IF NOT EXISTS settings (
    user_id TEXT PRIMARY KEY, mode TEXT NOT NULL DEFAULT 'decisions', quiet_from TEXT, quiet_to TEXT,
    paused_until TEXT, delivery INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS request_days (day TEXT PRIMARY KEY, requests INTEGER NOT NULL DEFAULT 0);
"""

LEG_FIELDS = ("state", "count", "needed", "minute", "match_status", "score_home", "score_away", "decided_at",
              "note", "home_team", "away_team", "kickoff")


def default_path() -> Path:
    return Path(os.environ.get("SPIX_BET_TRACKER_DB") or ROOT / "Index" / "bet_tracker.db")


def _stamp(now: Optional[datetime]) -> str:
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()


class Store:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path is not None else default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=10, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # Bets -------------------------------------------------------------------------------------------------------

    def add_bet(self, user_id: str, name: Optional[str], legs: Iterable[Mapping[str, Any]], *,
                now: Optional[datetime] = None) -> int:
        stamp = _stamp(now)
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            bet_id = self.conn.execute(
                "INSERT INTO tracked_bets (user_id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (str(user_id), name, stamp, stamp)).lastrowid
            for position, leg in enumerate(legs):
                self.conn.execute(
                    "INSERT INTO tracked_legs (bet_id, position, event_id, league, home_team, away_team, kickoff,"
                    " market, side, line, label, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (bet_id, position, str(leg["event_id"]), leg.get("league"), leg.get("home_team"),
                     leg.get("away_team"), leg.get("kickoff"), leg["market"], leg["side"], leg.get("line"),
                     leg["label"], stamp))
        return int(bet_id)

    def _bet(self, row: sqlite3.Row) -> Dict[str, Any]:
        legs = [self._leg(item) for item in self.conn.execute(
            "SELECT * FROM tracked_legs WHERE bet_id = ? ORDER BY position", (row["id"],))]
        states = [leg["state"] for leg in legs]
        won, lost = sum(s in WON for s in states), sum(s in LOST for s in states)
        void = sum(s in VOID for s in states)
        return {"version": VERSION, "id": row["id"], "name": row["name"], "status": row["status"],
                "muted": bool(row["muted"]), "created_at": row["created_at"], "updated_at": row["updated_at"],
                "finished_at": row["finished_at"],
                "summary": {"legs": len(legs), "won": won, "lost": lost, "void": void,
                            "open": len(legs) - won - lost - void},
                "legs": legs}

    @staticmethod
    def _leg(row: sqlite3.Row) -> Dict[str, Any]:
        return {"id": row["id"], "event_id": row["event_id"], "league": row["league"], "home_team": row["home_team"],
                "away_team": row["away_team"], "kickoff": row["kickoff"], "market": row["market"],
                "side": row["side"], "line": row["line"], "label": row["label"], "state": row["state"],
                "count": row["count"], "needed": row["needed"], "minute": row["minute"],
                "match_status": row["match_status"], "score": {"home": row["score_home"], "away": row["score_away"]},
                "decided_at": row["decided_at"], "note": row["note"]}

    def get_bet(self, user_id: str, bet_id: int) -> Optional[Dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM tracked_bets WHERE id = ? AND user_id = ?",
                                (bet_id, str(user_id))).fetchone()
        return self._bet(row) if row else None

    def bet_by_id(self, bet_id: int) -> Optional[Dict[str, Any]]:
        """For the tracker: the bet whatever its account, with ``user_id``. A cards handicap leg (D158) also carries
        both teams' ``cards`` on Spix's count from its followed match, for the messages."""
        row = self.conn.execute("SELECT * FROM tracked_bets WHERE id = ?", (bet_id,)).fetchone()
        if not row:
            return None
        bet = {**self._bet(row), "user_id": row["user_id"]}
        for leg in bet["legs"]:
            if leg["market"] == "cards_spreads":
                state = (self.match(leg["event_id"]) or {}).get("state") or {}
                leg["cards"] = list(state.get("cards") or [None, None])
        return bet

    def list_bets(self, user_id: str, status: Optional[str] = None) -> List[Dict[str, Any]]:
        query, args = "SELECT * FROM tracked_bets WHERE user_id = ?", [str(user_id)]
        if status is not None:
            query, args = query + " AND status = ?", args + [status]
        return [self._bet(row) for row in self.conn.execute(query + " ORDER BY id DESC", args)]

    def count_tracking(self, user_id: str) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM tracked_bets WHERE user_id = ? AND status = 'tracking'",
                                 (str(user_id),)).fetchone()[0]

    def _set_bet(self, user_id: str, bet_id: int, column: str, value: Any, now: Optional[datetime]) -> bool:
        with self.conn:
            changed = self.conn.execute(
                f"UPDATE tracked_bets SET {column} = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                (value, _stamp(now), bet_id, str(user_id))).rowcount
        return changed == 1

    def set_muted(self, user_id: str, bet_id: int, muted: bool, *, now: Optional[datetime] = None) -> bool:
        return self._set_bet(user_id, bet_id, "muted", int(bool(muted)), now)

    def rename(self, user_id: str, bet_id: int, name: Optional[str], *, now: Optional[datetime] = None) -> bool:
        return self._set_bet(user_id, bet_id, "name", name, now)

    def stop_bet(self, user_id: str, bet_id: int, *, now: Optional[datetime] = None) -> bool:
        with self.conn:
            changed = self.conn.execute(
                "UPDATE tracked_bets SET status = 'stopped', updated_at = ?, finished_at = ? "
                "WHERE id = ? AND user_id = ? AND status = 'tracking'",
                (_stamp(now), _stamp(now), bet_id, str(user_id))).rowcount
        return changed == 1

    def delete_unstarted(self, user_id: str, bet_id: int) -> bool:
        """Removes a bet none of whose matches has kicked off, with its legs and messages; False when one has (it is
        then stopped instead) or the bet is not the account's."""
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            owned = self.conn.execute("SELECT 1 FROM tracked_bets WHERE id = ? AND user_id = ?",
                                      (bet_id, str(user_id))).fetchone()
            started = self.conn.execute(
                "SELECT 1 FROM tracked_legs WHERE bet_id = ? AND (state != 'waiting' "
                "OR COALESCE(match_status, 'NS') NOT IN ('NS', 'TBD', 'PST'))", (bet_id,)).fetchone()
            if not owned or started:
                return False
            self.conn.execute("DELETE FROM outbox WHERE bet_id = ?", (bet_id,))
            self.conn.execute("DELETE FROM tracked_legs WHERE bet_id = ?", (bet_id,))
            self.conn.execute("DELETE FROM tracked_bets WHERE id = ?", (bet_id,))
        return True

    def finish_bet(self, bet_id: int, *, now: Optional[datetime] = None) -> None:
        with self.conn:
            self.conn.execute("UPDATE tracked_bets SET status = 'finished', updated_at = ?, finished_at = ? "
                              "WHERE id = ? AND status = 'tracking'", (_stamp(now), _stamp(now), bet_id))

    # The tracker's side ------------------------------------------------------------------------------------------

    def open_legs(self) -> List[Dict[str, Any]]:
        """Every leg of every bet still tracking, with its bet's account, name and mute."""
        rows = self.conn.execute(
            "SELECT l.*, b.user_id, b.name AS bet_name, b.muted FROM tracked_legs l "
            "JOIN tracked_bets b ON b.id = l.bet_id WHERE b.status = 'tracking' ORDER BY l.bet_id, l.position")
        return [{**self._leg(row), "bet_id": row["bet_id"], "user_id": row["user_id"], "bet_name": row["bet_name"],
                 "muted": bool(row["muted"])} for row in rows]

    def update_leg(self, leg_id: int, *, now: Optional[datetime] = None, **fields: Any) -> None:
        unknown = set(fields) - set(LEG_FIELDS)
        if unknown:
            raise ValueError(f"unknown leg fields: {sorted(unknown)}")
        if not fields:
            return
        columns = ", ".join(f"{name} = ?" for name in fields)
        with self.conn:
            self.conn.execute(f"UPDATE tracked_legs SET {columns}, updated_at = ? WHERE id = ?",
                              (*fields.values(), _stamp(now), leg_id))
            self.conn.execute("UPDATE tracked_bets SET updated_at = ? WHERE id = "
                              "(SELECT bet_id FROM tracked_legs WHERE id = ?)", (_stamp(now), leg_id))

    def match(self, event_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM followed_matches WHERE event_id = ?", (str(event_id),)).fetchone()
        if row is None:
            return None
        return {"event_id": row["event_id"], "state": json.loads(row["state_json"]) if row["state_json"] else None,
                "answer_hash": row["answer_hash"], "polled_at": row["polled_at"], "final_polls": row["final_polls"]}

    def save_match(self, event_id: str, state: Mapping[str, Any], *, polled_at: datetime, answer_hash: str,
                   final_polls: int = 0) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO followed_matches (event_id, state_json, answer_hash, polled_at, final_polls) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT (event_id) DO UPDATE SET state_json = excluded.state_json, "
                "answer_hash = excluded.answer_hash, polled_at = excluded.polled_at, "
                "final_polls = excluded.final_polls",
                (str(event_id), json.dumps(state, default=list), answer_hash, _stamp(polled_at), final_polls))

    def requests_on(self, day: str) -> int:
        row = self.conn.execute("SELECT requests FROM request_days WHERE day = ?", (day,)).fetchone()
        return row[0] if row else 0

    def add_request(self, day: str) -> int:
        with self.conn:
            self.conn.execute("INSERT INTO request_days (day, requests) VALUES (?, 1) "
                              "ON CONFLICT (day) DO UPDATE SET requests = requests + 1", (day,))
        return self.requests_on(day)

    # Settings ---------------------------------------------------------------------------------------------------

    def get_settings(self, user_id: str) -> Dict[str, Any]:
        row = self.conn.execute("SELECT * FROM settings WHERE user_id = ?", (str(user_id),)).fetchone()
        if row is None:
            return {"mode": "decisions", "quiet_from": None, "quiet_to": None, "paused_until": None, "delivery": True}
        return {"mode": row["mode"], "quiet_from": row["quiet_from"], "quiet_to": row["quiet_to"],
                "paused_until": row["paused_until"], "delivery": bool(row["delivery"])}

    def set_settings(self, user_id: str, **fields: Any) -> Dict[str, Any]:
        """Any of ``mode``, ``quiet_from``, ``quiet_to`` ("HH:MM" London, or None), ``paused_until`` (ISO, or None)."""
        current = self.get_settings(user_id)
        for name, value in fields.items():
            if name == "mode" and value not in MODES:
                raise ValueError("mode must be decisions or every")
            if name in ("quiet_from", "quiet_to") and value is not None and not _CLOCK.fullmatch(str(value)):
                raise ValueError(f"{name} must be HH:MM")
            if name == "paused_until" and value is not None:
                parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    raise ValueError("paused_until needs a time zone")
                value = parsed.astimezone(timezone.utc).isoformat()
            if name not in ("mode", "quiet_from", "quiet_to", "paused_until"):
                raise ValueError(f"unknown setting {name}")
            current[name] = value
        with self.conn:
            self.conn.execute(
                "INSERT INTO settings (user_id, mode, quiet_from, quiet_to, paused_until, delivery) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (user_id) DO UPDATE SET mode = excluded.mode, "
                "quiet_from = excluded.quiet_from, quiet_to = excluded.quiet_to, "
                "paused_until = excluded.paused_until, delivery = excluded.delivery",
                (str(user_id), current["mode"], current["quiet_from"], current["quiet_to"], current["paused_until"],
                 int(current["delivery"])))
        return current

    def _delivery(self, user_id: str, on: bool) -> None:
        current = self.get_settings(user_id)
        with self.conn:
            self.conn.execute(
                "INSERT INTO settings (user_id, mode, quiet_from, quiet_to, paused_until, delivery) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (user_id) DO UPDATE SET delivery = excluded.delivery",
                (str(user_id), current["mode"], current["quiet_from"], current["quiet_to"], current["paused_until"],
                 int(on)))

    def stop_delivery(self, user_id: str) -> None:
        """The bot calls this when Telegram says the member blocked it or unlinked: nothing more is queued, and
        what was waiting is dropped."""
        self._delivery(user_id, False)
        with self.conn:
            self.conn.execute("UPDATE outbox SET status = 'dropped' WHERE user_id = ? AND status IN ('queued', 'held')",
                              (str(user_id),))

    def start_delivery(self, user_id: str) -> None:
        """The bot calls this when a member links Telegram."""
        self._delivery(user_id, True)

    # The outbox -------------------------------------------------------------------------------------------------

    def queue(self, user_id: str, bet_id: Optional[int], kind: str, text: str, *, key: str, live: bool = False,
              held: bool = False, now: Optional[datetime] = None) -> bool:
        """Queues one message; False when a message with this key was queued before (the same change seen again)."""
        with self.conn:
            cursor = self.conn.execute(
                "INSERT OR IGNORE INTO outbox (user_id, bet_id, kind, text, live, unique_key, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (str(user_id), bet_id, kind, text, int(live), key, "held" if held else "queued", _stamp(now)))
        return cursor.rowcount == 1

    def pending_messages(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Messages to send, oldest first. Of a bet's live messages only the newest is returned; older ones are
        marked superseded, since an edit replaces them anyway."""
        with self.conn:
            self.conn.execute(
                "UPDATE outbox SET status = 'superseded' WHERE status = 'queued' AND live = 1 AND id NOT IN "
                "(SELECT MAX(id) FROM outbox WHERE status = 'queued' AND live = 1 GROUP BY bet_id)")
        rows = self.conn.execute("SELECT * FROM outbox WHERE status = 'queued' ORDER BY id LIMIT ?", (limit,))
        return [{"id": row["id"], "user_id": row["user_id"], "bet_id": row["bet_id"], "kind": row["kind"],
                 "text": row["text"], "live": bool(row["live"]), "created_at": row["created_at"]} for row in rows]

    def mark_sent(self, message_id: int, telegram_message_id: Optional[int] = None, *,
                  now: Optional[datetime] = None) -> None:
        with self.conn:
            self.conn.execute("UPDATE outbox SET status = 'sent', sent_at = ?, telegram_message_id = ? WHERE id = ?",
                              (_stamp(now), telegram_message_id, message_id))

    def mark_failed(self, message_id: int, reason: str, *, now: Optional[datetime] = None) -> None:
        """``reason`` is a short code such as ``blocked`` or ``rate_limited``, never error text."""
        if not _REASON.fullmatch(str(reason)):
            raise ValueError("reason must be a short code")
        with self.conn:
            self.conn.execute("UPDATE outbox SET status = 'failed', sent_at = ?, error = ? WHERE id = ?",
                              (_stamp(now), reason, message_id))

    def held_messages(self, user_id: str) -> List[Dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM outbox WHERE user_id = ? AND status = 'held' ORDER BY id",
                                 (str(user_id),))
        return [{"id": row["id"], "bet_id": row["bet_id"], "kind": row["kind"], "text": row["text"]} for row in rows]

    def release_held(self, message_ids: Iterable[int]) -> None:
        """Held messages that went out in one summary."""
        ids = list(message_ids)
        if ids:
            with self.conn:
                self.conn.execute(f"UPDATE outbox SET status = 'summarised' WHERE id IN ({','.join('?' * len(ids))})",
                                  ids)

    def bet_updates(self, bet_id: int) -> List[Dict[str, Any]]:
        """The bet's messages so far, oldest first, for the My bets page: everything but the live message and what
        was dropped or superseded."""
        rows = self.conn.execute(
            "SELECT kind, text, created_at FROM outbox WHERE bet_id = ? AND live = 0 "
            "AND status IN ('queued', 'sent', 'held', 'summarised', 'failed') ORDER BY id", (bet_id,))
        return [{"at": row["created_at"], "kind": row["kind"], "text": row["text"]} for row in rows]

    def held_users(self) -> List[str]:
        return [row[0] for row in self.conn.execute("SELECT DISTINCT user_id FROM outbox WHERE status = 'held'")]
