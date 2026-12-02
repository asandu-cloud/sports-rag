"""The SpixTracker bot's own file (tracker D143 phase 3): ``Index/telegram_bot.db``, apart from the tracker's.

It holds the account data the bot needs and nothing else: which Telegram chat belongs to which Spix account, the
one-time codes that link them, the id of each bet's live message in that chat, and the bot's update offset. A code is
stored only as its SHA-256 (it is long and random, so a plain hash is enough), lasts 10 minutes and works once. A chat
id is kept only while the chat is linked: unlinking, or blocking the bot, deletes it and its live messages.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
CODE_TTL = timedelta(minutes=10)
CODES_PER_HOUR = 5
PRIVACY_LINE = ("Spix keeps your Telegram chat number only while you are connected, to send updates on the bets you "
                "track. Unlinking, or blocking the bot, deletes it.")

SCHEMA = """
CREATE TABLE IF NOT EXISTS links (
    user_id TEXT PRIMARY KEY, chat_id INTEGER NOT NULL UNIQUE, linked_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS link_codes (
    code_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, created_at TEXT NOT NULL, expires_at TEXT NOT NULL,
    used_at TEXT);
CREATE INDEX IF NOT EXISTS link_codes_user ON link_codes (user_id, created_at);
CREATE TABLE IF NOT EXISTS live_messages (
    user_id TEXT NOT NULL, bet_id INTEGER NOT NULL, chat_id INTEGER NOT NULL, message_id INTEGER NOT NULL,
    PRIMARY KEY (user_id, bet_id));
CREATE TABLE IF NOT EXISTS bot_state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def default_path() -> Path:
    return Path(os.environ.get("SPIX_TELEGRAM_BOT_DB") or ROOT / "Index" / "telegram_bot.db")


def _now(now: Optional[datetime]) -> datetime:
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc)


def _hash(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()


class LinkStore:
    class TooMany(Exception):
        """More link codes in an hour than one account needs."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path is not None else default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=10, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "LinkStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # Codes ------------------------------------------------------------------------------------------------------

    def new_code(self, user_id: str, *, now: Optional[datetime] = None) -> str:
        """A fresh code for ``t.me/<bot>?start=<code>``; the account's earlier unused codes stop working."""
        moment = _now(now)
        user_id = str(user_id)
        recent = self.conn.execute("SELECT COUNT(*) FROM link_codes WHERE user_id = ? AND created_at > ?",
                                   (user_id, (moment - timedelta(hours=1)).isoformat())).fetchone()[0]
        if recent >= CODES_PER_HOUR:
            raise self.TooMany()
        code = secrets.token_urlsafe(24)
        with self.conn:
            self.conn.execute("DELETE FROM link_codes WHERE expires_at < ?",
                              ((moment - timedelta(days=1)).isoformat(),))
            self.conn.execute("UPDATE link_codes SET used_at = ? WHERE user_id = ? AND used_at IS NULL",
                              (moment.isoformat(), user_id))
            self.conn.execute("INSERT INTO link_codes (code_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                              (_hash(code), user_id, moment.isoformat(), (moment + CODE_TTL).isoformat()))
        return code

    def redeem(self, code: str, chat_id: int, *, now: Optional[datetime] = None) -> Tuple[str, Optional[str]]:
        """``("linked", user_id)``, or ``(reason, None)`` with reason unknown, used, expired or chat_taken."""
        moment = _now(now)
        if not code:
            return "unknown", None
        row = self.conn.execute("SELECT * FROM link_codes WHERE code_hash = ?", (_hash(code),)).fetchone()
        if row is None:
            return "unknown", None
        if row["used_at"] is not None:
            return "used", None
        if datetime.fromisoformat(row["expires_at"]) < moment:
            return "expired", None
        user_id = row["user_id"]
        owner = self.user_for(chat_id)
        if owner is not None and owner != user_id:
            return "chat_taken", None
        with self.conn:
            self.conn.execute("UPDATE link_codes SET used_at = ? WHERE code_hash = ?", (moment.isoformat(), _hash(code)))
            if self.chat_for(user_id) not in (None, chat_id):
                self.conn.execute("DELETE FROM live_messages WHERE user_id = ?", (user_id,))
            self.conn.execute("INSERT INTO links (user_id, chat_id, linked_at) VALUES (?, ?, ?) "
                              "ON CONFLICT (user_id) DO UPDATE SET chat_id = excluded.chat_id, "
                              "linked_at = excluded.linked_at", (user_id, int(chat_id), moment.isoformat()))
        return "linked", user_id

    # Links ------------------------------------------------------------------------------------------------------

    def link(self, user_id: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM links WHERE user_id = ?", (str(user_id),)).fetchone()
        return None if row is None else {"chat_id": row["chat_id"], "linked_at": row["linked_at"]}

    def chat_for(self, user_id: str) -> Optional[int]:
        row = self.conn.execute("SELECT chat_id FROM links WHERE user_id = ?", (str(user_id),)).fetchone()
        return None if row is None else row[0]

    def user_for(self, chat_id: int) -> Optional[str]:
        row = self.conn.execute("SELECT user_id FROM links WHERE chat_id = ?", (int(chat_id),)).fetchone()
        return None if row is None else row[0]

    def unlink_user(self, user_id: str) -> Optional[int]:
        """Deletes the account's chat id and live messages; returns the chat id it had, or None."""
        chat_id = self.chat_for(user_id)
        with self.conn:
            self.conn.execute("DELETE FROM links WHERE user_id = ?", (str(user_id),))
            self.conn.execute("DELETE FROM live_messages WHERE user_id = ?", (str(user_id),))
        return chat_id

    # Live messages ----------------------------------------------------------------------------------------------

    def live_message(self, user_id: str, bet_id: int) -> Optional[int]:
        row = self.conn.execute("SELECT message_id FROM live_messages WHERE user_id = ? AND bet_id = ?",
                                (str(user_id), int(bet_id))).fetchone()
        return None if row is None else row[0]

    def set_live_message(self, user_id: str, bet_id: int, chat_id: int, message_id: int) -> None:
        with self.conn:
            self.conn.execute("INSERT INTO live_messages (user_id, bet_id, chat_id, message_id) VALUES (?, ?, ?, ?) "
                              "ON CONFLICT (user_id, bet_id) DO UPDATE SET chat_id = excluded.chat_id, "
                              "message_id = excluded.message_id", (str(user_id), int(bet_id), int(chat_id),
                                                                   int(message_id)))

    def forget_live_message(self, user_id: str, bet_id: int) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM live_messages WHERE user_id = ? AND bet_id = ?", (str(user_id), int(bet_id)))

    # The update offset ------------------------------------------------------------------------------------------

    def offset(self) -> int:
        row = self.conn.execute("SELECT value FROM bot_state WHERE key = 'offset'").fetchone()
        return 0 if row is None else int(row[0])

    def set_offset(self, value: int) -> None:
        with self.conn:
            self.conn.execute("INSERT INTO bot_state (key, value) VALUES ('offset', ?) "
                              "ON CONFLICT (key) DO UPDATE SET value = excluded.value", (str(int(value)),))
