"""Delivering the bet tracker's outbox to Telegram (tracker D143 phase 3).

The outbox belongs to the tracker and is read only through its store: whatever ``pending_messages`` hands out is meant
to be sent, since mute, pause, quiet hours and the member's setting were applied when it was queued. A ping is a new
message with sound. A live row is the bet's one self-updating message: the first is sent silently and every later one
edits it (edits make no sound).

Outcomes go back as ``mark_sent`` or ``mark_failed`` with a short code. A blocked bot or a deleted chat removes the
link and calls ``stop_delivery``. Trouble on Telegram's side (rate limit, network, server, a refused token) leaves the
message queued and ends the round, so nothing is lost. Pacing keeps well under Telegram's limits: at least 1.1 s
between messages to one chat and at most 20 a second overall.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, Optional

from web_app.telegram_bot.client import TelegramError

logger = logging.getLogger("web_app.telegram_bot")
UNLINK = {"blocked", "chat_gone"}
STOP = {"rate_limited", "network", "server", "unauthorized"}


class Sender:
    def __init__(self, client: Any, links: Any, store: Any, *, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep, per_chat: float = 1.1, per_second: int = 20) -> None:
        self.client, self.links, self.store = client, links, store
        self.clock, self.sleep, self.per_chat, self.per_second = clock, sleep, per_chat, per_second
        self._last_chat: Dict[int, float] = {}
        self._last_any: Optional[float] = None

    def _pace(self, chat_id: int) -> None:
        now = self.clock()
        waits = [0.0]
        if self._last_any is not None:
            waits.append(self._last_any + 1.0 / self.per_second - now)
        if chat_id in self._last_chat:
            waits.append(self._last_chat[chat_id] + self.per_chat - now)
        if max(waits) > 0:
            self.sleep(max(waits))

    def _sent(self, chat_id: int) -> None:
        self._last_any = self._last_chat[chat_id] = self.clock()

    def _buttons(self, user: str, bet_id: Optional[int]):
        bet = self.store.get_bet(user, bet_id) if bet_id is not None else None
        if bet is None:
            return None
        return [[("Unmute", f"mute:{bet_id}:0")]] if bet["muted"] else [[("Mute this bet", f"mute:{bet_id}:1")]]

    def _live(self, message: Dict[str, Any], chat_id: int) -> int:
        user, bet_id = message["user_id"], message["bet_id"]
        buttons = self._buttons(user, bet_id)
        existing = self.links.live_message(user, bet_id) if bet_id is not None else None
        if existing is not None:
            try:
                self.client.edit_message(chat_id, existing, message["text"], buttons=buttons)
                return existing
            except TelegramError as error:
                if error.kind == "not_modified":
                    return existing
                if error.kind != "message_gone":
                    raise
        message_id = self.client.send_message(chat_id, message["text"], silent=True, buttons=buttons)
        if bet_id is not None:
            self.links.set_live_message(user, bet_id, chat_id, message_id)
        return message_id

    def send_round(self, limit: int = 50) -> Dict[str, Any]:
        """One pass over what is pending. ``stopped`` names the trouble that ended the round early, if any."""
        report: Dict[str, Any] = {"sent": 0, "failed": 0, "stopped": None, "retry_after": None}
        gone = set()  # members who blocked the bot this round: stop_delivery already dropped the rest
        for message in self.store.pending_messages(limit):
            user = message["user_id"]
            if user in gone:
                continue
            chat_id = self.links.chat_for(user)
            if chat_id is None:
                self.store.mark_failed(message["id"], "not_linked")
                report["failed"] += 1
                continue
            self._pace(chat_id)
            try:
                if message["live"]:
                    telegram_id = self._live(message, chat_id)
                else:
                    telegram_id = self.client.send_message(chat_id, message["text"])
            except TelegramError as error:
                if error.kind in STOP:
                    logger.warning("Telegram sending paused (%s)", error.kind)
                    report.update(stopped=error.kind, retry_after=error.retry_after)
                    return report
                report["failed"] += 1
                if error.kind in UNLINK:
                    self.store.mark_failed(message["id"], "blocked")
                    self.links.unlink_user(user)
                    self.store.stop_delivery(user)
                    gone.add(user)
                    logger.info("A member blocked the bot or deleted the chat; link removed")
                else:
                    self.store.mark_failed(message["id"], "bad_request")
                    logger.warning("Telegram refused a message (%s)", error.kind)
                continue
            finally:
                self._sent(chat_id)
            self.store.mark_sent(message["id"], telegram_id)
            report["sent"] += 1
        return report
