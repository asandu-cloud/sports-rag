"""What the SpixTracker bot says back (tracker D143 phase 3): commands and button presses from Telegram updates.

A chat is linked to an account only through ``/start <code>`` with a code the website handed out. Everything else
needs a linked private chat: an unlinked one gets one line pointing to the website, a group gets one refusal. A button
acts only on the pressing chat's own account, and the store checks a bet belongs to it. Replies follow the plan's
never list: no prices, no bookmakers, no other bet.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
from zoneinfo import ZoneInfo

from web_app.telegram_links import PRIVACY_LINE

logger = logging.getLogger("web_app.telegram_bot")
LONDON = ZoneInfo("Europe/London")
FOREVER = "2100-01-01T00:00:00+00:00"
QUIET = ("23:00", "08:00")
MAX_BETS = 10

NOT_LINKED = ("This chat isn't connected to Spix yet. To connect, open My bets on Spix and tap "
              "\"Get updates on Telegram\".")
GROUP = "Spix sends bet updates in a private chat only."
CONNECTED = ("Connected. Spix will message you here about the bets you track: by default only when a leg is won or "
             "lost, and at full time. /settings changes that, /help explains the rest.")
REFUSED = {
    "expired": "That link has expired. Open My bets on Spix and tap \"Get updates on Telegram\" for a new one.",
    "used": "That link doesn't work any more. Open My bets on Spix and tap \"Get updates on Telegram\" for a new one.",
    "unknown": "That link doesn't work. Open My bets on Spix and tap \"Get updates on Telegram\" for a new one.",
    "chat_taken": "This chat is already connected to another Spix account. Send /unlink first, then use the new link.",
}
HELP = ("Spix follows the bets you track on Spix and tells you here how each leg stands.\n\n"
        "/bets: the bets you're following\n/settings: decisions only or every update, quiet hours\n"
        "/pause and /resume: hold messages for a while\n/unlink: disconnect this chat\n\n"
        "Cards are counted Spix's way: a yellow is 1, a red is 2, at most 3 per player. Where you placed the bet may "
        "count differently, and it settles the bet by its own rules.\n\n"
        f"{PRIVACY_LINE}\n\n18+. Gambling can be addictive: GamCare 0808 8020 133.")
COMMANDS = "Commands: /bets, /settings, /pause, /resume, /unlink, /help."
MODE_WORDS = {"decisions": "Decisions only (a leg won or lost, full time)", "every": "Every update"}


def _command(text: str) -> Tuple[str, str]:
    head, _, rest = text.strip().partition(" ")
    return head.split("@", 1)[0].lower(), rest.strip()


class Bot:
    def __init__(self, client: Any, links: Any, store: Any, *,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.client, self.links, self.store, self.now = client, links, store, now

    def say(self, chat_id: int, text: str, buttons: Optional[List[List[Tuple[str, str]]]] = None) -> None:
        self.client.send_message(chat_id, text, buttons=buttons)

    # Updates ----------------------------------------------------------------------------------------------------

    def handle(self, update: Mapping[str, Any]) -> None:
        if "callback_query" in update:
            self._press(update["callback_query"])
            return
        message = update.get("message") or {}
        chat, text = message.get("chat") or {}, message.get("text")
        if not chat or not isinstance(text, str):
            return
        chat_id = int(chat["id"])
        if chat.get("type") != "private":
            if text.startswith("/"):
                self.say(chat_id, GROUP)
            return
        command, argument = _command(text)
        if command == "/help":
            self.say(chat_id, HELP)
            return
        if command == "/start" and argument:
            self._link(chat_id, argument)
            return
        user = self.links.user_for(chat_id)
        if user is None:
            self.say(chat_id, NOT_LINKED)
            return
        handler = {"/start": self._welcome, "/bets": self._bets, "/settings": self._settings, "/pause": self._pause,
                   "/resume": self._resume, "/unlink": self._unlink}.get(command, self._unknown)
        handler(chat_id, user)

    def _link(self, chat_id: int, code: str) -> None:
        result, user = self.links.redeem(code, chat_id, now=self.now())
        if result != "linked":
            self.say(chat_id, REFUSED.get(result, REFUSED["unknown"]))
            return
        self.store.start_delivery(user)
        logger.info("Telegram chat linked to an account")
        self.say(chat_id, CONNECTED)

    # Commands ---------------------------------------------------------------------------------------------------

    def _welcome(self, chat_id: int, user: str) -> None:
        self.say(chat_id, "This chat is connected to Spix. " + COMMANDS)

    def _unknown(self, chat_id: int, user: str) -> None:
        self.say(chat_id, COMMANDS)

    def _bets(self, chat_id: int, user: str) -> None:
        from data_platform.services.bet_tracker_messages import live_text

        bets = self.store.list_bets(user, status="tracking")
        if not bets:
            self.say(chat_id, "You aren't following any bets. Track one from the slip on Spix.")
            return
        for bet in bets[:MAX_BETS]:
            legs = live_text(bet, now=self.now()).splitlines()[1:-1]
            heading = f"{bet.get('name') or 'Your bet'}" + (" (muted)" if bet["muted"] else "")
            button = ("Unmute", f"mute:{bet['id']}:0") if bet["muted"] else ("Mute this bet", f"mute:{bet['id']}:1")
            self.say(chat_id, "\n".join([heading, *legs]), [[button]])
        if len(bets) > MAX_BETS:
            self.say(chat_id, f"And {len(bets) - MAX_BETS} more on Spix, under My bets.")

    def _settings(self, chat_id: int, user: str) -> None:
        settings = self.store.get_settings(user)
        quiet = (f"{settings['quiet_from']} to {settings['quiet_to']}" if settings["quiet_from"] else "none")
        self.say(chat_id, f"Messages: {MODE_WORDS.get(settings['mode'], settings['mode'])}.\nQuiet hours: {quiet}.",
                 [[("Decisions only", "set:mode:decisions"), ("Every update", "set:mode:every")],
                  [(f"Quiet {QUIET[0]}–{QUIET[1]}", "set:quiet:on"), ("No quiet hours", "set:quiet:off")]])

    def _pause(self, chat_id: int, user: str) -> None:
        self.say(chat_id, "Pause messages for how long? Each bet's live message keeps updating silently.",
                 [[("2 hours", "pause:2h"), ("Until 08:00", "pause:morning"), ("Until I resume", "pause:off")]])

    def _resume(self, chat_id: int, user: str) -> None:
        self.store.set_settings(user, paused_until=None)
        self.say(chat_id, "Messages are back on.")

    def _unlink(self, chat_id: int, user: str) -> None:
        self.links.unlink_user(user)
        self.store.stop_delivery(user)
        logger.info("Telegram chat unlinked")
        self.say(chat_id, "Disconnected. Spix has deleted this chat's details. Your bets stay on Spix, under My bets.")

    # Buttons ----------------------------------------------------------------------------------------------------

    def _press(self, press: Mapping[str, Any]) -> None:
        chat = ((press.get("message") or {}).get("chat")) or {}
        user = self.links.user_for(int(chat["id"])) if chat.get("type") == "private" else None
        answer = "Connect this chat on Spix first." if user is None else self._act(user, str(press.get("data") or ""))
        self.client.answer_callback(press["id"], answer)

    def _act(self, user: str, data: str) -> Optional[str]:
        parts = data.split(":")
        try:
            if parts[0] == "mute" and len(parts) == 3 and parts[2] in ("0", "1"):
                muted = parts[2] == "1"
                if not self.store.set_muted(user, int(parts[1]), muted):
                    return "That bet isn't here any more."
                return "Muted" if muted else "Unmuted"
            if data in ("set:mode:decisions", "set:mode:every"):
                self.store.set_settings(user, mode=parts[2])
                return MODE_WORDS[parts[2]].split(" (")[0]
            if data == "set:quiet:on":
                self.store.set_settings(user, quiet_from=QUIET[0], quiet_to=QUIET[1])
                return f"Quiet from {QUIET[0]} to {QUIET[1]}"
            if data == "set:quiet:off":
                self.store.set_settings(user, quiet_from=None, quiet_to=None)
                return "No quiet hours"
            if data in ("pause:2h", "pause:morning", "pause:off"):
                self.store.set_settings(user, paused_until=self._until(parts[1]))
                return "Paused. /resume turns messages back on."
        except ValueError:
            pass
        return "That button doesn't work any more."

    def _until(self, choice: str) -> str:
        now = self.now()
        if choice == "2h":
            return (now + timedelta(hours=2)).astimezone(timezone.utc).isoformat()
        if choice == "morning":
            local = now.astimezone(LONDON)
            morning = local.replace(hour=8, minute=0, second=0, microsecond=0)
            if morning <= local:
                morning = (local + timedelta(days=1)).replace(hour=8, minute=0, second=0, microsecond=0)
            return morning.astimezone(timezone.utc).isoformat()
        return FOREVER
