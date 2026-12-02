"""The Telegram Bot API calls the SpixTracker bot makes (tracker D143 phase 3).

Every request URL holds the bot's token (``/bot<token>/<method>``), so nothing here lets a URL reach a message, a log
line or a traceback: failures become a ``TelegramError`` with a short ``kind`` and no chained exception, and
``redact`` takes the token out of any text that might still hold it. httpx logs each request's URL at INFO, so its
loggers are held at WARNING. Messages are plain text with link previews off.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

API = "https://api.telegram.org"
Buttons = Sequence[Sequence[Tuple[str, str]]]
_TOKEN_IN_TEXT = re.compile(r"bot\d+:[A-Za-z0-9_-]+")
for _name in ("httpx", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)


def redact(text: str, token: Optional[str]) -> str:
    text = str(text)
    if token:
        text = text.replace(token, "<token>")
    return _TOKEN_IN_TEXT.sub("bot<token>", text)


class TelegramError(Exception):
    """``kind``: blocked, chat_gone, rate_limited, not_modified, message_gone, bad_request, unauthorized, server or
    network. ``retry_after`` is Telegram's wait in seconds when rate limited."""

    def __init__(self, kind: str, retry_after: Optional[float] = None) -> None:
        super().__init__(kind)
        self.kind = kind
        self.retry_after = retry_after


def _kind(status: int, description: str) -> str:
    text = description.lower()
    if status == 429:
        return "rate_limited"
    if status == 401:
        return "unauthorized"
    if status == 403:
        return "blocked"
    if status >= 500:
        return "server"
    if "not modified" in text:
        return "not_modified"
    if "message to edit not found" in text or "can't be edited" in text:
        return "message_gone"
    if "chat not found" in text:
        return "chat_gone"
    return "bad_request"


def _markup(buttons: Optional[Buttons]) -> Optional[Dict[str, Any]]:
    if not buttons:
        return None
    return {"inline_keyboard": [[{"text": text, "callback_data": data} for text, data in row] for row in buttons]}


class TelegramClient:
    def __init__(self, token: str, *, transport: Optional[httpx.BaseTransport] = None, timeout: float = 40.0) -> None:
        if not token:
            raise ValueError("no bot token")
        self._token = token
        self._http = httpx.Client(timeout=timeout, transport=transport)

    def close(self) -> None:
        self._http.close()

    def call(self, method: str, **params: Any) -> Any:
        payload = {name: value for name, value in params.items() if value is not None}
        try:
            response = self._http.post(f"{API}/bot{self._token}/{method}", json=payload)
            body = response.json()
        except (httpx.HTTPError, ValueError):
            raise TelegramError("network") from None
        if isinstance(body, dict) and body.get("ok"):
            return body.get("result")
        body = body if isinstance(body, dict) else {}
        status = int(body.get("error_code") or response.status_code or 0)
        retry = (body.get("parameters") or {}).get("retry_after")
        raise TelegramError(_kind(status, str(body.get("description") or "")),
                            retry_after=float(retry) if retry is not None else None) from None

    def get_me(self) -> Dict[str, Any]:
        return self.call("getMe")

    def get_updates(self, *, offset: int, timeout: int) -> List[Dict[str, Any]]:
        return self.call("getUpdates", offset=offset, timeout=timeout, allowed_updates=["message", "callback_query"])

    def send_message(self, chat_id: int, text: str, *, silent: bool = False,
                     buttons: Optional[Buttons] = None) -> int:
        result = self.call("sendMessage", chat_id=chat_id, text=text, disable_notification=silent or None,
                           link_preview_options={"is_disabled": True}, reply_markup=_markup(buttons))
        return int(result["message_id"])

    def edit_message(self, chat_id: int, message_id: int, text: str, *, buttons: Optional[Buttons] = None) -> None:
        self.call("editMessageText", chat_id=chat_id, message_id=message_id, text=text,
                  link_preview_options={"is_disabled": True}, reply_markup=_markup(buttons))

    def answer_callback(self, callback_id: str, text: Optional[str] = None) -> None:
        self.call("answerCallbackQuery", callback_query_id=callback_id, text=text)
