"""The SpixTracker bot job (tracker D143 phase 3): off unless ``SPIX_TELEGRAM_BOT`` is on.

Long polling, so no public web address is needed: each cycle asks Telegram for new commands (waiting up to a few
seconds), answers them, then sends one round of the tracker's outbox. The update offset is saved after each update, so
an update that fails is skipped rather than repeated forever. Trouble on Telegram's side backs off (Telegram's own
wait when rate limited, otherwise 2, 4, 8… up to 60 s); a refused token stops the job. Errors are logged by type only.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Optional

from web_app.telegram_bot.client import TelegramClient, TelegramError
from web_app.telegram_bot.commands import Bot
from web_app.telegram_bot.sender import Sender

logger = logging.getLogger("web_app.telegram_bot")
POLL_SECONDS = 5
MAX_BACKOFF = 60


def enabled() -> bool:
    return os.environ.get("SPIX_TELEGRAM_BOT", "").strip().lower() == "on"


def token() -> str:
    return os.environ.get("SPIX_TELEGRAM_BOT_TOKEN", "").strip()


def _cycle(client: Any, links: Any, bot: Bot, sender: Sender, *, timeout: int) -> Optional[float]:
    """One cycle; returns how long to wait before the next when Telegram is in trouble, else None."""
    for update in client.get_updates(offset=links.offset(), timeout=timeout):
        try:
            bot.handle(update)
        except TelegramError as error:
            if error.kind == "unauthorized":
                raise
            logger.warning("Telegram reply failed (%s)", error.kind)
        except Exception as exc:
            logger.warning("Telegram update skipped (%s)", type(exc).__name__)
        finally:
            links.set_offset(int(update["update_id"]) + 1)
    report = sender.send_round()
    if report["sent"] or report["failed"]:
        logger.info("Telegram round: %s sent, %s failed", report["sent"], report["failed"])
    if report["stopped"] == "unauthorized":
        raise TelegramError("unauthorized")
    if report["stopped"]:
        return report["retry_after"] or 0.0
    return None


def run(*, once: bool = False, client: Any = None, links: Any = None, store: Any = None,
        sleep: Callable[[float], None] = time.sleep, cycles: Optional[int] = None) -> int:
    """0 when done or off, 2 without a token, 3 when Telegram refuses the token."""
    if not enabled():
        logger.info("SpixTracker bot is off (SPIX_TELEGRAM_BOT).")
        return 0
    if client is None and not token():
        logger.error("SPIX_TELEGRAM_BOT_TOKEN is not set; the owner adds it to .env.")
        return 2
    from data_platform.services.bet_tracker_store import Store
    from web_app.telegram_links import LinkStore

    own_client, own_links, own_store = client is None, links is None, store is None
    client = client or TelegramClient(token())
    links = links or LinkStore()
    store = store or Store()
    bot, sender = Bot(client, links, store), Sender(client, links, store)
    failures, done = 0, 0
    try:
        while True:
            wait: Optional[float]
            try:
                wait = _cycle(client, links, bot, sender, timeout=0 if once else POLL_SECONDS)
            except TelegramError as error:
                if error.kind == "unauthorized":
                    logger.error("Telegram refused the bot token; the job stops.")
                    return 3
                logger.warning("Telegram unavailable (%s)", error.kind)
                wait = error.retry_after or 0.0
            except Exception as exc:
                logger.warning("SpixTracker bot cycle failed (%s)", type(exc).__name__)
                wait = 0.0
            done += 1
            if once or (cycles is not None and done >= cycles):
                return 0
            if wait is None:
                failures = 0
            elif wait:
                sleep(wait)
            else:
                failures += 1
                sleep(min(MAX_BACKOFF, 2 ** failures))
    finally:
        if own_client:
            client.close()
        if own_links:
            links.close()
        if own_store:
            store.close()


def check() -> int:
    """For the owner, once the token is in ``.env``: one ``getMe`` call, printing the bot's username only."""
    if not token():
        print("SPIX_TELEGRAM_BOT_TOKEN is not set.")
        return 2
    client = TelegramClient(token())
    try:
        print(f"Token works: @{client.get_me().get('username')}")
        return 0
    except TelegramError as error:
        print(f"Telegram refused the check ({error.kind}).")
        return 3
    finally:
        client.close()
