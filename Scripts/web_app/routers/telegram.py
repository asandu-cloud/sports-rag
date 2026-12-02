"""Linking a member's Telegram chat to their account (tracker D143 phase 3), behind ``SPIX_TELEGRAM_BOT`` (404 while
off).

The website hands out a one-time deep link to the SpixTracker bot; the member presses Start there and the bot redeems
the code (``web_app.telegram_bot``). The chat id never leaves ``Index/telegram_bot.db``: these routes say only whether
the account is linked and since when. Unlinking here deletes the link and tells the tracker to stop delivery.
"""
import logging
import os
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException

from web_app.auth import get_current_user
from web_app.telegram_links import CODE_TTL, PRIVACY_LINE, LinkStore

logger = logging.getLogger("web_app.telegram")
router = APIRouter(prefix="/api/telegram", tags=["telegram"])


def enabled() -> bool:
    return os.environ.get("SPIX_TELEGRAM_BOT", "").strip().lower() == "on"


def bot_username() -> str:
    return os.environ.get("SPIX_TELEGRAM_BOT_USERNAME", "").strip().lstrip("@") or "SpixTrackerBot"


def _refuse(status: int, kind: str, message: str):
    raise HTTPException(status_code=status, detail={"kind": kind, "message": message})


def _member(user):
    if not enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    if user is None:
        _refuse(401, "sign_in", "Sign in to connect Telegram.")
    return user


@router.get("")
def status(user: Optional[Dict[str, Any]] = Depends(get_current_user)):
    user = _member(user)
    with LinkStore() as links:
        link = links.link(str(user["id"]))
    return {"linked": link is not None, "linked_at": link and link["linked_at"], "bot": bot_username()}


@router.post("/link")
def new_link(user: Optional[Dict[str, Any]] = Depends(get_current_user)):
    user = _member(user)
    with LinkStore() as links:
        try:
            code = links.new_code(str(user["id"]))
        except LinkStore.TooMany:
            _refuse(429, "too_many", "Too many links in the last hour. Try again later.")
    return {"url": f"https://t.me/{bot_username()}?start={code}", "expires_in": int(CODE_TTL.total_seconds()),
            "privacy": PRIVACY_LINE}


@router.delete("/link")
def unlink(user: Optional[Dict[str, Any]] = Depends(get_current_user)):
    from data_platform.services.bet_tracker_store import Store

    user = _member(user)
    with LinkStore() as links:
        links.unlink_user(str(user["id"]))
    with Store() as store:
        store.stop_delivery(str(user["id"]))
    return {"linked": False}
