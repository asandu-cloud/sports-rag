"""``GET /api/parlays`` (tracker D171): the day's mixed parlays for the parlays tab and the match cards, and
``/api/parlays/recent`` (D178), the tab's two weeks. Public, like the match cards' other picks.

Reads the parlays' own file and the odds archive read-only, and the matches' names in one short query inside
``read_gate()``. While the refresh writes, the names already known still serve; 503 when there are none.
"""
import threading
from collections import OrderedDict
from datetime import date as Date
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query

from data_platform.services.mixed_parlays_store import DEFAULT_PATH as PATH
from data_platform.services.price_table import ARCHIVE

router = APIRouter(prefix="/api/parlays", tags=["parlays"])
TTL = timedelta(seconds=60)
KEPT = 500
BUSY = "The daily data refresh is running. Try again in a few minutes."
_CACHE: "OrderedDict[Tuple, Tuple[datetime, Dict[str, Any]]]" = OrderedDict()
_FACTS: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()
_LOCK = threading.Lock()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _read_facts(ids: List[int]) -> Dict[int, Dict[str, Any]]:
    from data_platform.db import session_scope
    from data_platform.services import refresh_coordination
    from data_platform.services.mixed_parlays_view import match_facts

    with refresh_coordination.read_gate(), session_scope() as session:
        return match_facts(session, ids)


def _live(ids: List[int]) -> Dict[int, Dict[str, Any]]:
    """The live poller's last answer for these matches, from its own file, as the Fixtures tab reads it."""
    from web_app.routers.fixtures_tab import _answers

    return {int(event_id): answer for event_id, answer in _answers([str(number) for number in ids]).items()}


def _trim(kept: OrderedDict) -> None:
    while len(kept) > KEPT:
        kept.popitem(last=False)


def _facts(ids: List[int]) -> Dict[int, Dict[str, Any]]:
    from data_platform.services.refresh_coordination import RefreshBusy
    try:
        found = _read_facts(ids)
    except RefreshBusy:
        with _LOCK:
            if any(number not in _FACTS for number in ids):
                raise
            return {number: _FACTS[number] for number in ids}
    with _LOCK:
        _FACTS.update(found)
        _trim(_FACTS)
    return dict(found)


def _answer(key: Tuple, work_out) -> Dict[str, Any]:
    """``work_out(now)``, kept for a minute."""
    from data_platform.services.refresh_coordination import RefreshBusy

    now = _now()
    with _LOCK:
        kept = _CACHE.get(key)
    if kept and timedelta(0) <= now - kept[0] < TTL:
        return kept[1]
    try:
        body = work_out(now)
    except RefreshBusy:
        raise HTTPException(status_code=503, detail=BUSY, headers={"Retry-After": "600"})
    with _LOCK:
        _CACHE[key] = (now, body)
        _trim(_CACHE)
    return body


@router.get("")
def parlays(date: Optional[str] = None,
            event_id: Annotated[Optional[str], Query(pattern=r"^\d{1,12}$")] = None) -> Dict[str, Any]:
    """A day's mixed parlays (``parlays.v1``, Romanian day, today by default), or those one match is in."""
    from data_platform.services.mixed_parlays_view import answer

    if date is not None:
        try:
            date = Date.fromisoformat(date).isoformat()
        except ValueError:
            raise HTTPException(status_code=400, detail="Use a date like 2026-12-30.")
    return _answer((date, event_id), lambda now: answer(PATH, now=now, archive=ARCHIVE, facts=_facts, day=date,
                                                        event_id=event_id, live=_live))


@router.get("/recent")
def recent() -> Dict[str, Any]:
    """Today's parlays and the 14 days' before it (``parlays-recent.v1``, D178)."""
    from data_platform.services import mixed_parlays_view

    return _answer(("recent",), lambda now: mixed_parlays_view.recent(PATH, now=now, archive=ARCHIVE, facts=_facts,
                                                                     live=_live))
