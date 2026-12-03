"""The Fixtures tab's routes (tracker D144), behind ``SPIX_FIXTURES_TAB`` (404 while off). Public.

``/day/{date}`` lists every match of the public leagues on a UTC day, 7 days back to 7 days ahead: the stored match,
the live poller's answer (``live_feed``), whether its read is out, the prices before kickoff from the odds archive and
Spix's Most likely picks graded once it is over. ``?live=1`` gives only the live fields, for polling every minute.

The stored part is read inside ``read_gate()`` and kept for a minute (ten for days further away). While the refresh
writes, the last one is served with ``stale: true`` and fresh live fields, or 503 when there is none.
"""
import logging
import threading
from collections import OrderedDict
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple

from fastapi import APIRouter, HTTPException

logger = logging.getLogger("web_app.fixtures_tab")
router = APIRouter(prefix="/api/fixtures-tab", tags=["fixtures-tab"])
WINDOW = timedelta(days=8)  # 7 days each way, and the adjoining UTC day for other timezones
NEAR_TTL, FAR_TTL = timedelta(seconds=60), timedelta(minutes=10)
TALLIES_KEPT = 5000
BUSY = "The daily data refresh is running. Try again in a few minutes."

_CACHE: Dict[str, Tuple[datetime, List[Dict[str, Any]]]] = {}
_TALLIES: "OrderedDict[str, Dict[str, int]]" = OrderedDict()  # a final match's tally never changes
_LOCK = threading.Lock()
_FEED = None
_ARCHIVE = None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _enabled():
    from data_platform.services import live_feed
    if not live_feed.enabled():
        raise HTTPException(status_code=404, detail="Not Found")


def _parse_day(value: str, now: datetime) -> date:
    try:
        day = date.fromisoformat(value)
    except ValueError:
        raise HTTPException(status_code=400, detail="Use a date like 2026-12-05.")
    if not now.date() - WINDOW <= day <= now.date() + WINDOW:
        raise HTTPException(status_code=400, detail="Choose a date within 7 days of today.")
    return day


# Reading (stood in for by the tests) ----------------------------------------------------------------------------

def _read_day(day: date) -> Tuple[List[Dict[str, Any]], List[Mapping[str, Any]]]:
    """The stored matches with their Research team ids, and the day's delivered reads, in one gate hold."""
    from data_platform.services import refresh_coordination
    from data_platform.services.fixtures_tab import stored_day
    from data_platform.services.research_upcoming import board_team_ids
    from web_app.routers import match_reads

    with refresh_coordination.read_gate():
        rows = stored_day(day, match_reads.PUBLIC_MATCH_READ_LEAGUES)
        teams = board_team_ids([row["event_id"] for row in rows])
        service, reads = match_reads._get_match_read_service(), []
        for league in match_reads.PUBLIC_MATCH_READ_LEAGUES:
            reads += match_reads._load_matchday_reads(service, league=league, target_date=day)
    for row in rows:
        row.update(teams.get(row["event_id"], {"home_team_id": None, "away_team_id": None}))
    return rows, reads


def _read_states(reads, now: datetime) -> Tuple[set, Dict[str, List[Mapping[str, Any]]]]:
    """The fixtures whose read the board shows now, and each started match's Most likely picks as shown at kickoff."""
    from data_platform.services.match_read_cards import MatchReadCardError, build_match_read_card
    from web_app.routers import match_reads

    current = {fixture_id for fixture_id, _ in match_reads._current_reads(reads, now=now)}
    shown: Dict[str, List[Mapping[str, Any]]] = {}
    for read, _ in match_reads._shown_at_kickoff(reads, now=now):
        try:
            card = build_match_read_card(read)
        except MatchReadCardError:
            continue
        block = card.get("recommendations") or {}
        shown[str((card.get("fixture") or {}).get("event_id"))] = list(block.get("most_likely") or [])[:3]
    return current, shown


def _day_prices(rows, now: datetime) -> Dict[str, Dict[str, Any]]:
    global _ARCHIVE
    from data_platform.services.fixture_prices import Archive
    try:
        _ARCHIVE = _ARCHIVE or Archive()
        return _ARCHIVE.day_prices(rows, now_iso=now.isoformat())
    except Exception as exc:  # prices are extra: a broken archive leaves them out
        logger.warning("Fixtures tab prices unavailable: %s", type(exc).__name__)
        return {}


def _answers(event_ids: List[str]) -> Dict[str, Mapping[str, Any]]:
    global _FEED
    from data_platform.services.live_feed import Feed
    try:
        _FEED = _FEED or Feed()
        return {event_id: kept["row"] for event_id, kept in _FEED.latest(event_ids).items()}
    except Exception as exc:
        logger.warning("Fixtures tab live feed unavailable: %s", type(exc).__name__)
        return {}


# Building ---------------------------------------------------------------------------------------------------------

def _stored(day: date, now: datetime) -> Tuple[List[Dict[str, Any]], bool]:
    """The day's stored part (matches, read state, prices, picks shown), at most a minute old, or the last one while
    the refresh writes."""
    from data_platform.config import load_match_read_worker_settings
    from data_platform.services.fixtures_tab import read_state
    from data_platform.services.refresh_coordination import RefreshBusy

    key = day.isoformat()
    with _LOCK:
        cached = _CACHE.get(key)
    ttl = NEAR_TTL if abs((day - now.date()).days) <= 1 else FAR_TTL
    if cached and now - cached[0] < ttl:
        return cached[1], False
    try:
        rows, reads = _read_day(day)
    except RefreshBusy:
        if cached:
            return cached[1], True
        raise HTTPException(status_code=503, detail=BUSY, headers={"Retry-After": "600"})
    current, shown = _read_states(reads, now)
    prices = _day_prices(rows, now)
    try:
        outlook = load_match_read_worker_settings().outlook_hours
    except Exception:
        outlook = 48
    for row in rows:
        kickoff = datetime.fromisoformat(row["kickoff"])
        row["read"] = read_state(kickoff, now, current=row["event_id"] in current,
                                 shown_at_kickoff=row["event_id"] in shown, outlook_hours=outlook)
        row["prices"] = prices.get(row["event_id"])
        row["shown_picks"] = shown.get(row["event_id"])
    with _LOCK:
        _CACHE[key] = (now, rows)
        for old in [k for k, (at, _) in _CACHE.items() if now - at > timedelta(hours=1)]:
            _CACHE.pop(old, None)
    return rows, False


def _tally(row: Mapping[str, Any], live: Mapping[str, Any]) -> Optional[Dict[str, int]]:
    from data_platform.services.fixtures_tab import FINAL, tally
    from data_platform.services.home_wins import grade

    if row["event_id"] in _TALLIES:
        return _TALLIES[row["event_id"]]
    picks = row.get("shown_picks")
    if not picks or live["status"] not in FINAL:
        return None
    facts = {"status": live["status"], "home_goals": live["goals"]["home"], "away_goals": live["goals"]["away"],
             "corners_home": live["corners"]["home"], "corners_away": live["corners"]["away"]}
    found = tally([grade(pick, facts) for pick in picks])
    if found is not None and str(row.get("status") or "").upper() in FINAL:
        with _LOCK:
            _TALLIES[row["event_id"]] = found
            while len(_TALLIES) > TALLIES_KEPT:
                _TALLIES.popitem(last=False)
    return found


def day_entries(day: date, now: datetime) -> Tuple[List[Dict[str, Any]], bool]:
    from data_platform.services.fixtures_tab import entry, live_fields
    rows, stale = _stored(day, now)
    answers = _answers([row["event_id"] for row in rows])
    entries = []
    for row in rows:
        live = live_fields(row, answers.get(row["event_id"]))
        entries.append(entry(row, live, read=row["read"], prices=row["prices"], picks=_tally(row, live)))
    return entries, stale


@router.get("/day/{target_date}")
def day(target_date: str, live: bool = False) -> Dict[str, Any]:
    """Every match of the public leagues on a UTC day (``fixtures-tab.v1``)."""
    from data_platform.services.fixtures_tab import VERSION, is_live, live_only

    _enabled()
    now = _now()
    matchday = _parse_day(target_date, now)
    entries, stale = day_entries(matchday, now)
    body = {"schema_version": VERSION, "date": matchday.isoformat(), "generated_at": now.isoformat(),
            "live_count": sum(is_live(item["status"]) for item in entries), "stale": stale}
    body["matches"] = [live_only(item) for item in entries] if live else entries
    return body
