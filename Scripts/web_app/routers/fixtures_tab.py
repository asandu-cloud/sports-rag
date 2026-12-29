"""The Fixtures tab's routes (tracker D144). Public, and always on since D153: ``SPIX_FIXTURES_TAB`` pauses only the
live job; while it is off the tab shows the stored matches and the poller's last answers.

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
from typing import Annotated, Any, Dict, List, Mapping, Optional, Tuple

from fastapi import APIRouter, HTTPException, Path, Response

logger = logging.getLogger("web_app.fixtures_tab")
router = APIRouter(prefix="/api/fixtures-tab", tags=["fixtures-tab"])
WINDOW = timedelta(days=8)  # 7 days each way, and the adjoining UTC day for other timezones
NEAR_TTL, FAR_TTL = timedelta(seconds=60), timedelta(minutes=10)
TALLIES_KEPT = 5000
BUSY = "The daily data refresh is running. Try again in a few minutes."

_CACHE: Dict[str, Tuple[datetime, List[Dict[str, Any]]]] = {}
_TALLIES: "OrderedDict[str, Dict[str, int]]" = OrderedDict()  # a final match's tally never changes
_LOCK = threading.Lock()
_KICKOFFS: "OrderedDict[str, str]" = OrderedDict()  # for the Prices tab while the refresh writes
_FEED = None
_ARCHIVE = None


def _now() -> datetime:
    return datetime.now(timezone.utc)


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
            card = build_match_read_card(read, priced_check=match_reads.priced_check)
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
             "corners_home": live["corners"]["home"], "corners_away": live["corners"]["away"],
             "ht": live.get("ht"), "cards": live.get("cards")}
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

    now = _now()
    matchday = _parse_day(target_date, now)
    entries, stale = day_entries(matchday, now)
    body = {"schema_version": VERSION, "date": matchday.isoformat(), "generated_at": now.isoformat(),
            "live_count": sum(is_live(item["status"]) for item in entries), "stale": stale}
    body["matches"] = [live_only(item) for item in entries] if live else entries
    return body


# The match panel -------------------------------------------------------------------------------------------------

def _read_match(event_id: str):
    """The stored match (events, statistics, team ids) and its delivered reads, in one gate hold."""
    from data_platform.services import refresh_coordination
    from data_platform.services.fixtures_tab import stored_match
    from web_app.routers import match_reads

    with refresh_coordination.read_gate():
        base = stored_match(event_id)
        reads = (match_reads._get_match_read_service().list_delivered_for_fixture(event_id, surface="website",
                                                                                  limit=100) if base else [])
    return base, reads


def _match_read(reads, now: datetime, event_id: str):
    """``(card, canonical results, status)`` for the read the board showed at kickoff, or the one it shows now; None
    when there is neither."""
    from web_app.routers import match_reads

    shown = [read for read, _ in match_reads._shown_at_kickoff(reads, now=now)]
    current = [read for _, read in match_reads._current_reads(reads, now=now)]
    for read, status in [(read, "before_kickoff") for read in shown] + [(read, None) for read in current]:
        try:
            card = match_reads._card_from_read(read)  # the board's card, with the picks' evidence while it is on (D82)
        except ValueError:
            continue
        if status is None:
            status = "preliminary" if (card.get("timing") or {}).get("is_preliminary") else "ready"
        return card, (read.get("data") or {}).get("canonical_results"), status
    return None


def _read_block(card, canonical, status):
    from data_platform.services.research_match import read_block
    return read_block(card, canonical, status=status)


def _match_prices(event_id: str, kickoff: str, now: datetime):
    global _ARCHIVE
    from data_platform.services.fixture_prices import Archive
    try:
        _ARCHIVE = _ARCHIVE or Archive()
        return _ARCHIVE.match_prices(event_id, kickoff, now_iso=now.isoformat())
    except Exception as exc:
        logger.warning("Fixtures tab prices unavailable: %s", type(exc).__name__)
        return None


@router.get("/match/{event_id}")
def match(event_id: Annotated[str, Path(pattern=r"^\d{1,12}$")]) -> Dict[str, Any]:
    """One match's panel: the day's entry, its events and statistics, Spix's picks and read, and the prices."""
    from data_platform.services.fixtures_tab import (FINAL, NOT_STARTED, VERSION, answer_half_time_and_cards,
                                                     event_items, pick_items, read_summary, stats_from_answer,
                                                     stats_from_rows)
    from data_platform.services.market_results import half_time_and_cards
    from data_platform.services.refresh_coordination import RefreshBusy

    now = _now()
    try:
        base, reads = _read_match(event_id)
    except RefreshBusy:
        raise HTTPException(status_code=503, detail=BUSY, headers={"Retry-After": "600"})
    if base is None:
        raise HTTPException(status_code=404, detail="Spix doesn't know this match.")
    kickoff = datetime.fromisoformat(base["kickoff"])
    if not now.date() - WINDOW <= kickoff.date() <= now.date() + WINDOW:
        raise HTTPException(status_code=404, detail="This match is outside the Fixtures tab's days.")
    entries, _ = day_entries(kickoff.date(), now)
    item = next((entry for entry in entries if entry["event_id"] == event_id), None)
    if item is None:
        raise HTTPException(status_code=404, detail="This match is not on the Fixtures tab.")
    answer = _answers([event_id]).get(event_id)
    home_id, away_id = base["home_id"], base["away_id"]
    stored_final = str(base.get("status") or "").upper() in FINAL
    if answer and not stored_final:
        events, stats = event_items(answer.get("events"), home_id, away_id), stats_from_answer(answer, home_id, away_id)
    else:
        events, stats = event_items(base["events"], home_id, away_id), stats_from_rows(base["stats"])
    if item["status"] in NOT_STARTED:
        stats = None
    facts = None
    if item["status"] in FINAL:
        corners = {side: (stats or {}).get(side, {}).get("corners") for side in ("home", "away")}
        facts = {"status": item["status"], "home_goals": item["goals"]["home"], "away_goals": item["goals"]["away"],
                 "corners_home": corners["home"], "corners_away": corners["away"],
                 **(answer_half_time_and_cards(answer, home_id, away_id) if answer and not stored_final else
                    half_time_and_cards(base["events"], home=home_id, away=away_id,
                                        home_goals=item["goals"]["home"], away_goals=item["goals"]["away"],
                                        bookings=base.get("bookings")))}
    half_time, cards = (dict(zip(("home", "away"), pair)) if pair else None
                        for pair in ((facts or {}).get("ht"), (facts or {}).get("cards")))
    if answer and facts is None and item["status"] not in NOT_STARTED:  # from half-time on, while the match goes on
        halves = (answer.get("score") or {}).get("halftime") or {}
        if None not in (halves.get("home"), halves.get("away")):
            half_time = {side: halves[side] for side in ("home", "away")}
    found = _match_read(reads, now, event_id)
    read, picks = None, []
    if found is not None:
        card, canonical, status = found
        read = read_summary(_read_block(card, canonical, status))
        picks = pick_items(list((card.get("recommendations") or {}).get("most_likely") or [])[:3], facts)
    prices = _match_prices(event_id, base["kickoff"], now) or {}
    return {"schema_version": VERSION, "generated_at": now.isoformat(), **item, "events": events, "stats": stats,
            "half_time": half_time, "cards": cards, "picks": picks, "read": read,
            "prices": {"result": item["prices"]["result"],
                       "markets": prices.get("markets") or {"result": None, "goals": None, "btts": None,
                                                            "corners": None},
                       "history": prices.get("history") or [], "as_of": prices.get("as_of"),
                       "frozen": prices.get("frozen")}}


def _read_kickoff(event_id: str) -> Optional[str]:
    """A stored match's kickoff, or None when Spix does not know the match."""
    from data_platform.db import session_scope
    from data_platform.models import Fixture
    from data_platform.services import refresh_coordination

    with refresh_coordination.read_gate(), session_scope() as session:
        found = session.query(Fixture.kickoff_utc).filter(Fixture.api_football_id == int(event_id)).scalar()
    if found is None:
        return None
    return (found.replace(tzinfo=timezone.utc) if found.tzinfo is None else found.astimezone(timezone.utc)).isoformat()


@router.get("/match/{event_id}/prices")
def match_prices(event_id: Annotated[str, Path(pattern=r"^\d{1,12}$")]) -> Response:
    """Every archived price of a match up to kickoff, all 19 markets with their lines (``fixture-prices.v1``, D177)."""
    global _ARCHIVE
    from data_platform.services.fixture_prices import Archive
    from data_platform.services.refresh_coordination import RefreshBusy

    now = _now()
    try:
        kickoff = _read_kickoff(event_id)
        if kickoff is None:
            raise HTTPException(status_code=404, detail="Spix doesn't know this match.")
        with _LOCK:
            _KICKOFFS[event_id] = kickoff
            while len(_KICKOFFS) > TALLIES_KEPT:
                _KICKOFFS.popitem(last=False)
    except RefreshBusy:
        kickoff = _KICKOFFS.get(event_id)
        if kickoff is None:
            raise HTTPException(status_code=503, detail=BUSY, headers={"Retry-After": "600"})
    if not now.date() - WINDOW <= datetime.fromisoformat(kickoff).date() <= now.date() + WINDOW:
        raise HTTPException(status_code=404, detail="This match is outside the Fixtures tab's days.")
    try:
        _ARCHIVE = _ARCHIVE or Archive()
        answer = _ARCHIVE.every_price(event_id, kickoff, now_iso=now.isoformat())
    except Exception as exc:
        logger.warning("Fixtures tab price history unavailable: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="The prices can't be read right now. Try again in a minute.",
                            headers={"Retry-After": "60"})
    return Response(content=answer, media_type="application/json")
