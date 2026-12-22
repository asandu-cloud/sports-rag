"""The bet tracker's routes (tracker D143): a signed-in member saves the slip's legs as a tracked bet and reads it
back as ``bet-tracker.v1``, behind ``SPIX_BET_TRACKER`` (404 while off).

A bet is kept in the tracker's own file (``Index/bet_tracker.db``), never in ``platform.db``. Each leg's match
(teams, kickoff, league) is copied in from the stored schedule, read inside ``read_gate()``. While the refresh writes,
the slip's own details are kept and the tracker takes the names and kickoff from the feed. A free account tracks one bet
at a time and a paid one has no limit (the plan's proposal, owner to confirm). Telegram linking is cyber's.
"""
import logging
import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from web_app.auth import TIER_HIERARCHY, get_current_user

logger = logging.getLogger("web_app.bets")
router = APIRouter(prefix="/api/bets", tags=["bets"])
LIMITS = {"free": 1, "paid": None}
PAID_STATUSES = {"active", "trial"}
MAX_LEGS = 20
FINISHED = {"FT", "AET", "PEN", "CANC", "ABD", "AWD", "WO"}


class LegBody(BaseModel):
    event_id: str = Field(pattern=r"^[0-9]{1,12}$")
    market: str = Field(max_length=20)
    side: str = Field(max_length=20)
    line: Optional[float] = None
    # the slip's own details, used only while the stored schedule cannot be read
    home_team: Optional[str] = Field(default=None, max_length=80)
    away_team: Optional[str] = Field(default=None, max_length=80)
    kickoff: Optional[str] = Field(default=None, max_length=40)
    league: Optional[str] = Field(default=None, max_length=20)


class BetBody(BaseModel):
    name: Optional[str] = Field(default=None, max_length=60)
    legs: List[LegBody] = Field(min_length=1, max_length=MAX_LEGS)


class PatchBody(BaseModel):
    name: Optional[str] = Field(default=None, max_length=60)
    muted: Optional[bool] = None


class SettingsBody(BaseModel):
    mode: Optional[str] = None
    quiet_from: Optional[str] = None
    quiet_to: Optional[str] = None
    paused_until: Optional[str] = None


def enabled() -> bool:
    return os.environ.get("SPIX_BET_TRACKER", "").strip().lower() == "on"


def plan(user: Dict[str, Any]) -> str:
    """Paid: a paid tier with an active or trial subscription, as the Research Assistant counts it."""
    paid = TIER_HIERARCHY.get(user.get("tier") or "free", 0) > 0 and (user.get("status") or "active") in PAID_STATUSES
    return "paid" if paid else "free"


def lookup_fixtures(event_ids: List[str]) -> Optional[Dict[str, Dict[str, Any]]]:
    """``{event_id: {league, home_team, away_team, kickoff, status}}`` from the stored schedule, or None while the
    refresh writes (the request never waits for it)."""
    from sqlalchemy import select
    from sqlalchemy.orm import aliased

    from data_platform.db import session_scope
    from data_platform.models import Competition, Fixture, Team
    from data_platform.services import refresh_coordination

    ids = [int(event_id) for event_id in event_ids]
    home, away = aliased(Team), aliased(Team)
    statement = (select(Fixture.api_football_id, Competition.code, Fixture.kickoff_utc, Fixture.status,
                        home.name, away.name)
                 .join(Competition, Competition.id == Fixture.competition_id)
                 .join(home, home.id == Fixture.home_team_id)
                 .join(away, away.id == Fixture.away_team_id)
                 .where(Fixture.api_football_id.in_(ids)))
    try:
        with refresh_coordination.read_gate():
            with session_scope() as session:
                rows = session.execute(statement).all()
    except refresh_coordination.RefreshBusy:
        return None
    from datetime import timezone
    return {str(event_id): {"league": league, "home_team": home_name, "away_team": away_name, "status": status,
                            "kickoff": (kickoff.replace(tzinfo=timezone.utc) if kickoff.tzinfo is None
                                        else kickoff.astimezone(timezone.utc)).isoformat()}
            for event_id, league, kickoff, status, home_name, away_name in rows}


def _refuse(status: int, kind: str, message: str):
    raise HTTPException(status_code=status, detail={"kind": kind, "message": message})


def _member(user):
    if not enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    if user is None:
        _refuse(401, "sign_in", "Sign in to track a bet.")
    return user


def _store():
    from data_platform.services.bet_tracker_store import Store
    return Store()


def _with_updates(store, bet: Dict[str, Any]) -> Dict[str, Any]:
    return {**bet, "updates": store.bet_updates(bet["id"])}


@router.get("")
def list_bets(status: Optional[str] = None, user: Optional[Dict[str, Any]] = Depends(get_current_user)):
    user = _member(user)
    if status is not None and status not in ("tracking", "finished", "stopped"):
        _refuse(422, "bad_status", "status is tracking, finished or stopped.")
    store = _store()
    try:
        return {"version": "bet-tracker.v1", "bets": store.list_bets(str(user["id"]), status=status)}
    finally:
        store.close()


@router.post("", status_code=201)
def track(body: BetBody, user: Optional[Dict[str, Any]] = Depends(get_current_user)):
    from data_platform.services.bet_tracker_rules import label, offered, supported

    user = _member(user)
    seen = set()
    for leg in body.legs:
        if not supported(leg.model_dump()):
            _refuse(422, "unsupported_leg", "Spix can follow results, handicaps, goals, both teams to score, "
                                            "corners and cards, on whole, half or quarter lines.")
        if not offered(leg.model_dump()):
            _refuse(422, "market_not_offered", "Spix doesn't offer this market.")
        key = (leg.event_id, leg.market, leg.side, leg.line)
        if key in seen:
            _refuse(422, "duplicate_leg", "The same leg is in the bet twice.")
        seen.add(key)
    try:
        found = lookup_fixtures(sorted({leg.event_id for leg in body.legs}))
    except Exception as exc:  # a broken read keeps the slip's details, as a held gate does
        logger.warning("Bet tracker schedule lookup failed (%s)", type(exc).__name__)
        found = None
    legs = []
    for leg in body.legs:
        fixture = (found or {}).get(leg.event_id)
        if fixture is None and found is not None and not leg.kickoff:
            _refuse(422, "unknown_match", "Spix doesn't know this match.")
        if fixture is None:
            fixture = {"league": leg.league, "home_team": leg.home_team, "away_team": leg.away_team,
                       "kickoff": leg.kickoff, "status": None}
        if not fixture.get("kickoff"):
            _refuse(422, "unknown_match", "Spix doesn't know this match.")
        if fixture.get("status") in FINISHED:
            _refuse(422, "match_finished", "This match is over, so there is nothing to follow.")
        home, away = fixture.get("home_team") or "Home", fixture.get("away_team") or "Away"
        legs.append({"event_id": leg.event_id, "league": fixture.get("league"), "home_team": home,
                     "away_team": away, "kickoff": fixture["kickoff"], "market": leg.market, "side": leg.side,
                     "line": leg.line, "label": label(leg.model_dump(), home, away)})
    store = _store()
    try:
        limit = LIMITS[plan(user)]
        if limit is not None and store.count_tracking(str(user["id"])) >= limit:
            _refuse(403, "limit", "A free account follows one bet at a time. Stop the one you have to follow this one.")
        bet_id = store.add_bet(str(user["id"]), body.name, legs)
        return _with_updates(store, store.get_bet(str(user["id"]), bet_id))
    finally:
        store.close()


@router.get("/settings")
def get_settings(user: Optional[Dict[str, Any]] = Depends(get_current_user)):
    user = _member(user)
    store = _store()
    try:
        return store.get_settings(str(user["id"]))
    finally:
        store.close()


@router.put("/settings")
def put_settings(body: SettingsBody, user: Optional[Dict[str, Any]] = Depends(get_current_user)):
    user = _member(user)
    store = _store()
    try:
        return store.set_settings(str(user["id"]), **body.model_dump(exclude_unset=True))
    except ValueError as exc:
        _refuse(422, "bad_setting", str(exc))
    finally:
        store.close()


def _owned(store, user, bet_id: int) -> Dict[str, Any]:
    bet = store.get_bet(str(user["id"]), bet_id)
    if bet is None:
        _refuse(404, "not_found", "No such bet.")
    return bet


@router.get("/{bet_id}")
def get_bet(bet_id: int, user: Optional[Dict[str, Any]] = Depends(get_current_user)):
    user = _member(user)
    store = _store()
    try:
        return _with_updates(store, _owned(store, user, bet_id))
    finally:
        store.close()


@router.patch("/{bet_id}")
def change(bet_id: int, body: PatchBody, user: Optional[Dict[str, Any]] = Depends(get_current_user)):
    user = _member(user)
    store = _store()
    try:
        _owned(store, user, bet_id)
        fields = body.model_dump(exclude_unset=True)
        if "name" in fields:
            store.rename(str(user["id"]), bet_id, fields["name"])
        if fields.get("muted") is not None:
            store.set_muted(str(user["id"]), bet_id, fields["muted"])
        return _with_updates(store, store.get_bet(str(user["id"]), bet_id))
    finally:
        store.close()


@router.delete("/{bet_id}")
def stop(bet_id: int, user: Optional[Dict[str, Any]] = Depends(get_current_user)):
    """Stops following the bet. One whose matches have not kicked off is removed (the slip's switch turns tracking
    on and off before the bet is placed); otherwise it stays in the member's list as stopped."""
    user = _member(user)
    store = _store()
    try:
        _owned(store, user, bet_id)
        if store.delete_unstarted(str(user["id"]), bet_id):
            return {"id": bet_id, "deleted": True}
        store.stop_bet(str(user["id"]), bet_id)
        return _with_updates(store, store.get_bet(str(user["id"]), bet_id))
    finally:
        store.close()
