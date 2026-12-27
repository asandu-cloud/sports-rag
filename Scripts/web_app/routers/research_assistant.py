"""The Research Assistant tab (tracker D94): signed-in members ask about past numbers, behind ``SPIX_STATS_QUESTIONS``.

The model only chooses one of the seven question types (``Scripts/ops/stats_questions``); the code counts the answer on
the read-only stats file, never platform.db. A free account gets 1 answered question a day and a paid one 50 (owner,
10 Nov); the whole site stops at 2,000. Every question goes in the owner's log with what it cost, which members never
see. A team's corners or goals answer also carries the team's next match from its Match Read (D95), read the way the
match page reads it.
"""
import json
import logging
import os
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator

from Scripts.ops.stats_questions import log, model, questions, store
from web_app.auth import TIER_HIERARCHY, get_current_user
from web_app.routers import match_reads

logger = logging.getLogger("web_app.research_assistant")
router = APIRouter(prefix="/api/research-assistant", tags=["research-assistant"])
STATS_PATH = store.DEFAULT_PATH
LOG_PATH = log.DEFAULT_PATH
SITE_DAILY_LIMIT = 2000
DAILY_LIMITS = {"free": 1, "paid": 50}
PAID_STATUSES = {"active", "trial"}
UNAVAILABLE = "The Research Assistant is unavailable right now. Please try again later."
MAX_PREVIOUS_JSON = 4000  # the model step keeps far less (model.MAX_PREVIOUS_CHARS); this refuses the absurd early
ask_model = model.ask


class AskBody(BaseModel):
    question: str = Field(max_length=2000)
    previous: Optional[Dict[str, Any]] = None

    @field_validator("previous")
    @classmethod
    def _small(cls, value):
        if value is not None and len(json.dumps(value, default=str)) > MAX_PREVIOUS_JSON:
            raise ValueError("previous is too large")
        return value


class ChooseBody(BaseModel):
    type: str = Field(max_length=40)
    params: Dict[str, Any] = Field(default_factory=dict)


def enabled() -> bool:
    return os.environ.get("SPIX_STATS_QUESTIONS", "").strip().lower() == "on"


def plan(user: Dict[str, Any]) -> str:
    """Paid: a paid tier with an active or trial subscription. A cancelled or unpaid one counts as free."""
    paid = TIER_HIERARCHY.get(user.get("tier") or "free", 0) > 0 and (user.get("status") or "active") in PAID_STATUSES
    return "paid" if paid else "free"


def _refuse(status: int, kind: str, message: str):
    raise HTTPException(status_code=status, detail={"kind": kind, "message": message})


def _member(user):
    if not enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    if user is None:
        _refuse(401, "sign_in", "Sign in to ask the Research Assistant.")
    return user


def _stats():
    if not STATS_PATH.is_file():
        _refuse(503, "unavailable", UNAVAILABLE)
    return store.connect(STATS_PATH)


def _data_up_to():
    if not STATS_PATH.is_file():
        return None
    conn = store.connect(STATS_PATH)
    try:
        return questions.data_up_to(conn)
    finally:
        conn.close()


def next_fixture(team_id):
    """The team's next fixture in a league Spix reads, from the stored schedule."""
    return match_reads._get_fixture_schedule_repository().next_for_team(
        team_id, leagues=match_reads.PUBLIC_MATCH_READ_LEAGUES, now=match_reads._utc_now())


def next_read(event_id):
    """The card the match page shows for the fixture and the read's canonical results, or None while the fixture
    has no Match Read. A read the board withholds (stale, or kicked off) raises, so the answer shows nothing."""
    from data_platform.services.match_read_cards import build_match_read_card
    try:
        _, read, _ = match_reads._actionable_reads(event_id)
    except HTTPException as exc:
        if exc.status_code == 404:
            return None
        raise
    return (build_match_read_card(read, priced_check=match_reads.priced_check),
            (read.get("data") or {}).get("canonical_results"))


def _with_next_match(cards):
    """Adds ``next_match`` to each team answer that counts this season, in place (D95). No model call; any failure
    leaves the answer as it was."""
    from data_platform.config import load_match_read_worker_settings
    from data_platform.services import next_match
    for card in cards or []:
        subject = card.get("subject") if isinstance(card, dict) else None
        if not isinstance(subject, dict) or not subject.get("current"):
            continue
        try:
            found = next_match.find(subject["team_id"], subject["stat"], next_fixture=next_fixture,
                                    load_read=next_read, now=match_reads._utc_now(),
                                    outlook_hours=load_match_read_worker_settings().outlook_hours)
        except Exception as exc:  # the answer must never fail for its next match
            logger.warning("Next match skipped for team %s (%s)", subject.get("team_id"), type(exc).__name__)
            continue
        if found:
            card["next_match"] = found


@router.get("/status")
def status(user: Optional[Dict[str, Any]] = Depends(get_current_user)):
    """Whether the tab shows, and for a member how many questions are left today."""
    if not enabled():
        return {"enabled": False}
    out = {"enabled": True, "signed_in": user is not None, "data_up_to": _data_up_to()}
    if user is not None:
        kind, conn = plan(user), log.connect(LOG_PATH)
        try:
            asked = log.asked_today(conn, user_id=user["id"])
        finally:
            conn.close()
        limit = DAILY_LIMITS[kind]
        out.update(plan=kind, daily_limit=limit, asked_today=asked, remaining=max(0, limit - asked))
    return out


@router.post("/ask")
def ask(body: AskBody, user: Optional[Dict[str, Any]] = Depends(get_current_user)):
    member = _member(user)
    kind, conn = plan(member), log.connect(LOG_PATH)
    try:
        limit = DAILY_LIMITS[kind]
        if log.asked_today(conn, user_id=member["id"]) >= limit:
            _refuse(429, "member_limit", f"You have asked {questions.plural(limit, 'question')} today, the most for "
                                         "your account. You can ask again tomorrow.")
        if log.asked_today(conn) >= SITE_DAILY_LIMIT:
            _refuse(429, "site_limit", "The Research Assistant has answered all it can today. Please try again "
                                       "tomorrow.")
        stats = _stats()
        try:
            out = ask_model(stats, body.question, previous=body.previous)
        except model.ModelError as exc:
            if exc.status == 400:  # empty or too long: never sent, so nothing to log
                _refuse(400, exc.kind, exc.message)
            log.record(conn, mode="ask", question=body.question[:model.MAX_SQL_CHARS], error=exc.kind,
                       user_id=member["id"], plan=kind, source="website")
            _refuse(503, "unavailable", UNAVAILABLE)
        finally:
            stats.close()
        _with_next_match(out["answers"])
        log.record(conn, mode="ask", question=out["question"], calls=out["calls"], answers=out["answers"],
                   model=out["model"], ms=out["ms"], usage=out["usage"], cost_usd=out["cost_usd"],
                   flagged_bet=out["flagged_bet"], user_id=member["id"], plan=kind, source="website")
        remaining = max(0, limit - log.asked_today(conn, user_id=member["id"]))
    finally:
        conn.close()
    return {"question": out["question"], "calls": out["calls"], "answers": out["answers"], "remaining": remaining}


def _offered(entries, kind, params) -> bool:
    """Whether one of today's "Which one?" cards offered exactly this pick: the same question type and choices, with
    the card's field set to one of its options."""
    for entry in entries:
        for call, card in zip(entry.get("calls") or [], entry.get("answers") or []):
            if card.get("type") != "which" or call.get("type") != kind:
                continue
            for option in card.get("options") or []:
                field = option.get("field")
                rest = {k: v for k, v in params.items() if k != field}
                if params.get(field) == option.get("value") and rest == {
                        k: v for k, v in (call.get("params") or {}).items() if k != field}:
                    return True
    return False


@router.post("/choose")
def choose(body: ChooseBody, user: Optional[Dict[str, Any]] = Depends(get_current_user)):
    """A pick from a "Which one?" card this member was shown today. No model, and it does not use up a question;
    anything else is refused, so picks cannot stand in for questions (the orchestrator's check, 10 Nov)."""
    member = _member(user)
    conn = log.connect(LOG_PATH)
    try:
        if not _offered(log.shown_today(conn, user_id=member["id"]), body.type, body.params):
            _refuse(400, "not_a_pick", "Pick one of the names on the card.")
        stats = _stats()
        try:
            card = questions.answer(stats, body.type, body.params)
        finally:
            stats.close()
        _with_next_match([card])
        calls = [{"type": body.type, "params": body.params}]
        log.record(conn, mode="choose", calls=calls, answers=[card], user_id=member["id"], plan=plan(member),
                   source="website")
    finally:
        conn.close()
    return {"calls": calls, "answers": [card]}
