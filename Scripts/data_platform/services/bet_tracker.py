"""The bet tracker job (tracker D143): follows the matches of members' saved bets and fills the outbox.

Behind ``SPIX_BET_TRACKER`` (off). Run by ``python -m Scripts.data_platform bet-tracker`` (a cycle every 30 s) under launchd
(``Scripts/ops/bet_tracker.plist.template``; the orchestrator installs it when the owner says so).

- A match is followed from 5 minutes before kickoff while one of its legs is undecided, asked about at most once a
  minute, 20 matches to one ``/fixtures?ids=`` request (the same request as the board's live status).
- Each answer is counted from scratch (``bet_tracker_rules``), each leg updated, and what changed becomes messages
  (``bet_tracker_messages``). A corners leg is decided, early or at full time, only once two answers agree.
- Its own daily cap of requests (``SPIX_BET_TRACKER_DAILY_CAP``, default 2,000); the owner hears at 80% and at the
  cap. A match with no answer 6 hours after kickoff is closed as lost track of.
- Every queued message is also written to the log. Nothing here reads ``platform.db``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time as _time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from ..new_markets import FAMILY  # D158: every corners market, the match total and each team's and the handicap
from . import bet_tracker_messages as messages
from .bet_tracker_rules import DECIDED, FINISHED, PAST_90, evaluate, match_state
from .bet_tracker_store import Store

logger = logging.getLogger(__name__)

BATCH = 20
EVERY = timedelta(seconds=60)
LEAD = timedelta(minutes=5)
GIVE_UP = timedelta(hours=6)
SETTLE_POLLS = 2      # corners: polls after full time that agree
SETTLE_AT_MOST = 6    # ... or this many polls, whatever they say
DAILY_CAP = 2000
LOST_TRACK = "Spix lost track of this match."
CLOSED = DECIDED | {"unknown"}


def enabled() -> bool:
    return os.environ.get("SPIX_BET_TRACKER", "").strip().lower() == "on"


def daily_cap() -> int:
    try:
        return max(1, int(os.environ.get("SPIX_BET_TRACKER_DAILY_CAP") or DAILY_CAP))
    except ValueError:
        return DAILY_CAP


def fetch_fixtures(ids: List[str]) -> List[Dict[str, Any]]:
    from .live_status import fetch_statuses
    return fetch_statuses(ids)


def _utc(value: Any) -> Optional[datetime]:
    try:
        moment = datetime.fromisoformat(str(value or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment.astimezone(timezone.utc) if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _owner_alert(message: str) -> None:
    from .ops_alerts import notify
    notify(message)


def _closed(leg: Mapping[str, Any]) -> bool:
    """A leg that needs no more polling: decided, or unknown once its match is over."""
    return leg["state"] in DECIDED or (leg["state"] == "unknown" and (
        leg.get("match_status") in FINISHED or leg.get("match_status") in PAST_90 or leg.get("note") == LOST_TRACK))


class Tracker:
    def __init__(self, store: Store, fetch: Callable[[List[str]], Iterable[Mapping[str, Any]]] = fetch_fixtures, *,
                 alert: Callable[[str], Any] = _owner_alert, cap: Optional[int] = None) -> None:
        self.store, self.fetch, self.alert = store, fetch, alert
        self.cap = cap if cap is not None else daily_cap()

    def cycle(self, now: datetime) -> Dict[str, int]:
        legs = self.store.open_legs()
        before = {bet_id: self.store.bet_by_id(bet_id) for bet_id in {leg["bet_id"] for leg in legs}}
        due = self._due(legs, now)
        answers = self._ask(due, now)
        for event_id in due:
            if event_id in answers:
                self._apply(event_id, answers[event_id], [leg for leg in legs if leg["event_id"] == event_id], now)
        self._give_up(legs, answers, now)
        queued = sum(self._speak(before_bet, now) for before_bet in before.values() if before_bet)
        queued += self._summaries(now)
        return {"legs": len(legs), "asked": len(due), "answered": len(answers), "queued": queued}

    # Which matches, and asking ---------------------------------------------------------------------------------

    def _due(self, legs: List[Mapping[str, Any]], now: datetime) -> List[str]:
        due: List[str] = []
        for leg in legs:
            event_id = leg["event_id"]
            kickoff = _utc(leg.get("kickoff"))
            if event_id in due or _closed(leg) or kickoff is None or now < kickoff - LEAD:
                continue
            followed = self.store.match(event_id)
            polled = _utc(followed["polled_at"]) if followed else None
            if polled is None or now - polled >= EVERY:
                due.append(event_id)
        return due

    def _ask(self, due: List[str], now: datetime) -> Dict[str, Mapping[str, Any]]:
        answers: Dict[str, Mapping[str, Any]] = {}
        day = now.date().isoformat()
        if hasattr(self.fetch, "at"):
            self.fetch.at(now)  # the Fixtures tab's shared feed (D144) answers fresh matches without a request
        for start in range(0, len(due), BATCH):
            ids = due[start:start + BATCH]
            if getattr(self.fetch, "needs_request", lambda ids: True)(ids):
                if self.store.requests_on(day) >= self.cap:
                    logger.warning("Bet tracker: the daily cap of %s requests is reached", self.cap)
                    break
                used = self.store.add_request(day)
                if used == int(self.cap * 0.8):
                    self.alert(f"Bet tracker: {used} of {self.cap} API-Football requests used today (80%).")
                if used == self.cap:
                    self.alert(f"Bet tracker: the daily cap of {self.cap} API-Football requests is reached; "
                               "live updates are paused until tomorrow (UTC).")
            try:
                rows = list(self.fetch(ids))
            except Exception as exc:  # the type only: a transport message can carry the request
                logger.warning("Bet tracker request failed: %s", type(exc).__name__)
                continue
            for row in rows:
                event_id = str(((row or {}).get("fixture") or {}).get("id") or "")
                if event_id in ids:
                    answers[event_id] = row
        return answers

    # Counting ----------------------------------------------------------------------------------------------------

    def _apply(self, event_id: str, row: Mapping[str, Any], legs: List[Mapping[str, Any]], now: datetime) -> None:
        state = match_state(row)
        followed = self.store.match(event_id)
        final = state["status"] in FINISHED
        polls = 0
        if final:
            last = (followed or {}).get("state") or {}
            same = last.get("status") in FINISHED and list(last.get("corners") or []) == list(state["corners"])
            polls = ((followed or {}).get("final_polls") or 0) + 1 if same else 1
        settled = polls >= SETTLE_POLLS or ((followed or {}).get("final_polls") or 0) + 1 >= SETTLE_AT_MOST
        answer_hash = hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()[:24]
        self.store.save_match(event_id, state, polled_at=now, answer_hash=answer_hash, final_polls=polls)
        home, away = state["goals"]
        last_corners = list(((followed or {}).get("state") or {}).get("corners") or [])
        corners_held = last_corners == list(state["corners"])
        for leg in legs:
            if _closed(leg):
                continue
            result = evaluate(leg, state, settled=settled)
            if (FAMILY.get(leg["market"]) == "corners" and not final and result["state"] in DECIDED
                    and result["state"] != "void" and not corners_held):
                # the feed's corners can go back down (Man City v Leeds, 2 Dec: 8 -> 7, 7 -> 6), so an early
                # decision waits for a second answer with the same count
                result = {**result, "state": "live"}
            fields = {"state": result["state"], "count": result["count"], "needed": result["needed"],
                      "note": result["note"], "minute": state["minute"], "match_status": state["status"],
                      "score_home": home, "score_away": away,
                      "home_team": state["home_team"] or leg.get("home_team"),
                      "away_team": state["away_team"] or leg.get("away_team"),
                      "kickoff": state["kickoff"] or leg.get("kickoff")}
            if result["state"] in DECIDED and leg["state"] not in DECIDED:
                fields["decided_at"] = now.isoformat()
            elif result["state"] not in DECIDED:
                fields["decided_at"] = None
            self.store.update_leg(leg["id"], now=now, **fields)

    def _give_up(self, legs: List[Mapping[str, Any]], answers: Mapping[str, Any], now: datetime) -> None:
        for leg in legs:
            kickoff = _utc(leg.get("kickoff"))
            if (not _closed(leg) and kickoff is not None and now - kickoff > GIVE_UP
                    and leg["event_id"] not in answers and leg.get("match_status") not in ("PST",)):
                self.store.update_leg(leg["id"], now=now, state="unknown", note=LOST_TRACK, decided_at=None)

    # Speaking ----------------------------------------------------------------------------------------------------

    def _speak(self, before: Mapping[str, Any], now: datetime) -> int:
        after = self.store.bet_by_id(before["id"])
        if after is None:
            return 0
        legs_now = self.store.open_legs()
        mine = [leg for leg in legs_now if leg["bet_id"] == after["id"]]
        finished = bool(mine) and all(_closed(leg) for leg in mine)
        if finished:
            self.store.finish_bet(after["id"], now=now)
        user = after["user_id"]
        settings = self.store.get_settings(user)
        if not settings["delivery"]:
            return 0
        queued = 0
        text = messages.live_text(after, now=now)
        started = any(leg["state"] != "waiting" for leg in after["legs"])  # the live message starts at kickoff
        if started and self.store.queue(user, after["id"], "live", text, key=messages.live_key(after["id"], text), live=True,
                            now=now):
            queued += 1
        if after["muted"]:
            return queued
        found = messages.compose(before, after, mode=settings["mode"], finished=finished)
        message = messages.combine([m for m in found if m["level"] == "decision" or settings["mode"] == "every"])
        if message is None:
            return queued
        held = messages.quiet_now(settings, now)
        if self.store.queue(user, after["id"], message["kind"], message["text"], key=message["key"], held=held,
                            now=now):
            queued += 1
            logger.info("Bet tracker %s for account %s, bet %s:\n%s", "held" if held else "queued",
                        user, after["id"], message["text"])
        return queued

    def _summaries(self, now: datetime) -> int:
        queued = 0
        for user in self.store.held_users():
            settings = self.store.get_settings(user)
            if messages.quiet_now(settings, now):
                continue
            held = self.store.held_messages(user)
            if settings["delivery"]:
                text = messages.summary_text(held)
                key = "summary:" + hashlib.sha256(",".join(str(m["id"]) for m in held).encode()).hexdigest()[:24]
                if self.store.queue(user, None, "summary", text, key=key, now=now):
                    queued += 1
                    logger.info("Bet tracker queued for account %s:\n%s", user, text)
            self.store.release_held([m["id"] for m in held])
        return queued


def run(*, once: bool = False, store: Optional[Store] = None, sleep: float = 30.0,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> int:
    """The job: one cycle, or a cycle every ``sleep`` seconds. Off unless ``SPIX_BET_TRACKER`` is on, except when
    the caller passes its own store (a dry run on a scratch file)."""
    if store is None and not enabled():
        logger.info("Bet tracker is off (SPIX_BET_TRACKER).")
        return 0
    owned = store is None
    store = store or Store()
    tracker = Tracker(store)
    try:
        while True:
            try:
                summary = tracker.cycle(clock())
                if summary["asked"] or summary["queued"]:
                    logger.info("Bet tracker cycle: %s", summary)
            except Exception as exc:
                logger.warning("Bet tracker cycle failed: %s", type(exc).__name__)
            if once:
                return 0
            _time.sleep(sleep)
    finally:
        if owned:
            store.close()
