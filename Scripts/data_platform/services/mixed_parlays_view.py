"""The day's mixed parlays as the parlays tab and the match cards show them (tracker D171, ``parlays.v1``).

Compiled from the record (``mixed_parlays_store``): the picks and their reasons as published, each match's names and
kickoff as they stand now, and the typical odds as last archived. A day without parlays says why. No bookmaker is named.

``recent`` is the parlays tab's two weeks (D178). Its days from 16 to 29 December 2026 come before the live record: the
same rules run afterwards on the odds archived by 11:30 each day (owner, 30 Dec). They sit in their own file, are marked
``replayed``, never enter the record or its report, and leave with the window: the last is gone on 13 January.
"""
from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from .. import new_markets, recommendations
from . import mixed_parlays as rules
from .mixed_parlays_store import CLOSES, _moved, _utc, quotes_before

SCHEMA_VERSION = "parlays.v1"
CARDS_COUNT = {"yellow": 1, "red": 2, "most": 3}
CORE = {1: "moneyline", 5: "goals", 4: "spreads"}  # the bets the new markets' catalogue leaves to the first five
MINIMUM = {kind: minimum for kind, _, minimum, _ in rules.KINDS}
RECENT_VERSION, RECENT_DAYS = "parlays-recent.v1", 14  # before today
REPLAYED = ("2026-12-16", "2026-12-29")  # first and last; nothing before the first is ever shown
REPLAY_FILE = Path(__file__).with_name("mixed_parlays_replayed.json")
Facts = Callable[[List[int]], Mapping[int, Mapping[str, Any]]]


def option(bet_id: int, selection: str, line: Optional[float]) -> Dict[str, Any]:
    """The bet as the site's cards name it; a handicap's line is the picked side's own."""
    if bet_id in CORE:
        side = selection.lower()
        return {"market": CORE[bet_id], "side": side, "line": -line if bet_id == 4 and side == "away" else line}
    return new_markets.option_of(bet_id, selection, line)


def label(bet: Mapping[str, Any], home: str, away: str) -> str:
    """The bet in the words the match card uses for it."""
    if bet["market"] in CORE.values():
        return recommendations._label({"fixture": {"home_team": home, "away_team": away}}, bet["market"], bet["side"],
                                      bet["line"])
    return new_markets.label(bet["market"], bet["side"], bet["line"], home, away)


def readable(reason: Mapping[str, Any]) -> Dict[str, Any]:
    """The stored reason; the first day's kept the referee's key where the name belongs ("a-karaoglan-d5361534")."""
    reason = {name: round(value, 2) if isinstance(value, float) else value for name, value in reason.items()}
    if reason.get("kind") == "strict_referee" and "referee_key" not in reason:
        key = reason.get("referee") or ""
        reason.update(referee=key.rsplit("-", 1)[0].replace("-", " ").title() or None, referee_key=key or None)
    return reason


def match_facts(session, fixture_ids: Iterable[int]) -> Dict[int, Dict[str, Any]]:
    """Names, badges, league and kickoff by API-Football id, and a finished match's score and cards as the bets settle
    on them, None until stored. The caller holds the gate."""
    from sqlalchemy import select
    from sqlalchemy.orm import aliased

    from ..models import Competition, Fixture, Team
    from .market_results import FINAL, stored_half_time_and_cards

    home, away = aliased(Team), aliased(Team)
    pair = lambda values: dict(zip(("home", "away"), values)) if values and None not in values else None  # noqa: E731
    rows = session.execute(
        select(Fixture.api_football_id, Fixture.kickoff_utc, Competition.code, home.name, away.name, home.logo_url,
               away.logo_url, Fixture.id, Fixture.status, Fixture.home_goals, Fixture.away_goals)
        .join(Competition, Competition.id == Fixture.competition_id).join(home, home.id == Fixture.home_team_id)
        .join(away, away.id == Fixture.away_team_id).where(Fixture.api_football_id.in_(list(fixture_ids)))).all()
    ended = stored_half_time_and_cards(session, [row.id for row in rows if row.status in FINAL])
    return {number: {"kickoff": _utc(kickoff), "league": league, "home": home_name, "away": away_name,
                     "home_logo": home_logo, "away_logo": away_logo,
                     "score": pair((home_goals, away_goals)) if fixture_id in ended else None,
                     "cards": pair((ended.get(fixture_id) or {}).get("cards"))}
            for (number, kickoff, league, home_name, away_name, home_logo, away_logo, fixture_id, _, home_goals,
                 away_goals) in rows}


def _day_status(recorded: Optional[str], day: str, now: datetime) -> str:
    local = now.astimezone(rules.ZONE)
    today = local.date().isoformat()
    if recorded:
        return recorded
    if day < today:
        return "no_record"
    return "missed" if day == today and local.time() >= CLOSES else "not_yet"


def _odds_now(archive: Path, bets: List[Dict[str, Any]], published: datetime, now: datetime):
    """The parlay's typical odds as last archived, and when its oldest bet was seen: a bet not seen since publishing
    keeps its published odds. None when a bet is no longer offered."""
    try:
        quotes, seen = quotes_before(archive, [bet["fixture_id"] for bet in bets], now, after=published)
    except sqlite3.OperationalError:
        quotes, seen = [], {}
    odds, times = [], []
    for bet in bets:
        number = bet["fixture_id"]
        odds.append(rules.typical_odds([q for q in quotes if q.fixture_id == number], bet["bet_id"], bet["selection"],
                                       bet["line"]) if number in seen else bet["typical"])
        times.append(seen.get(number, bet["odds_seen_at"]))
    return None if None in odds else math.prod(odds), min(times)


def answer(path: Path, *, now: datetime, archive: Path, facts: Facts, day: Optional[str] = None,
           event_id: Optional[str] = None) -> Dict[str, Any]:
    """One day's parlays (today's by default), or with ``event_id`` the parlays that match is in on the latest day it
    was picked. ``facts`` gives ``match_facts`` for the ids it is asked; it is not called when there are none."""
    asked = day or rules.local_day(now)
    body = {"schema_version": SCHEMA_VERSION, "date": asked, "day_status": _day_status(None, asked, now),
            "published_at": None, "cards_count": dict(CARDS_COUNT), "previous": None, "next": None, "parlays": []}
    if not Path(path).exists():
        return body
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'days'").fetchone():
            return body
        if event_id is not None and day is None:
            (picked,) = db.execute("SELECT MAX(p.day) FROM parlays p JOIN parlay_bets l ON l.parlay_id = p.id "
                                   "WHERE p.version = ? AND l.fixture_id = ?", (rules.VERSION, int(event_id))).fetchone()
            asked = picked or asked
        row = db.execute("SELECT status, published_at FROM days WHERE day = ? AND version = ?",
                         (asked, rules.VERSION)).fetchone()
        beside = {name: db.execute(f"SELECT {pick}(day) FROM days WHERE version = ? AND status = 'published' AND day "
                                   f"{side} ?", (rules.VERSION, asked)).fetchone()[0]
                  for name, pick, side in (("previous", "MAX", "<"), ("next", "MIN", ">"))}
        parlays = db.execute("SELECT * FROM parlays WHERE day = ? AND version = ? ORDER BY id",
                             (asked, rules.VERSION)).fetchall()
        bets = [dict(bet) for bet in db.execute(
            "SELECT l.parlay_id, l.fixture_id, l.bet_id, l.selection, l.line, l.typical, b.kickoff_utc, b.reason_json, "
            "b.odds_seen_at, b.result, b.chance FROM parlay_bets l JOIN parlays p ON p.id = l.parlay_id JOIN bets b "
            "ON b.day = p.day AND b.version = p.version AND b.fixture_id = l.fixture_id AND b.bet_id = l.bet_id "
            "WHERE p.day = ? AND p.version = ? ORDER BY l.parlay_id, l.position", (asked, rules.VERSION))]
    body.update(date=asked, day_status=_day_status(row["status"] if row else None, asked, now), **beside,
                published_at=row["published_at"] if row and row["status"] in ("published", "nothing") else None)
    if event_id is not None:
        with_match = {bet["parlay_id"] for bet in bets if bet["fixture_id"] == int(event_id)}
        parlays = [parlay for parlay in parlays if parlay["id"] in with_match]
    if not parlays:
        return body
    shown = {parlay["id"] for parlay in parlays}
    matches = facts(sorted({bet["fixture_id"] for bet in bets if bet["parlay_id"] in shown}))
    body["parlays"] = [_parlay(parlay, bets, matches, archive, datetime.fromisoformat(row["published_at"]), now)
                       for parlay in parlays]
    return body


def _parlay(parlay, every_bet, matches, archive: Path, published: datetime, now: datetime) -> Dict[str, Any]:
    bets = [bet for bet in every_bet if bet["parlay_id"] == parlay["id"]]
    kickoffs, items = [], []
    for bet in bets:
        match = matches.get(bet["fixture_id"]) or {}
        kickoff = match.get("kickoff") or datetime.fromisoformat(bet["kickoff_utc"])
        result = bet["result"] or ("void" if _moved(bet["kickoff_utc"], match) else None)
        if result != "void":
            kickoffs.append(kickoff)
        names = option(bet["bet_id"], bet["selection"], bet["line"])
        items.append({
            "event_id": str(bet["fixture_id"]), "league": match.get("league"), "kickoff": kickoff.isoformat(),
            "home": match.get("home"), "away": match.get("away"), "home_logo": match.get("home_logo"),
            "away_logo": match.get("away_logo"), **names,
            "label": label(names, match.get("home") or "Home", match.get("away") or "Away"),
            "chance": round(bet["chance"], 4), "typical_odds": round(bet["typical"], 2), "result": result,
            "score": match.get("score"), "cards": match.get("cards"),
            "also_in": sorted({other["parlay_id"] for other in every_bet if other["fixture_id"] == bet["fixture_id"]
                               and other["bet_id"] == bet["bet_id"]} - {parlay["id"]}),
            "reason": readable(json.loads(bet["reason_json"]))})
    status, odds, seen = parlay["status"], None, min(bet["odds_seen_at"] for bet in bets)
    if status == "open" and any(kickoff <= now for kickoff in kickoffs):
        status = "started"
    elif status == "open":
        odds, seen = _odds_now(archive, bets, published, now)
        if odds is None or round(odds * parlay["chance"], 9) < MINIMUM[parlay["kind"]]:
            status = "odds_dropped"
    return {"id": parlay["id"], "kind": parlay["kind"], "status": status, "typical_odds": round(parlay["typical"], 2),
            "typical_now": None if odds is None else round(odds, 2), "odds_seen_at": seen, "good_at": parlay["good_at"],
            "chance": round(parlay["chance"], 4),
            "settled_odds": None if parlay["settled_odds"] is None else round(parlay["settled_odds"], 2), "bets": items}


# The last two weeks (D178) -----------------------------------------------------------------------------------------

def replayed_days() -> List[Dict[str, Any]]:
    return json.loads(REPLAY_FILE.read_text())


def _picked_matches(path: Path, first: str, last: str) -> List[int]:
    if not Path(path).exists():
        return []
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'parlays'").fetchone():
            return []
        return [number for (number,) in db.execute(
            "SELECT DISTINCT l.fixture_id FROM parlay_bets l JOIN parlays p ON p.id = l.parlay_id "
            "WHERE p.version = ? AND p.day BETWEEN ? AND ? ORDER BY 1", (rules.VERSION, first, last))]


def recent(path: Path, *, now: datetime, archive: Path, facts: Facts,
           replayed: Callable[[], List[Dict[str, Any]]] = replayed_days) -> Dict[str, Any]:
    """Today and the ``RECENT_DAYS`` days before it, oldest first: each day's ``parlays.v1`` answer with ``replayed``.
    The matches are read once, and the replay only while the window holds one of its days. ``previous`` and ``next``
    know the live record alone, as everywhere."""
    today = now.astimezone(rules.ZONE).date()
    days = [day for n in range(RECENT_DAYS, -1, -1) if (day := (today - timedelta(days=n)).isoformat()) >= REPLAYED[0]]
    live = [day for day in days if day > REPLAYED[1]]
    before = {day["date"]: day for day in replayed()} if len(live) < len(days) else {}
    ids = _picked_matches(path, live[0], live[-1]) if live else []
    known = facts(ids) if ids else {}
    found = []
    for day in days:
        if day in live:
            found.append({**answer(path, now=now, archive=archive, day=day,
                                   facts=lambda asked: {i: known[i] for i in asked if i in known}), "replayed": False})
        elif day in before:
            found.append({**before[day], "previous": None, "next": None, "replayed": True})
    return {"schema_version": RECENT_VERSION, "today": today.isoformat(), "days": found}
