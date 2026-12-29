"""A result for every market in the price table (Spix's picks phase 0, task 3; tracker D156).

``grade(bet_id, selection, line, player, match)`` settles one priced option on a finished match: ``won``, ``lost``,
``push``, ``half_won``, ``half_lost``, ``void`` or ``unknown``. A bet it does not know, a fact the match does not carry
(halves, corners, a player not in the match's list) or a match settled after extra time stays ``unknown``, never
guessed. Postponed, cancelled and abandoned matches are ``void``.

Conventions, as the bookmakers' answers spell them (see ``price_table.parse``):
- Asian and European handicap numbers are the home side's line for every selection: "Away -1.25" is the away side
  at +1.25 (as ``odds_provider`` reads it), "Draw -1" is a draw once the home side gives a goal.
- Quarter lines are two half-stakes (``settlement.asian_outcome``, as the scorecard and the reel grade).
- Cards are the match's card count as the loader gives it (``match["cards"]``, home and away).
- First and last scorer exclude own goals; "No Goalscorer" wins when no player scored.

``match`` keys: ``status``, ``home_goals``, ``away_goals``, and when known ``ht`` (home, away at half time),
``corners``, ``cards`` (home, away), ``first_scorer``, ``last_scorer`` (API-Football player ids, None when nobody
scored) and ``players`` (``api_id``, ``name``, ``side``, ``goals``, ``assists``, ``shots_total``, ``shots_on``,
``fouls_committed``).

``grade_pending(path, loader)`` writes table ``results`` in the price table's file for every built match that has
finished and has not been graded, once.
"""
from __future__ import annotations

import re
import sqlite3
import unicodedata
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..settlement import asian_outcome

FINAL = frozenset({"FT"})
EXTRA_TIME = frozenset({"AET", "PEN"})
VOID = frozenset({"PST", "CANC", "ABD", "AWD", "WO"})
_ASIAN = {"hit": "won", "half_hit": "half_won", "push": "push", "half_miss": "half_lost", "miss": "lost"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS results (fixture_id INTEGER NOT NULL, bet_id INTEGER NOT NULL, selection TEXT NOT NULL,
    line REAL, player TEXT, result TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS results_fixture ON results (fixture_id, bet_id);
CREATE TABLE IF NOT EXISTS graded (fixture_id INTEGER PRIMARY KEY, status TEXT, graded_at TEXT NOT NULL,
    results INTEGER NOT NULL, unknown INTEGER NOT NULL);
"""

# bet id -> (period, team) for over/under on goals; period "ft", "1h" or "2h"; team "both", "home" or "away".
GOAL_TOTALS = {5: ("ft", "both"), 50: ("ft", "both"), 6: ("1h", "both"), 72: ("1h", "both"), 26: ("2h", "both"),
               16: ("ft", "home"), 17: ("ft", "away"), 105: ("1h", "home"), 106: ("1h", "away"),
               107: ("2h", "home"), 108: ("2h", "away")}
WINNER = {1: "ft", 13: "1h", 3: "2h"}
DOUBLE_CHANCE = {12: "ft", 20: "1h", 33: "2h"}
DRAW_NO_BET = {2: "ft", 109: "1h", 182: "2h"}
BOTH_SCORE = {8: "ft", 34: "1h", 35: "2h"}
CORRECT_SCORE = {10: "ft", 31: "1h", 62: "2h"}
ODD_EVEN = {21: ("ft", "both"), 22: ("1h", "both"), 63: ("2h", "both"), 23: ("ft", "home"), 60: ("ft", "away")}
EXACT_GOALS = {38: ("ft", "both"), 46: ("1h", "both"), 42: ("2h", "both"), 40: ("ft", "home"), 41: ("ft", "away")}
HANDICAP = {4: "ft", 19: "1h", 104: "2h"}
EURO_HANDICAP = {9: "ft", 18: "1h", 181: "2h"}
CORNER_TOTALS = {45: "both", 57: "home", 58: "away"}
CARD_TOTALS = {80: "both", 82: "home", 83: "away"}
SCORER = {92: "any", 218: "any", 231: "any", 93: "first", 219: "first", 232: "first",
          94: "last", 226: "last", 233: "last"}
PLAYER_COUNTS = {240: "shots_total", 241: "shots_total", 276: "shots_total", 269: "shots_on", 275: "shots_on",
                 266: "fouls_committed"}


def _norm(name: str) -> str:
    text = unicodedata.normalize("NFKD", str(name).replace("ø", "o").replace("Ø", "O"))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return " ".join(re.sub(r"[^a-z ]", " ", text).split())


def find_player(name: str, players: Sequence[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    """The match's player the bookmaker means: the same full name, else the only one with that surname (and that
    first initial, when the bookmaker gives a first name). Never a guess between two."""
    wanted = _norm(name)
    if not wanted:
        return None
    exact = [p for p in players if _norm(p.get("name") or "") == wanted]
    if len(exact) == 1:
        return exact[0]
    parts = wanted.split()
    same = [p for p in players if (_norm(p.get("name") or "").split() or [""])[-1] == parts[-1]]
    if len(parts) > 1 and len(same) > 1:
        same = [p for p in same if _norm(p.get("name") or "")[:1] == parts[0][:1]]
    return same[0] if len(same) == 1 else None


def _score(match: Mapping[str, Any], period: str) -> Optional[Tuple[int, int]]:
    home, away = match.get("home_goals"), match.get("away_goals")
    if home is None or away is None:
        return None
    if period == "ft":
        return home, away
    ht = match.get("ht")
    if not ht or None in ht:
        return None
    return tuple(ht) if period == "1h" else (home - ht[0], away - ht[1])


def _side(score: Tuple[int, int], team: str) -> int:
    return {"both": score[0] + score[1], "home": score[0], "away": score[1]}[team]


def _result(score: Tuple[int, int]) -> str:
    return "Home" if score[0] > score[1] else "Away" if score[1] > score[0] else "Draw"


def _yes(flag: bool) -> str:
    return "won" if flag else "lost"


def _total(value: Optional[int], selection: str, line: Optional[float]) -> str:
    if value is None or line is None or selection not in ("Over", "Under"):
        return "unknown"
    return _ASIAN.get(asian_outcome(value, line, over=selection == "Over"), "unknown")


def _handicap(score: Tuple[int, int], selection: str, line: Optional[float]) -> str:
    if line is None or selection not in ("Home", "Away"):
        return "unknown"
    margin = score[0] - score[1] if selection == "Home" else score[1] - score[0]
    line = line if selection == "Home" else -line  # the home side's line for both selections
    return _ASIAN.get(asian_outcome(margin, -line), "unknown")


def _pair(match: Mapping[str, Any], key: str) -> Optional[Tuple[int, int]]:
    value = match.get(key)
    return tuple(value) if value and None not in value else None


def _combo(score: Tuple[int, int], selection: str) -> str:
    """Results/both teams score ("Home/Yes"), result/total ("Home/Over 2.5"), total/both ("o/yes 2.5")."""
    found = re.match(r"^(Home|Draw|Away)/(Yes|No)$", selection)
    if found:
        both = score[0] > 0 and score[1] > 0
        return _yes(_result(score) == found.group(1) and both == (found.group(2) == "Yes"))
    found = re.match(r"^(Home|Draw|Away)/(Over|Under) (\d+(?:\.5))$", selection)
    if found:
        total, line = sum(score), float(found.group(3))
        return _yes(_result(score) == found.group(1) and (total > line) == (found.group(2) == "Over"))
    found = re.match(r"^(o|u)/(yes|no) (\d+(?:\.5))$", selection)
    if found:
        total, line, both = sum(score), float(found.group(3)), score[0] > 0 and score[1] > 0
        return _yes((total > line) == (found.group(1) == "o") and both == (found.group(2) == "yes"))
    return "unknown"


def _exact(value: int, selection: str) -> str:
    found = re.match(r"^(\d+)(\+?)$", selection.strip())
    if not found:
        return "unknown"
    wanted = int(found.group(1))
    return _yes(value >= wanted if found.group(2) else value == wanted)


def _goals_market(bet_id: int, selection: str, line: Optional[float], match: Mapping[str, Any]) -> Optional[str]:
    """Markets settled on the score; None when the bet is not one of them."""
    tables = (GOAL_TOTALS, WINNER, DOUBLE_CHANCE, DRAW_NO_BET, BOTH_SCORE, CORRECT_SCORE, ODD_EVEN, EXACT_GOALS,
              HANDICAP, EURO_HANDICAP)
    if not any(bet_id in table for table in tables) and bet_id not in (7, 11, 24, 25, 27, 28, 29, 30, 32, 36, 37,
                                                                       43, 44, 49, 53, 110):
        return None
    full = _score(match, "ft")
    if full is None:
        return "unknown"
    if bet_id in GOAL_TOTALS:
        period, team = GOAL_TOTALS[bet_id]
        score = _score(match, period)
        return _total(_side(score, team), selection, line) if score else "unknown"
    period = next((table[bet_id] for table in (WINNER, DOUBLE_CHANCE, DRAW_NO_BET, BOTH_SCORE, CORRECT_SCORE,
                                               HANDICAP, EURO_HANDICAP) if bet_id in table), None)
    if period is None and bet_id in ODD_EVEN:
        period = ODD_EVEN[bet_id][0]
    if period is None and bet_id in EXACT_GOALS:
        period = EXACT_GOALS[bet_id][0]
    score = _score(match, period or "ft")
    if score is None:
        return "unknown"
    home, away = full
    if bet_id in WINNER:
        return _yes(_result(score) == selection) if selection in ("Home", "Draw", "Away") else "unknown"
    if bet_id in DOUBLE_CHANCE:
        parts = selection.split("/")
        return _yes(_result(score) in parts) if len(parts) == 2 else "unknown"
    if bet_id in DRAW_NO_BET:
        if selection not in ("Home", "Away"):
            return "unknown"
        return "push" if score[0] == score[1] else _yes(_result(score) == selection)
    if bet_id in BOTH_SCORE:
        return _yes((score[0] > 0 and score[1] > 0) == (selection == "Yes")) if selection in ("Yes", "No") \
            else "unknown"
    if bet_id in CORRECT_SCORE:
        found = re.match(r"^(\d+):(\d+)$", selection)
        return _yes((int(found.group(1)), int(found.group(2))) == score) if found else "unknown"
    if bet_id in ODD_EVEN:
        value = _side(score, ODD_EVEN[bet_id][1])
        return _yes((value % 2 == 1) == (selection == "Odd")) if selection in ("Odd", "Even") else "unknown"
    if bet_id in EXACT_GOALS:
        return _exact(_side(score, EXACT_GOALS[bet_id][1]), selection)
    if bet_id in HANDICAP:
        return _handicap(score, selection, line)
    if bet_id in EURO_HANDICAP:
        if line is None or selection not in ("Home", "Draw", "Away"):
            return "unknown"
        return _yes(_result((score[0] + line, score[1])) == selection)
    ht = _score(match, "1h")
    second = _score(match, "2h")
    if bet_id == 7:  # half time / full time
        parts = selection.split("/")
        return _yes(parts == [_result(ht), _result(full)]) if ht and len(parts) == 2 else "unknown"
    if bet_id == 11:  # highest scoring half
        if not ht:
            return "unknown"
        first, later = sum(ht), sum(second)
        wanted = "1st Half" if first > later else "2nd Half" if later > first else "Draw"
        return _yes(wanted == selection)
    if bet_id in (24, 25, 49):
        return _combo(full, selection)
    if bet_id in (27, 28):  # clean sheet
        return _yes(((away if bet_id == 27 else home) == 0) == (selection == "Yes"))
    if bet_id in (29, 30):  # win to nil, yes/no
        side = "Home" if bet_id == 29 else "Away"
        nil = (away if bet_id == 29 else home) == 0
        return _yes((_result(full) == side and nil) == (selection == "Yes"))
    if bet_id == 36:  # win to nil, by side
        return _yes(_result(full) == selection and (away if selection == "Home" else home) == 0) \
            if selection in ("Home", "Away") else "unknown"
    if bet_id in (32, 37, 53):  # win both halves
        if not ht:
            return "unknown"
        side = selection if bet_id == 32 else ("Home" if bet_id == 37 else "Away")
        both = _result(ht) == side and _result(second) == side
        return _yes(both if bet_id == 32 else both == (selection == "Yes"))
    if bet_id in (43, 44):  # team to score
        return _yes(((home if bet_id == 43 else away) > 0) == (selection == "Yes"))
    if bet_id == 110:  # scoring draw
        return _yes((home == away and home > 0) == (selection == "Yes"))
    return "unknown"


def _player_market(bet_id: int, selection: str, line: Optional[float], player: Optional[str],
                   match: Mapping[str, Any]) -> Optional[str]:
    if bet_id not in SCORER and bet_id not in PLAYER_COUNTS and bet_id != 257:
        return None
    if bet_id in SCORER and selection == "No Goalscorer":
        if SCORER[bet_id] == "any" or "first_scorer" not in match:
            return "unknown"
        return _yes(match.get("first_scorer") is None)
    players = match.get("players")
    if not player or not players:
        return "unknown"
    found = find_player(player, players)
    if found is None:
        return "unknown"
    if bet_id in SCORER:
        kind = SCORER[bet_id]
        if kind == "any":
            return _yes((found.get("goals") or 0) > 0) if found.get("goals") is not None else "unknown"
        key = f"{kind}_scorer"
        return _yes(match.get(key) == found.get("api_id")) if key in match else "unknown"
    if bet_id == 257:
        if found.get("goals") is None or found.get("assists") is None:
            return "unknown"
        return _yes(found["goals"] + found["assists"] > 0)
    return _total(found.get(PLAYER_COUNTS[bet_id]), selection, line)


def grade(bet_id: int, selection: str, line: Optional[float], player: Optional[str],
          match: Mapping[str, Any]) -> str:
    status = match.get("status")
    if status in VOID:
        return "void"
    if status not in FINAL:
        return "unknown"  # extra time settles 90-minute markets on a score the platform does not hold
    selection = str(selection)
    result = _goals_market(bet_id, selection, line, match)
    if result is not None:
        return result
    result = _player_market(bet_id, selection, line, player, match)
    if result is not None:
        return result
    if bet_id in CORNER_TOTALS or bet_id in (55, 56, 85):
        corners = _pair(match, "corners")
        if corners is None:
            return "unknown"
        if bet_id in CORNER_TOTALS:
            return _total(_side(corners, CORNER_TOTALS[bet_id]), selection, line)
        if bet_id == 55:
            return _yes(_result(corners) == selection) if selection in ("Home", "Draw", "Away") else "unknown"
        if bet_id == 56:
            return _handicap(corners, selection, line)
        total = sum(corners)  # three-way corners: Over and Under lose on the exact number
        if line is None:
            return "unknown"
        return _yes({"Over": total > line, "Under": total < line, "Exactly": total == line}.get(selection, False)) \
            if selection in ("Over", "Under", "Exactly") else "unknown"
    if bet_id in CARD_TOTALS or bet_id == 81:
        cards = _pair(match, "cards")
        if cards is None:
            return "unknown"
        if bet_id == 81:  # the card handicap, the home side's line as bet 56 stores it (D158, 21 Dec)
            return _handicap(cards, selection, line)
        return _total(_side(cards, CARD_TOTALS[bet_id]), selection, line)
    return "unknown"


def _minute(item: Mapping[str, Any]) -> Tuple[int, int]:
    time = item.get("time") or {}
    return int(time.get("elapsed") or 0), int(time.get("extra") or 0)


def from_events(events: Sequence[Mapping[str, Any]], *, home: int, away: int, home_goals: int,
                away_goals: int, bookings: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Half-time score, first and last scorer and cards on Spix's count from a match's events (API-Football shape).
    Halves and scorers only when the goals in the events add up to the full-time score (an own goal may be filed
    under either team; the filing that adds up is used). Cards only when the match has events; ``bookings`` says
    which of them are people who played (``bet_tracker_rules._card_points``)."""
    from .bet_tracker_rules import _card_points

    goals = sorted(((_minute(e), index, e) for index, e in enumerate(events)
                    if e.get("type") == "Goal" and str(e.get("detail") or "") != "Missed Penalty"),
                   key=lambda item: (item[0], item[1]))
    found: Dict[str, Any] = {}
    for own_goal_to_event_team in (True, False):
        halves = {"1h": [0, 0], "ft": [0, 0]}
        for (elapsed, _), _, item in goals:
            team = (item.get("team") or {}).get("id")
            if str(item.get("detail") or "") == "Own Goal" and not own_goal_to_event_team:
                team = away if team == home else home if team == away else None
            if team not in (home, away):
                break
            slot = 0 if team == home else 1
            halves["ft"][slot] += 1
            if elapsed <= 45:
                halves["1h"][slot] += 1
        else:
            if halves["ft"] == [home_goals, away_goals]:
                scorers = [(item.get("player") or {}).get("id") for _, _, item in goals
                           if str(item.get("detail") or "") != "Own Goal"]
                found.update(ht=tuple(halves["1h"]), first_scorer=scorers[0] if scorers else None,
                             last_scorer=scorers[-1] if scorers else None)
                break
    points = _card_points(list(events), **(bookings or {})) if events else None
    if points is not None:
        per_team = {str(home): 0, str(away): 0}
        for (team, _player), value in points.items():
            if team in per_team:
                per_team[team] += min(3, max(0, value))
        found["cards"] = (per_team[str(home)], per_team[str(away)])
    return found


PLAYER_FIELDS = ("goals", "assists", "shots_total", "shots_on", "fouls_committed")


def half_time_and_cards(events: Any, *, home: Any, away: Any, home_goals: Any, away_goals: Any,
                        bookings: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The two facts the half and cards markets grade on, ``ht`` and ``cards`` as (home, away): None when the events
    do not give one, so its picks wait."""
    if not events or None in (home, away, home_goals, away_goals):
        return {"ht": None, "cards": None}
    found = from_events(events, home=home, away=away, home_goals=home_goals, away_goals=away_goals, bookings=bookings)
    return {"ht": found.get("ht"), "cards": found.get("cards")}


def stored_bookings(session: Any, fixture_ids: Iterable[int]) -> Dict[int, Dict[str, Any]]:
    """``from_events``' ``bookings`` of each stored match (internal ids): both teams' own card totals, and the players
    listed without a minute, once anyone has one. The caller holds the gate."""
    from sqlalchemy import select

    from ..models import FixturePlayerStats, FixtureTeamStats, Player, Team

    ids = list(fixture_ids)
    booked: Dict[int, Dict[int, Tuple[Any, Any]]] = {}
    minutes: Dict[int, Dict[Any, Any]] = {}
    if ids:
        for fixture_id, team, yellow, red in session.execute(
                select(FixtureTeamStats.fixture_id, Team.api_football_id, FixtureTeamStats.yellow_cards,
                       FixtureTeamStats.red_cards).join(Team, Team.id == FixtureTeamStats.team_id)
                .where(FixtureTeamStats.fixture_id.in_(ids))):
            booked.setdefault(fixture_id, {})[team] = (yellow, red)
        for fixture_id, player, played in session.execute(
                select(FixturePlayerStats.fixture_id, Player.api_football_id, FixturePlayerStats.minutes)
                .join(Player, Player.id == FixturePlayerStats.player_id)
                .where(FixturePlayerStats.fixture_id.in_(ids))):
            minutes.setdefault(fixture_id, {})[player] = played
    return {fixture_id: {"booked": booked.get(fixture_id, {}),
                         "unused": {player for player, played in minutes.get(fixture_id, {}).items() if not played}
                         if any(minutes.get(fixture_id, {}).values()) else set()} for fixture_id in ids}


def stored_half_time_and_cards(session: Any, fixture_ids: Iterable[int]) -> Dict[int, Dict[str, Any]]:
    """``half_time_and_cards`` of each stored match (internal ids) from its saved events. The caller holds the gate."""
    from sqlalchemy import select
    from sqlalchemy.orm import aliased

    from ..models import Fixture, FixtureEvent, Team

    ids = list(fixture_ids)
    if not ids:
        return {}
    events: Dict[int, List[Any]] = {}
    for fixture_id, raw in session.execute(select(FixtureEvent.fixture_id, FixtureEvent.raw_json)
                                           .where(FixtureEvent.fixture_id.in_(ids))
                                           .order_by(FixtureEvent.fixture_id, FixtureEvent.event_index)):
        events.setdefault(fixture_id, []).append(raw or {})
    home, away = aliased(Team), aliased(Team)
    rows = session.execute(select(Fixture.id, home.api_football_id, away.api_football_id, Fixture.home_goals,
                                  Fixture.away_goals)
                           .join(home, home.id == Fixture.home_team_id).join(away, away.id == Fixture.away_team_id)
                           .where(Fixture.id.in_(ids)))
    bookings = stored_bookings(session, ids)
    return {fixture_id: half_time_and_cards(events.get(fixture_id), home=home_id, away=away_id,
                                            home_goals=home_goals, away_goals=away_goals,
                                            bookings=bookings[fixture_id])
            for fixture_id, home_id, away_id, home_goals, away_goals in rows}


def stored_matches(fixture_ids: Iterable[int], *, session_factory=None, gate=None) -> Dict[int, Dict[str, Any]]:
    """``grade``'s facts for each match by its API-Football id, from the platform database in one short read inside
    the gate: status and score, both teams' corners, halves, scorers and cards from the events, and the players
    who played (minutes above 0, their empty counts read as 0; a player who stayed on the bench is left out, so his
    bets stay unknown)."""
    from sqlalchemy import select
    from sqlalchemy.orm import aliased

    from ..db import get_sessionmaker
    from ..models import Fixture, FixtureEvent, FixturePlayerStats, FixtureTeamStats, Player, Team
    from .refresh_coordination import data_access

    ids = sorted({int(i) for i in fixture_ids})
    if not ids:
        return {}
    home_team, away_team = aliased(Team), aliased(Team)
    found: Dict[int, Dict[str, Any]] = {}
    with (gate or data_access)(), (session_factory or get_sessionmaker())() as session:
        internal: Dict[int, Tuple[int, int, int, int]] = {}
        rows = session.execute(
            select(Fixture.id, Fixture.api_football_id, Fixture.status, Fixture.home_goals, Fixture.away_goals,
                   Fixture.kickoff_utc, Fixture.home_team_id, Fixture.away_team_id, home_team.api_football_id.label("home_api"),
                   away_team.api_football_id.label("away_api"))
            .join(home_team, home_team.id == Fixture.home_team_id).join(away_team, away_team.id == Fixture.away_team_id)
            .where(Fixture.api_football_id.in_(ids)))
        for row in rows:
            found[row.api_football_id] = {"status": row.status, "home_goals": row.home_goals,
                                          "away_goals": row.away_goals, "kickoff": row.kickoff_utc}
            internal[row.id] = (row.api_football_id, row.home_team_id, row.home_api, row.away_api)
        if not internal:
            return found
        corners: Dict[int, List[Optional[int]]] = {}
        for row in session.execute(select(FixtureTeamStats.fixture_id, FixtureTeamStats.is_home,
                                          FixtureTeamStats.corners)
                                   .where(FixtureTeamStats.fixture_id.in_(list(internal)))):
            corners.setdefault(row.fixture_id, [None, None])[0 if row.is_home else 1] = row.corners
        events: Dict[int, List[Any]] = {}
        for row in session.execute(select(FixtureEvent.fixture_id, FixtureEvent.raw_json)
                                   .where(FixtureEvent.fixture_id.in_(list(internal)))
                                   .order_by(FixtureEvent.fixture_id, FixtureEvent.event_index)):
            events.setdefault(row.fixture_id, []).append(row.raw_json or {})
        bookings = stored_bookings(session, internal)
        players: Dict[int, List[Dict[str, Any]]] = {}
        for row in session.execute(
                select(FixturePlayerStats.fixture_id, FixturePlayerStats.team_id, FixturePlayerStats.minutes,
                       Player.api_football_id, Player.name,
                       *[getattr(FixturePlayerStats, name) for name in PLAYER_FIELDS])
                .join(Player, Player.id == FixturePlayerStats.player_id)
                .where(FixturePlayerStats.fixture_id.in_(list(internal)))):
            if not row.minutes:
                continue
            home_id = internal[row.fixture_id][1]
            players.setdefault(row.fixture_id, []).append(
                {"api_id": row.api_football_id, "name": row.name, "side": "home" if row.team_id == home_id else "away",
                 **{name: getattr(row, name) or 0 for name in PLAYER_FIELDS}})  # the API leaves a player's zeros empty
    for fixture_id, (api_id, _, home_api, away_api) in internal.items():
        match = found[api_id]
        pair = corners.get(fixture_id)
        if pair and None not in pair:
            match["corners"] = tuple(pair)
        if match["home_goals"] is not None and match["away_goals"] is not None:
            match.update(from_events(events.get(fixture_id, []), home=home_api, away=away_api,
                                     home_goals=match["home_goals"], away_goals=match["away_goals"],
                                     bookings=bookings[fixture_id]))
        if players.get(fixture_id):
            match["players"] = players[fixture_id]
    return found


def grade_pending(path: Path, loader: Callable[[List[int]], Mapping[int, Mapping[str, Any]]], *,
                  now: Optional[datetime] = None) -> Dict[str, int]:
    """Grade every built match that has finished and has no results yet; returns ``{matches, results}`` added.
    ``loader(fixture_ids)`` gives each match's facts (``grade``'s ``match``); a match still to finish waits."""
    stamp = (now or datetime.now(timezone.utc)).isoformat()
    added = {"matches": 0, "results": 0}
    with closing(sqlite3.connect(str(path))) as db:
        db.executescript(SCHEMA)
        waiting = [row[0] for row in db.execute(
            "SELECT fixture_id FROM built WHERE fixture_id NOT IN (SELECT fixture_id FROM graded) ORDER BY fixture_id")]
        if not waiting:
            return added
        facts = loader(waiting) or {}
        for fixture_id in waiting:
            match = facts.get(fixture_id)
            if not match or (match.get("status") not in FINAL | EXTRA_TIME | VOID):
                continue
            options = db.execute("SELECT DISTINCT bet_id, selection, line, player FROM prices WHERE fixture_id = ?",
                                 (fixture_id,)).fetchall()
            rows = [(fixture_id, bet_id, selection, line, player, grade(bet_id, selection, line, player, match))
                    for bet_id, selection, line, player in options]
            with db:
                db.executemany("INSERT INTO results VALUES (?, ?, ?, ?, ?, ?)", rows)
                db.execute("INSERT INTO graded VALUES (?, ?, ?, ?, ?)",
                           (fixture_id, match.get("status"), stamp, len(rows),
                            sum(row[-1] == "unknown" for row in rows)))
            added["matches"] += 1
            added["results"] += len(rows)
    return added


CARD_BETS = (*CARD_TOTALS, 81)


def regrade_cards(path: Path, loader: Callable[[List[int]], Mapping[int, Mapping[str, Any]]]) -> Dict[str, int]:
    """Grade the card bets of every graded match again (29 Dec: only people who played are counted) and update the
    results that change; nothing else moves. A bet never graded stays ``unknown``: this corrects results, it does not
    add any. A match with no card count now keeps its grades (``left``)."""
    counts = {"matches": 0, "checked": 0, "changed": 0, "matches_changed": 0, "left": 0}
    marks = ",".join("?" * len(CARD_BETS))
    with closing(sqlite3.connect(str(path))) as db:
        found: Dict[int, List[Any]] = {}
        for rowid, fixture_id, *bet in db.execute(
                f"SELECT rowid, fixture_id, bet_id, selection, line, player, result FROM results "
                f"WHERE bet_id IN ({marks}) AND result != 'unknown' ORDER BY fixture_id", CARD_BETS):
            found.setdefault(fixture_id, []).append((rowid, bet))
        facts = loader(list(found)) or {} if found else {}
        changes = []
        for fixture_id, rows in found.items():
            counts["matches"] += 1
            counts["checked"] += len(rows)
            match = facts.get(fixture_id)
            if not match or (match.get("status") in FINAL and not match.get("cards")):
                counts["left"] += 1
                continue
            new = [(result, rowid) for rowid, (bet_id, selection, line, player, old) in rows
                   if (result := grade(bet_id, selection, line, player, match)) != old]
            changes += new
            counts["matches_changed"] += bool(new)
        with db:
            db.executemany("UPDATE results SET result = ? WHERE rowid = ?", changes)
        counts["changed"] = len(changes)
    return counts
