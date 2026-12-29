"""When a match's goals and cards came, for the Research Area's halves and minutes (tracker D174, D173).

From the match events (stored since August 2026), only where they agree with what the page already shows: the goals must
add up to the score, or the match has no events at all; the cards must add up to each side's total, or they alone are
null. So the halves always add up to the full match beside them.

The pages' card totals are API-Football's team statistics, not Spix's count for bets (D172): a second yellow's sending-off
is there two cards or three, without a rule, and a coach's booking is not there. The cards listed are the reading that
adds up to the total.
"""
from __future__ import annotations

import itertools
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

GOAL_KINDS = {"Normal Goal": None, "Penalty": "penalty", "Own Goal": "own_goal"}
REDS = ("Red Card", "Second Yellow card")
REST_DAYS = 14


def _shootout(item: Mapping[str, Any]) -> bool:
    return "shootout" in str(item.get("comments") or "").lower()


def _side_cards(items: Sequence[Mapping[str, Any]], total: int) -> Optional[List[Mapping[str, Any]]]:
    """One side's cards that add up to ``total``, or None. Of a player sent off after two yellows, both are dropped, or
    the first kept, or both kept; a yellow before a straight red is kept, or dropped. Cards without a player only fill
    what the total still holds."""
    players: Dict[Any, List[Mapping[str, Any]]] = defaultdict(list)
    for item in items:
        players[item["player_api_id"]].append(item)
    unnamed, readings = players.pop(None, []), []
    for after_two, after_one in itertools.product((0, 1, 2), (1, 0)):
        kept = []
        for cards in players.values():
            reds = [card for card in cards if card["detail"] in REDS]
            yellows = [card for card in cards if card["detail"] not in REDS]
            kept += reds + (yellows[:after_two if len(yellows) > 1 else after_one] if reds else yellows)
        readings.append(kept)
    for kept in readings:
        if len(kept) == total:
            return kept
    for kept in readings:
        if 0 < total - len(kept) <= len(unnamed):
            return kept + unnamed[:total - len(kept)]
    return None


def match_events(events: Sequence[Mapping[str, Any]], *, home: Any, away: Any, score: Tuple[Any, Any],
                 cards: Tuple[Optional[int], Optional[int]], own: Optional[Tuple[Any, Optional[int]]] = None
                 ) -> Optional[Dict[str, Any]]:
    """``{goals, missed_penalties, cards}`` in match order, or None. ``home`` and ``away`` are API-Football's team ids;
    ``cards`` the two totals the page shows; ``own`` a player's id and card total, on a player's page. An own goal's
    team is the one it counted for, as the feed files it."""
    side = {home: "home", away: "away"}
    events = [item for item in events if not _shootout(item)]
    place = lambda item: (item["elapsed"], item["extra"] or 0, item["detail"] in REDS)  # noqa: E731
    base = lambda item: {"minute": item["elapsed"], "extra": item["extra"], "side": side[item["team_api_id"]]}  # noqa: E731
    goals = [item for item in events if item["event_type"] == "Goal" and item["detail"] in GOAL_KINDS]
    missed = [item for item in events if item["event_type"] == "Goal" and item["detail"] == "Missed Penalty"]
    if not events or any(item["elapsed"] is None or item["team_api_id"] not in side for item in goals + missed):
        return None
    if tuple(sum(side[item["team_api_id"]] == name for item in goals) for name in ("home", "away")) != tuple(score):
        return None
    cancelled = {item["player_api_id"] for item in events
                 if item["event_type"] == "Var" and str(item["detail"] or "").lower() == "red card cancelled"} - {None}
    shown = [item for item in events if item["event_type"] == "Card"
             and not (item["detail"] in REDS and item["player_api_id"] in cancelled)]
    kept: Optional[List[Mapping[str, Any]]] = []
    for team, total in ((home, cards[0]), (away, cards[1])):
        found = None if total is None else _side_cards([c for c in shown if c["team_api_id"] == team], total)
        kept = None if kept is None or found is None else kept + found
    if kept is not None and (any(item["elapsed"] is None or item["elapsed"] < 0 for item in kept) or (
            own is not None and own[1] is not None and sum(item["player_api_id"] == own[0] for item in kept) != own[1])):
        kept = None  # a minute the feed does not know, or a player's own total the list does not give
    return {"goals": [{**base(item), "kind": GOAL_KINDS[item["detail"]], "player": item["player_api_id"],
                       "assist": item["assist_api_id"]} for item in sorted(goals, key=place)],
            "missed_penalties": [{**base(item), "player": item["player_api_id"]} for item in sorted(missed, key=place)],
            "cards": None if kept is None else [
                {**base(item), "colour": "red" if item["detail"] in REDS else "yellow", "player": item["player_api_id"]}
                for item in sorted(kept, key=place)]}


def log_events(repo, session, rows: Iterable[Mapping[str, Any]], totals, *, own=None) -> Dict[int, Optional[dict]]:
    """``match_events`` of each row's match by fixture id. ``totals`` gives a row's home and away card totals, ``own``
    its player's id and card total."""
    rows = list(rows)
    stored = repo.match_events(session, [row["fixture_id"] for row in rows])
    api = repo.team_api_ids(session, {row[f"{side}_team_id"] for row in rows for side in ("home", "away")})
    return {row["fixture_id"]: match_events(
        stored.get(row["fixture_id"], ()), home=api.get(row["home_team_id"]), away=api.get(row["away_team_id"]),
        score=(row["home_goals"], row["away_goals"]), cards=totals(row), own=own(row) if own else None) for row in rows}


def rest(repo, session, match: Mapping[str, Any]) -> Dict[str, Optional[int]]:
    """Whole days (UTC) since each side's last stored match of any competition, one still to be played before this
    counted too; None without one in ``REST_DAYS`` days."""
    kickoff = match["kickoff_utc"]
    return {side: repo.days_since_last_match(session, match[f"{side}_team_id"], before=kickoff, within=REST_DAYS)
            for side in ("home", "away")}
