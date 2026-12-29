"""The bet tracker's leg rules (tracker D143): where each leg of a tracked bet stands, from one API-Football
``/fixtures?ids=`` answer. Plan: ``docs/superpowers/plans/2026-12-02-bet-tracker-backend.md``.

Counting follows Spix's grading. Totals and results settle on 90 minutes, extra time and penalties left out.
Quarter lines are two half-stakes (``asian_outcome``). Cards are counted as Spix counts them
(``yellow_1_red_2_max_3_per_player``): yellow 1, red 2, at most 3 per player, players only. Live, the count comes
from the events feed, so a card shown to a player who never came on still counts here.

A card whose player has no id counts as its own player.

A leg is decided early only when no later event can change it: an Over already won, an Under already lost, both teams
to score once both have scored. Each answer is counted from scratch, so a goal ruled out or a red card cancelled
lowers the count and reopens the leg. Pure functions: no provider calls, no database.

The new markets (D158) follow the same rules on their own part of the match: a first-half leg counts the first half
and is decided at half time (``score.halftime``), a second-half leg counts the goals after it and settles at full time,
a team's total counts that team only, and double chance and the highest-scoring half settle at full time. Team cards
and the card handicap (21 Dec) count cards as the cards total does.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Tuple

from .. import new_markets
from ..settlement import asian_outcome, count as _count

MARKETS = ("goals", "corners", "cards", "btts", "moneyline", "spreads")
TOTALS = ("goals", "corners", "cards")
SIDES = {"goals": ("over", "under"), "corners": ("over", "under"), "cards": ("over", "under"),
         "btts": ("yes", "no"), "moneyline": ("home", "draw", "away"), "spreads": ("home", "away")}
NOT_STARTED = frozenset({"NS", "TBD"})
LIVE = frozenset({"1H", "HT", "2H", "LIVE", "INT", "SUSP"})
PAST_90 = frozenset({"ET", "BT", "P", "AET", "PEN"})  # regulation is over; the 90-minute score is score.fulltime
FINISHED = frozenset({"FT", "AET", "PEN"})
POSTPONED = frozenset({"PST"})
CALLED_OFF = frozenset({"CANC", "ABD"})
AWARDED = frozenset({"AWD", "WO"})
DECIDED = frozenset({"won", "half_won", "lost", "half_lost", "stake_back", "void"})
STATES = ("waiting", "live", "won", "half_won", "lost", "half_lost", "stake_back", "void", "unknown")
_OUTCOME = {"hit": "won", "half_hit": "half_won", "push": "stake_back", "half_miss": "half_lost", "miss": "lost"}
NO_CORNERS = "Spix can't count corners for this match."
NO_CORNERS_EXTRA_TIME = "Spix can't count corners for this match: the statistics include extra time."
POSTPONED_NOTE = "Postponed. This leg waits for the new date."
CALLED_OFF_NOTE = "Called off: most bookmakers void this leg."  # the owner's wording, 2 Dec
AWARDED_NOTE = "Awarded without a full match: Spix can't settle this leg."  # the owner's wording, 2 Dec
# D158; cards is already followed. Markets retired on 21 Dec stay, so a leg tracked before still settles.
CATALOGUE = tuple(m for m in {**new_markets.MARKETS, **new_markets.RETIRED} if m not in MARKETS)
FIRST_HALF_OVER = frozenset({"HT", "2H"}) | PAST_90 | FINISHED
_BASE = {"total": "goals", "two_way": "btts", "three_way": "moneyline", "handicap": "spreads"}
_CORNERS = ("home_corners", "away_corners", "corners_spreads")
_CARDS = ("home_cards", "away_cards", "cards_spreads")  # the owner's list of 21 Dec


def _line(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        line = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return line if math.isfinite(line) and math.isclose(line * 4, round(line * 4), abs_tol=1e-8) else None


def offered(leg: Mapping[str, Any]) -> bool:
    """Whether a new leg's market can be tracked now (D158, owner 23 Dec): a new market once ``SPIX_NEW_MARKETS`` is
    on, a retired one never. A leg saved before is still followed (``supported``), whatever the switch says."""
    market = leg.get("market")
    if market in new_markets.RETIRED:
        return False
    return market not in CATALOGUE or new_markets.enabled()


def supported(leg: Mapping[str, Any]) -> bool:
    """Spix's markets, a known side, and a whole, half or quarter line where the market has one."""
    market, side = leg.get("market"), leg.get("side")
    if market in CATALOGUE:
        spec = new_markets.spec_of(market)
        if side not in spec["sides"]:
            return False
        if not spec["has_line"]:
            return True
        line = _line(leg.get("line"))
        return line is not None and (spec["kind"] == "handicap" or line >= 0)
    if market not in MARKETS or side not in SIDES[market]:
        return False
    if market in TOTALS:
        line = _line(leg.get("line"))
        return line is not None and line >= 0
    if market == "spreads":
        return _line(leg.get("line")) is not None
    return True


def _number(line: float) -> str:
    return f"{line:g}"


def label(leg: Mapping[str, Any], home: str, away: str) -> str:
    """The leg in plain words, as the messages and the My bets page show it."""
    market, side, line = leg.get("market"), leg.get("side"), _line(leg.get("line"))
    if market in CATALOGUE:
        return new_markets.label(market, side, line, home, away)
    if market in TOTALS:
        return f"{market.capitalize()} {side} {_number(line)}"
    if market == "btts":
        return f"Both teams to score: {side}"
    if market == "moneyline":
        return "Draw" if side == "draw" else f"{home if side == 'home' else away} to win"
    team = home if side == "home" else away
    return f"{team} {'0' if line == 0 else f'{line:+g}'}"


def _unnamed_cards(events: Any, booked: Optional[Mapping[Any, Any]]) -> set:
    """The indexes of the bookings with no player id that are a player's. The feed gives a coach's booking no id and
    leaves it out of the team's own totals; a real player it could not name is in them. So per team and colour, as
    many count as ``booked`` (``{team id: (yellows, reds)}``) holds beyond the bookings with an id."""
    spare = {(str(team), colour): _count(value) or 0 for team, pair in (booked or {}).items()
             for colour, value in zip(("yellow card", "red card"), pair)}
    unnamed = []
    for index, item in enumerate(events):
        if not isinstance(item, Mapping) or str(item.get("type") or "") != "Card":
            continue
        key = (str((item.get("team") or {}).get("id")), str(item.get("detail") or "").strip().lower())
        if (item.get("player") or {}).get("id") is None:
            unnamed.append((index, key))
        elif key in spare:
            spare[key] -= 1
    counted = set()
    for index, key in unnamed:
        if spare.get(key, 0) > 0:
            spare[key] -= 1
            counted.add(index)
    return counted


def answer_bookings(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """``_card_points``' ``booked`` and ``unused`` from a ``/fixtures`` answer: the team totals and the players listed
    without a minute, once anyone has one."""
    booked, minutes = {}, {}
    for side in answer.get("statistics") or ():
        values = {item.get("type"): item.get("value") for item in (side or {}).get("statistics") or ()
                  if isinstance(item, Mapping)}
        booked[((side or {}).get("team") or {}).get("id")] = (values.get("Yellow Cards"), values.get("Red Cards"))
    for side in answer.get("players") or ():
        for item in (side or {}).get("players") or ():
            games = (((item or {}).get("statistics") or [{}])[0] or {}).get("games") or {}
            minutes[((item or {}).get("player") or {}).get("id")] = games.get("minutes")
    return {"booked": booked, "unused": {player for player, played in minutes.items() if not played}
            if any(minutes.values()) else set()}


def _card_points(events: Any, *, booked: Optional[Mapping[Any, Any]] = None,
                 unused: Any = ()) -> Optional[Dict[Tuple[str, str], int]]:
    """Card points per (team, player) over 90 minutes, from the events: yellow 1, red 2. None without events. Only
    people who played count, as the bookmakers settle (29 Dec): not the coaches (``_unnamed_cards``), nor the
    substitutes in ``unused`` who never came on."""
    if not isinstance(events, list):
        return None
    counted = _unnamed_cards(events, booked)
    came_on = {str((item.get(role) or {}).get("id")) for item in events
               if isinstance(item, Mapping) and item.get("type") == "subst" for role in ("player", "assist")}
    bench = {str(player) for player in unused} - came_on
    points: Dict[Tuple[str, str], int] = {}
    for index, item in enumerate(events):
        if not isinstance(item, Mapping):
            continue
        elapsed = _count((item.get("time") or {}).get("elapsed"))
        team = (item.get("team") or {}).get("id")
        player = (item.get("player") or {}).get("id")
        if elapsed is None or elapsed > 90 or team is None:
            continue
        if str(item.get("type") or "") == "Card" and (index not in counted if player is None else str(player) in bench):
            continue
        # The feed sometimes books a player without an id (Espanyol v Getafe, 30 Nov): that card counts on its own.
        key = (str(team), str(player) if player is not None else f"unnamed-{index}")
        kind, detail = str(item.get("type") or ""), str(item.get("detail") or "").strip().lower()
        if kind == "Card" and detail == "yellow card":
            points[key] = points.get(key, 0) + 1
        elif kind == "Card" and detail in ("red card", "second yellow card", "yellow-red card"):
            points[key] = points.get(key, 0) + 2
        elif kind == "Var" and detail == "red card cancelled" and points.get(key, 0) >= 2:
            points[key] -= 2
    return points


def match_state(row: Mapping[str, Any]) -> Dict[str, Any]:
    """The facts the rules need from one ``/fixtures`` answer: status, minute, the 90-minute score, cards on Spix's
    count and corners. A number Spix cannot know is None."""
    fixture, teams = row.get("fixture") or {}, row.get("teams") or {}
    status = fixture.get("status") or {}
    short = str(status.get("short") or "").strip().upper()
    home_id, away_id = (teams.get("home") or {}).get("id"), (teams.get("away") or {}).get("id")
    source = ((row.get("score") or {}).get("fulltime") or {}) if short in PAST_90 else (row.get("goals") or {})
    goals = (_count(source.get("home")), _count(source.get("away")))
    goals = tuple(int(value) if value is not None else None for value in goals)

    points = _card_points(row.get("events"), **answer_bookings(row))
    cards: Tuple[Optional[int], Optional[int]] = (None, None)
    if points is not None and home_id is not None and away_id is not None:
        per_team = {str(home_id): 0, str(away_id): 0}
        for (team, _player), value in points.items():
            if team in per_team:
                per_team[team] += min(3, max(0, value))
        cards = (per_team[str(home_id)], per_team[str(away_id)])

    corners: Tuple[Optional[int], Optional[int]] = (None, None)
    statistics = row.get("statistics")
    if short not in PAST_90 and isinstance(statistics, list) and len(statistics) == 2:
        found = {}
        for team_stats in statistics:
            team = str(((team_stats or {}).get("team") or {}).get("id"))
            values = [item.get("value") for item in (team_stats or {}).get("statistics") or ()
                      if isinstance(item, Mapping) and item.get("type") == "Corner Kicks"]
            # API-Football leaves a team's corners null until its first one
            found[team] = 0 if values and values[0] is None else _count(values[0]) if values else None
        if None not in (found.get(str(home_id)), found.get(str(away_id))):
            corners = (int(found[str(home_id)]), int(found[str(away_id)]))

    halftime = (row.get("score") or {}).get("halftime") or {}
    halftime = (_count(halftime.get("home")), _count(halftime.get("away")))
    elapsed = status.get("elapsed")
    return {"event_id": str(fixture.get("id") or ""), "status": short,
            "halftime": None if None in halftime else tuple(int(value) for value in halftime),
            "minute": elapsed if isinstance(elapsed, int) and not isinstance(elapsed, bool) else None,
            "kickoff": fixture.get("date"), "league_id": (row.get("league") or {}).get("id"),
            "home_team": (teams.get("home") or {}).get("name"), "away_team": (teams.get("away") or {}).get("name"),
            "goals": goals, "cards": cards, "corners": corners}


def _needed(line: float) -> int:
    """The smallest count that wins an Over outright: 4 for over 3.5, 3 for over 2.25."""
    total = max(0, math.floor(line))
    while asian_outcome(total, line, over=True) != "hit":
        total += 1
    return total


def evaluate(leg: Mapping[str, Any], state: Mapping[str, Any], *, settled: bool = True) -> Dict[str, Any]:
    """``{"state", "count", "needed", "note"}`` for one leg. ``settled`` says the corners statistics after full time
    have stopped moving (the tracker's two agreeing polls); a corners leg waits for it."""
    market, side, line = leg.get("market"), leg.get("side"), _line(leg.get("line"))
    status = state.get("status")
    result: Dict[str, Any] = {"state": "unknown", "count": None,
                              "needed": _needed(line) if market in TOTALS and side == "over" and line is not None
                              else None, "note": None}
    if not supported(leg):
        result["note"] = "Spix can't follow this leg."
        return result
    if status in NOT_STARTED or not status:
        return {**result, "state": "waiting"}
    if status in POSTPONED:
        return {**result, "state": "waiting", "note": POSTPONED_NOTE}
    if status in CALLED_OFF:
        return {**result, "state": "void", "note": CALLED_OFF_NOTE}
    if status in AWARDED:
        return {**result, "note": AWARDED_NOTE}
    if market in CATALOGUE:
        return _evaluate_new(leg, state, result, settled=settled)
    final = status in PAST_90 or status in FINISHED
    home, away = state.get(market) if market in TOTALS else state.get("goals") or (None, None)
    if home is None or away is None:
        minute = state.get("minute")
        if market == "corners" and status in LIVE and status != "HT" and (minute is None or minute < 45):
            # the feed's statistics can start a quarter of an hour in (Real Sociedad v Real Madrid, 2 Dec)
            return {**result, "state": "live"}
        if market == "corners":
            return {**result, "note": NO_CORNERS_EXTRA_TIME if status in PAST_90 else NO_CORNERS}
        return {**result, "state": "live" if not final else "unknown"}

    if market in TOTALS:
        total = home + away
        result["count"] = total
        outcome = asian_outcome(total, line, over=side == "over")
        if final and (market != "corners" or settled):
            result["state"] = _OUTCOME[outcome]
        elif (side == "over" and outcome == "hit") or (side == "under" and outcome == "miss"):
            result["state"] = _OUTCOME[outcome]
        else:
            result["state"] = "live"
        return result
    if market == "btts":
        both = home > 0 and away > 0
        result["count"] = int(home > 0) + int(away > 0)
        if both or final:
            result["state"] = "won" if both == (side == "yes") else "lost"
        else:
            result["state"] = "live"
        return result
    margin = home - away if side in ("home", "draw") else away - home
    result["count"] = margin
    if not final:
        result["state"] = "live"
    elif market == "moneyline":
        result["state"] = "won" if (margin == 0) == (side == "draw") and (side == "draw" or margin > 0) else "lost"
    else:
        result["state"] = _OUTCOME[asian_outcome(margin, -line)]
    return result


def _evaluate_new(leg: Mapping[str, Any], state: Mapping[str, Any], result: Dict[str, Any], *,
                  settled: bool) -> Dict[str, Any]:
    """A new market's leg (D158): its own part of the match, then today's rule for its kind."""
    market, side, line = leg.get("market"), leg.get("side"), _line(leg.get("line"))
    status = state.get("status")
    final = status in PAST_90 or status in FINISHED
    goals = tuple(state.get("goals") or (None, None))
    halftime = state.get("halftime")
    if market in ("double_chance", "highest_half"):
        if not final:
            return {**result, "state": "live"}
        if None in goals or (market == "highest_half" and halftime is None):
            return {**result, "state": "unknown"}
        if market == "double_chance":
            home, away = goals
            won = {"home_draw": home >= away, "home_away": home != away, "draw_away": away >= home}[side]
            return {**result, "state": "won" if won else "lost", "count": home - away}
        first, second = sum(halftime), sum(goals) - sum(halftime)
        won = {"first": first > second, "second": second > first, "equal": first == second}[side]
        return {**result, "state": "won" if won else "lost"}
    if market in _CORNERS:
        corners = tuple(state.get("corners") or (None, None))
        if None in corners:  # today's corners rules decide live, unknown and the note
            probe = evaluate({"market": "corners", "side": "over", "line": 0.5}, state, settled=settled)
            return {**result, "state": probe["state"], "note": probe["note"]}
        if market == "corners_spreads":
            if final and not settled:
                return {**result, "state": "live"}
            base, sub = {"market": "spreads", "side": side, "line": line}, {**state, "goals": corners}
        else:
            pair = (corners[0], 0) if market == "home_corners" else (corners[1], 0)
            base, sub = {"market": "corners", "side": side, "line": line}, {**state, "corners": pair}
        return evaluate(base, sub, settled=settled)
    if market in _CARDS:
        # Spix's count, as the cards total: a team's Over is decided once it passes the line, its Under and the
        # handicap only at full time (a late red can still come)
        cards = tuple(state.get("cards") or (None, None))
        if market == "cards_spreads":
            return evaluate({"market": "spreads", "side": side, "line": line}, {**state, "goals": cards},
                            settled=settled)
        pair = (cards[0], 0) if market == "home_cards" else (cards[1], 0)
        return evaluate({"market": "cards", "side": side, "line": line},
                        {**state, "cards": (None, None) if None in cards else pair}, settled=settled)
    if market.startswith("h1_"):
        if status == "1H" and None not in goals:
            pair, sub_status = goals, "1H"
        elif halftime is not None and status in FIRST_HALF_OVER:
            pair, sub_status = halftime, "FT"
        else:
            return {**result, "state": "live" if status in LIVE and not final else "unknown"}
    elif market.startswith("h2_"):
        if status in ("1H", "HT"):
            pair, sub_status = (0, 0), "2H"
        elif halftime is None or None in goals:
            return {**result, "state": "live" if not final else "unknown"}
        else:
            pair, sub_status = (goals[0] - halftime[0], goals[1] - halftime[1]), status
    else:
        if None in goals:
            return {**result, "state": "live" if not final else "unknown"}
        pair, sub_status = goals, status
    if market.endswith("home_goals"):
        pair = (pair[0], 0)
    elif market.endswith("away_goals"):
        pair = (pair[1], 0)
    base = {"market": _BASE[new_markets.spec_of(market)["kind"]], "side": side, "line": line}
    return evaluate(base, {**state, "status": sub_status, "goals": pair}, settled=settled)
