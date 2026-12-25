"""Priced like this on the match card (tracker D156, design ``docs/superpowers/specs/2026-12-16-spix-picks-design.md``
section 5): ``pick-evidence.v2``.

Each Most likely pick gets its own groups of past matches where the same bet was priced like tonight: the home
team's 12, the away team's 12 and the league's 40 closest by the bet's own chance (log-odds distance, ties to the
newer match). A group agrees when the bet came in more often than those chances said, by more than luck explains
for a group that size (a Poisson-binomial tail under ``ALPHA``), and leans against it the other way. The card's
sentence keeps D82's wording, with "In line with the price." in the middle. The combined reading (every match in
the pick's groups once) is recorded for the picker and the tests, not shown. Pure: the history comes in as plain
dicts (``services.priced_history_store``), and nothing here changes a pick.

A history row is ``{date, season, competition, home_id, away_id, home, away, home_goals, away_goals, corners,
home_mean, away_mean, corners_over: {line: over chance}}``; the means are None without a usable fit.

A pick in a new market (D158) reads ``chances`` instead: the past-chances file's rows by market
(``services.priced_markets_store``), each past match's chance being that bet's own prices. A team's past match is read
from the team's own side (``new_markets.flip`` when it played the other venue), a match that did not price the bet or
was void is left out, and everything in the file before kickoff counts; the pick's ``since`` is the file's start.
Its groups carry no means and no detail line, and its matches no stat.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import new_markets, pick_evidence, recommendations
from .priced_history import corners_chance, goal_chance, logit_distance, stand_in_means

VERSION = "pick-evidence.v2"
TEAM_MATCHES, TEAM_MINIMUM, CORNERS_TEAM_MINIMUM = 12, 8, 6
LEAGUE_MATCHES, LEAGUE_MINIMUM = 40, 20
ALPHA = 0.20  # chosen on the tuning seasons 2013–2022 (study, 16 Dec; D156)
AGREES, IN_LINE, AGAINST = "agrees", "in_line", "leans_against"
VERDICTS = ("All three groups agree.", "Both groups agree.", "All three groups lean against it.",
            "Both groups lean against it.", "Two of the three groups lean against it.", "Two of the three groups agree.",
            "The groups are split.", "Only one group clearly agrees.", "In line with the price.")
SHOWN = ("date", "season", "competition", "home", "away", "home_goals", "away_goals", "corners")


def window_start(kickoff_day: str) -> str:
    """1 August two seasons before the one ``kickoff_day`` falls in (a season starts on 1 August)."""
    year, month = int(kickoff_day[:4]), int(kickoff_day[5:7])
    season = year if month >= 8 else year - 1
    return f"{season - 2}-08-01"


def past_chance(pick: Mapping[str, Any], row: Mapping[str, Any], view: str) -> Optional[float]:
    """The pick's chance in a past match, seen from a group view; None when that match had no price for it."""
    if pick["market"] == "corners":
        if row.get("corners") is None:
            return None
        return corners_chance(pick, row.get("corners_over") or {})
    if row.get("home_mean") is None or row.get("away_mean") is None:
        return None
    return goal_chance(pick, *stand_in_means(row, view))


def _closest(rows: List[dict], chance: float, n: int) -> List[dict]:
    rows.sort(key=lambda r: (logit_distance(r["chance"], chance), pick_evidence._newest_first(r)))
    return sorted(rows[:n], key=pick_evidence._newest_first)


def team_group(history: Sequence[Mapping[str, Any]], team_id: int, pick: Mapping[str, Any], chance: float,
               before: str, since: str, *, view: str, n: int = TEAM_MATCHES) -> List[dict]:
    """The team's ``n`` matches from ``since`` and before ``before`` where ``pick`` (read from ``view``, the side
    the team plays tonight) was priced closest to ``chance``, newest first, each with ``venue`` and ``chance``."""
    rows = []
    for row in history:
        if not since <= row["date"] < before:
            continue
        venue = "H" if row["home_id"] == team_id else "A" if row["away_id"] == team_id else None
        if venue is None:
            continue
        found = {**row, "venue": venue}
        found["chance"] = past_chance(pick, found, view)
        if found["chance"] is not None:
            rows.append(found)
    return _closest(rows, chance, n)


def league_group(history: Sequence[Mapping[str, Any]], league: str, pick: Mapping[str, Any], chance: float,
                 before: str, since: str, *, n: int = LEAGUE_MATCHES) -> List[dict]:
    """The league's ``n`` matches from ``since`` and before ``before`` where ``pick`` was priced closest."""
    rows = []
    for row in history:
        if row["competition"] != league or not since <= row["date"] < before:
            continue
        found = {**row, "venue": None}
        found["chance"] = past_chance(pick, found, "league")
        if found["chance"] is not None:
            rows.append(found)
    return _closest(rows, chance, n)


def _distribution(chances: Sequence[float]) -> List[float]:
    """P(X = k) for k = 0..n, where X counts wins of independent bets with these chances."""
    dist = [1.0]
    for p in chances:
        nxt = [0.0] * (len(dist) + 1)
        for k, mass in enumerate(dist):
            nxt[k] += mass * (1 - p)
            nxt[k + 1] += mass * p
        dist = nxt
    return dist


def upper_tail(chances: Sequence[float], won: int) -> float:
    return min(1.0, sum(_distribution(chances)[max(won, 0):]))


def lower_tail(chances: Sequence[float], won: int) -> float:
    return min(1.0, sum(_distribution(chances)[:won + 1]))


def state(chances: Sequence[float], won: int, *, alpha: float = ALPHA) -> str:
    if upper_tail(chances, won) <= alpha:
        return AGREES
    if lower_tail(chances, won) <= alpha:
        return AGAINST
    return IN_LINE


def verdict(states: Sequence[str]) -> str:
    """D82's sentences over two or three groups, with "In line with the price." in the middle."""
    n, backs, against = len(states), sum(s == AGREES for s in states), sum(s == AGAINST for s in states)
    if backs == n:
        return "All three groups agree." if n == 3 else "Both groups agree."
    if against == n:
        return "All three groups lean against it." if n == 3 else "Both groups lean against it."
    if against >= 2:
        return "Two of the three groups lean against it."
    if backs == 2:
        return "Two of the three groups agree."
    if backs and against:
        return "The groups are split."
    if backs:
        return "Only one group clearly agrees."
    return "In line with the price."


def combined(groups: Sequence[Mapping[str, Any]], *, alpha: float = ALPHA) -> dict:
    """Every match in the pick's groups once (the first group it appears in decides its result), its wins against
    what the prices said: ``{won, of, expected, z, state}``."""
    seen, chances, won = set(), [], 0
    for group in groups:
        for row, result in zip(group["rows"], group["results"]):
            key = (row["date"], row["home_id"], row["away_id"])
            if key in seen:
                continue
            seen.add(key)
            chances.append(row["chance"])
            won += bool(result)
    expected = sum(chances)
    spread = math.sqrt(sum(p * (1 - p) for p in chances))
    return {"won": won, "of": len(chances), "expected": round(expected, 1),
            "z": round((won - expected) / spread, 2) if spread else 0.0, "state": state(chances, won, alpha=alpha)}


def _shown(row: Mapping[str, Any], result: bool) -> dict:
    out = {key: row[key] for key in SHOWN}
    if row["venue"]:
        out["venue"] = row["venue"]
    return out | {"chance": round(row["chance"], 3), "won": bool(result)}


def _chance(pick: Mapping[str, Any]) -> Optional[float]:
    value = pick.get("chance")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 1:
        return None
    return float(value)


def _pick_evidence(pick, history, league, team_ids, names, before, since, options, alpha) -> Optional[dict]:
    chance = _chance(pick)
    if chance is None or pick.get("market") not in recommendations.MARKETS or pick.get("side") is None:
        return None
    team_least = CORNERS_TEAM_MINIMUM if pick["market"] == "corners" else TEAM_MINIMUM
    candidates = [
        ("home", names[0], team_group(history, team_ids[0], pick, chance, before, since, view="home"), team_least),
        ("away", names[1], team_group(history, team_ids[1], pick, chance, before, since, view="away"), team_least),
        ("league", None, league_group(history, league, pick, chance, before, since), LEAGUE_MINIMUM)]
    groups = [{"key": key, "team": team, "rows": rows} for key, team, rows, least in candidates if len(rows) >= least]
    if len(groups) < 2:
        return None
    shown = []
    for g in groups:
        g["results"] = [pick_evidence.won(pick, r, view=g["key"]) for r in g["rows"]]
        chances = [r["chance"] for r in g["rows"]]
        shown.append({"key": g["key"], "team": g["team"], "won": sum(g["results"]), "of": len(g["rows"]),
                      "expected": round(sum(chances), 1), "state": state(chances, sum(g["results"]), alpha=alpha),
                      "chance_from": round(min(chances), 2), "chance_to": round(max(chances), 2),
                      "means": pick_evidence.means(pick, view=g["key"], home=names[0], away=names[1]),
                      "matches": [_shown(r, won) for r, won in zip(g["rows"], g["results"])]})
    return {"verdict": verdict([g["state"] for g in shown]),
            "detail": pick_evidence.detail(pick, groups, options, names[0], names[1], at="at this price"),
            "groups": shown, "combined": combined(groups, alpha=alpha)}


def _bet_key(option: Mapping[str, Any]) -> tuple:
    line = option.get("line")
    return option["market"], option["side"], None if line is None else round(float(line), 2)


def _new_index(chances: Mapping[str, Sequence[Mapping[str, Any]]], pick: Mapping[str, Any],
               before: str) -> Dict[Any, Dict[tuple, Mapping[str, Any]]]:
    """Past matches before ``before`` with a won or lost result on the pick's market or its flip, by fixture."""
    index: Dict[Any, Dict[tuple, Mapping[str, Any]]] = {}
    for market in dict.fromkeys([pick["market"], new_markets.flip(pick)["market"]]):
        for row in chances.get(market) or ():
            if row["date"] < before and row.get("result") in ("won", "lost"):
                index.setdefault(row["fixture_id"], {})[_bet_key(row)] = row
    return index


def _new_group(index, pick: Mapping[str, Any], chance: float, *, n: int, team_id: Optional[int] = None,
               view: Optional[str] = None, league: Optional[str] = None) -> List[dict]:
    """A team's (``team_id``, playing ``view`` tonight) or a league's ``n`` matches where the bet, read from the
    team's own side, was priced closest to ``chance``."""
    rows = []
    for bets in index.values():
        match = next(iter(bets.values()))
        if team_id is not None:
            venue = "home" if match["home_id"] == team_id else "away" if match["away_id"] == team_id else None
            if venue is None:
                continue
            bet = new_markets.from_view(pick, "home") if venue == view else new_markets.flip(pick)
        elif match["competition"] == league:
            venue, bet = None, pick
        else:
            continue
        found = bets.get(_bet_key(bet))
        if found is not None:
            rows.append({**found, "venue": {"home": "H", "away": "A"}.get(venue), "won": found["result"] == "won"})
    return _closest(rows, chance, n)


def _season(value: Any) -> Any:
    return f"{value}/{(value + 1) % 100:02d}" if isinstance(value, int) else value


def _shown_new(row: Mapping[str, Any]) -> dict:
    out = {"date": row["date"], "season": _season(row["season"]), "competition": row["competition"],
           "home": row["home"], "away": row["away"]}
    if row["venue"]:
        out["venue"] = row["venue"]
    return out | {"chance": round(row["chance"], 3), "won": row["won"]}


def _new_pick_evidence(pick, chances, league, team_ids, names, before, since, alpha) -> Optional[dict]:
    chance = _chance(pick)
    if chance is None or pick.get("side") is None:
        return None
    index = _new_index(chances, pick, before)
    team_least = CORNERS_TEAM_MINIMUM if new_markets.FAMILY.get(pick["market"]) == "corners" else TEAM_MINIMUM
    candidates = [
        ("home", names[0], _new_group(index, pick, chance, n=TEAM_MATCHES, team_id=team_ids[0], view="home"),
         team_least),
        ("away", names[1], _new_group(index, pick, chance, n=TEAM_MATCHES, team_id=team_ids[1], view="away"),
         team_least),
        ("league", None, _new_group(index, pick, chance, n=LEAGUE_MATCHES, league=league), LEAGUE_MINIMUM)]
    groups = [{"key": key, "team": team, "rows": rows, "results": [r["won"] for r in rows]}
              for key, team, rows, least in candidates if len(rows) >= least]
    if len(groups) < 2:
        return None
    shown = []
    for g in groups:
        chances_said = [r["chance"] for r in g["rows"]]
        won = sum(g["results"])
        shown.append({"key": g["key"], "team": g["team"], "won": won, "of": len(g["rows"]),
                      "expected": round(sum(chances_said), 1), "state": state(chances_said, won, alpha=alpha),
                      "chance_from": round(min(chances_said), 2), "chance_to": round(max(chances_said), 2),
                      "means": None, "matches": [_shown_new(r) for r in g["rows"]]})
    # the market's own start: the card markets (21 Dec) are priced from the price table only, from 6 Oct
    dates = [r["date"] for m in dict.fromkeys([pick["market"], new_markets.flip(pick)["market"]])
             for r in chances.get(m) or ()]
    return {"verdict": verdict([g["state"] for g in shown]), "detail": None, "groups": shown,
            "combined": combined(groups, alpha=alpha), "since": min(dates) if dates else since}


def build_v2(block: Mapping[str, Any], fixture: Mapping[str, Any], *, history: Sequence[Mapping[str, Any]],
             team_ids: Optional[tuple], figures: Mapping[str, Any], alpha: float = ALPHA,
             chances: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
             chances_since: Optional[str] = None) -> Dict[str, Any]:
    """``{"story", "evidence", "picks"}`` for one card, as ``pick_evidence.build``: ``evidence`` is None outside the
    domestic leagues, without the teams, or when no pick has two groups; ``picks`` maps each Most likely position
    that has groups to its verdict, detail, groups and combined reading. A new-market pick (D158) reads ``chances``
    and carries its own ``since`` (``chances_since``, the past-chances file's start)."""
    out: Dict[str, Any] = {"story": pick_evidence.story(fixture, figures), "evidence": None, "picks": {}}
    league = fixture.get("league")
    if league not in pick_evidence.DOMESTIC or not team_ids or None in team_ids:
        return out
    options = [o for m in block.get("markets") or [] for o in m.get("options") or []]
    for index, pick in enumerate(block.get("most_likely") or []):
        found = pick_evidence_v2(pick, fixture, history=history, team_ids=team_ids, options=options, chances=chances,
                                 chances_since=chances_since, alpha=alpha)
        if found:
            out["picks"][index] = found
    if out["picks"]:
        out["evidence"] = {"version": VERSION, "since": _window(fixture)[1], "competition": league, "alpha": alpha}
    return out


def _window(fixture: Mapping[str, Any]) -> tuple:
    """(``before``, ``since``): the match's kickoff date and the start of its window."""
    before = str(fixture.get("kickoff") or "")[:10] or "9999-12-31"
    since = window_start(before) if before[:4].isdigit() and before != "9999-12-31" else "0000-01-01"
    return before, since


def pick_evidence_v2(pick: Mapping[str, Any], fixture: Mapping[str, Any], *, history: Sequence[Mapping[str, Any]],
                     team_ids: Optional[tuple], options: Sequence[Mapping[str, Any]],
                     chances: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
                     chances_since: Optional[str] = None, alpha: float = ALPHA) -> Optional[dict]:
    """One bet's Priced like this (verdict, groups, combined reading), or None when fewer than two groups have their
    matches; what ``build_v2`` shows and what Most likely's check (D162) asks."""
    league = fixture.get("league")
    if league not in pick_evidence.DOMESTIC or not team_ids or None in team_ids:
        return None
    before, since = _window(fixture)
    names = (fixture.get("home_team"), fixture.get("away_team"))
    if pick.get("market") in new_markets.MARKETS:
        return _new_pick_evidence(pick, chances, league, team_ids, names, before, chances_since,
                                  alpha) if chances else None
    return _pick_evidence(pick, history, league, team_ids, names, before, since, options, alpha)
