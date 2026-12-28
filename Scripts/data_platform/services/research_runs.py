"""What players and teams with a match in the next 7 days did in their last 10 (tracker D167, the main page's "Most
often lately").

A run counts how many of the last 10 matches this season, in every competition stored, reached a line. Matches follow
the profiles' rules (finished, comparable rounds, normalised counts), so a run agrees with the profile page it opens.
Descriptive only: nothing here is predicted or priced.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..research_stats import normalize_research_row
from .research_profiles import add_known, iso, starter
from .research_upcoming import kickoff_utc

LAST, ROWS = 10, 6
MIN_STARTS = 8  # a regular starter started this many of his last 10
ACTIVE_DAYS = 10  # and has played this recently, or in his club's latest match when the club itself had a break
OVER_2_5 = 3  # match goals

# key: (line, a normalised row's number)
PLAYER_RUNS = {
    "on_target": (1, lambda r: r.get("shots_on")),
    "shots": (3, lambda r: r.get("shots_total")),
    "goals": (1, lambda r: r.get("goals")),
    "fouls": (2, lambda r: r.get("fouls_committed")),
    "booked": (1, lambda r: add_known(r.get("yellow_cards"), r.get("red_cards"))),
}
TEAM_RUNS = {
    "over_2_5": (OVER_2_5, lambda r: add_known(r["result_goals_for"], r["result_goals_against"])),
    "corners": (5, lambda r: r.get("corners")),
    "cards": (2, lambda r: add_known(r.get("yellow_cards"), r.get("red_cards"))),
    "scored": (1, lambda r: r["result_goals_for"]),
}


def hits(values: Iterable[int], line: int) -> int:
    return sum(v >= line for v in values)


def next_matches(fixtures: Sequence[Mapping[str, Any]]) -> Dict[int, dict]:
    """``{team id: its first match}`` from ``ResearchRepository.scheduled`` rows in kickoff order."""
    out: Dict[int, dict] = {}
    for f in fixtures:
        for side, other in (("home", "away"), ("away", "home")):
            out.setdefault(f[f"{side}_team_id"], {
                "event_id": str(f["api_football_id"]), "kickoff": iso(kickoff_utc(f)), "opponent": f[f"{other}_name"],
                "venue": side, "team": f[f"{side}_name"], "logo_url": f[f"{side}_logo_url"]})
    return out


def most_played_scope(rows: Sequence[Mapping[str, Any]], year: int) -> str:
    """The profile a row opens: the competition with most of the season's matches."""
    counts = Counter(r["competition"] for r in rows)
    return f"{min(counts, key=lambda code: (-counts[code], code))}-{year}"


def active_since(matches: Sequence[Mapping[str, Any]], teams, now: datetime) -> Dict[int, datetime]:
    """How recently each club's players must have played: the last ``ACTIVE_DAYS``, or since the club's latest match
    after a break. ``matches``: ``club_matches``; a club without one is left out."""
    latest: Dict[int, datetime] = {}
    for m in matches:
        for team in {m["home_team_id"], m["away_team_id"]} & set(teams):
            latest[team] = max(latest.get(team, kickoff_utc(m)), kickoff_utc(m))
    return {team: min(now - timedelta(days=ACTIVE_DAYS), played) for team, played in latest.items()}


def player_pool(rows, since: Mapping[int, datetime], upcoming: Mapping[int, dict], *, year: int, photo) -> List[dict]:
    """The regular starters of the clubs in ``upcoming``, each with his last 10 normalised rows, oldest first.
    ``rows``: ``season_player_rows``; ``since``: ``active_since`` of each club."""
    by_player = defaultdict(list)
    for row in rows:
        by_player[row["player_id"]].append(row)
    pool = []
    for player_id, own in by_player.items():
        last, club = own[-LAST:], own[-1]["team_id"]
        if club not in since or kickoff_utc(own[-1]) < since[club]:
            continue
        if len(last) < LAST or sum(starter(r)[0] for r in last) < MIN_STARTS:
            continue
        pool.append({"id": player_id, "name": own[-1]["name"], "image_url": photo(own[-1]["api_football_id"]),
                     "scope": most_played_scope(own, year), "team_id": club, "team": upcoming[club]["team"],
                     "rows": [normalize_research_row("player", r) for r in last]})
    return pool


def team_pool(rows, upcoming: Mapping[int, dict], *, year: int) -> List[dict]:
    """The clubs in ``upcoming``, each with up to its last 10 normalised rows, oldest first."""
    by_team = defaultdict(list)
    for row in rows:
        by_team[row["team_id"]].append(row)
    return [{"id": team_id, "name": upcoming[team_id]["team"], "image_url": upcoming[team_id]["logo_url"],
             "scope": most_played_scope(own, year), "team_id": team_id,
             "rows": [normalize_research_row("team", r) for r in own[-LAST:]]}
            for team_id, own in by_team.items() if team_id in upcoming]


def ranked(pool: Sequence[Mapping[str, Any]], line: int, number) -> List[dict]:
    """The pool by hits, then hits in the last 5, then the total. A subject with fewer than 10 matches, an unknown
    number among them or no hit at all is left out."""
    out = []
    for subject in pool:
        values = [number(r) for r in subject["rows"]]
        if len(values) < LAST or any(v is None for v in values) or not hits(values, line):
            continue
        out.append({"subject": subject, "values": values, "hits": hits(values, line)})
    out.sort(key=lambda e: (-e["hits"], -hits(e["values"][-5:], line), -sum(e["values"]), e["subject"]["name"],
                            e["subject"]["id"]))
    return out


def runs(pool, checks, upcoming: Mapping[int, dict]) -> Dict[str, List[dict]]:
    out = {}
    for key, (line, number) in checks.items():
        out[key] = [{**{k: e["subject"][k] for k in ("id", "name", "image_url", "scope", "team") if k in e["subject"]},
                     "hits": e["hits"], "of": LAST, "line": line, "values": e["values"],
                     "next": {k: upcoming[e["subject"]["team_id"]][k]
                              for k in ("event_id", "kickoff", "opponent", "venue")}}
                    for e in ranked(pool, line, number)[:ROWS]]
    return out


def on_target_by_team(pool) -> Dict[int, dict]:
    """Each club's regular starter with most of his last 10 matches with a shot on target."""
    out: Dict[int, dict] = {}
    for e in ranked(pool, *PLAYER_RUNS["on_target"]):
        s = e["subject"]
        out.setdefault(s["team_id"], {"player_id": s["id"], "name": s["name"], "photo_url": s["image_url"],
                                      "scope": s["scope"], "hits": e["hits"], "of": LAST})
    return out


def over_2_5(subject: Optional[Mapping[str, Any]]) -> Optional[dict]:
    """A club's matches with 3 or more goals in its last 10 with a known score, or in fewer early in a season."""
    line, number = TEAM_RUNS["over_2_5"]
    known = [v for v in map(number, subject["rows"]) if v is not None] if subject else []
    return {"hits": hits(known, line), "of": len(known)} if known else None
