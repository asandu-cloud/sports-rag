"""The Fixtures tab's rows (tracker D144): one entry per match from the stored schedule, the live poller's answer, the
read's state, the prices before kickoff and Spix's graded picks. Pure functions; the route does the reading.

A stored final status wins: the morning refresh's row is the record. Until then the poller's answer (``live_feed``)
gives the minute, the score, red cards and whether the elevens are named.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Mapping, Optional

VERSION = "fixtures-tab.v1"
FINAL = frozenset({"FT", "AET", "PEN", "PST", "CANC", "ABD", "AWD", "WO"})
NOT_STARTED = frozenset({"NS", "TBD", ""})
RED = frozenset({"Red Card", "Second Yellow card"})
LIVE_KEYS = ("event_id", "status", "elapsed", "extra", "goals", "red_cards", "lineups_confirmed")


def is_live(status: Optional[str]) -> bool:
    return str(status or "").upper() not in FINAL | NOT_STARTED


def red_cards_from_events(events: Iterable[Mapping[str, Any]], home_id: Any, away_id: Any) -> Dict[str, int]:
    count = {"home": 0, "away": 0}
    for event in events or []:
        if (event or {}).get("type") != "Card" or event.get("detail") not in RED:
            continue
        team = (event.get("team") or {}).get("id")
        if team == home_id:
            count["home"] += 1
        elif team == away_id:
            count["away"] += 1
    return count


def statistic(answer: Mapping[str, Any], team_id: Any, name: str) -> Any:
    for side in answer.get("statistics") or []:
        if ((side or {}).get("team") or {}).get("id") == team_id:
            for item in side.get("statistics") or []:
                if item.get("type") == name:
                    return item.get("value")
    return None


def answer_half_time_and_cards(answer: Mapping[str, Any], home_id: Any, away_id: Any) -> Dict[str, Any]:
    """The half-time score and the cards from the poller's answer, for the picks that grade on them; the half-time
    score as API-Football gives it, else from the goals."""
    from .bet_tracker_rules import answer_bookings
    from .market_results import half_time_and_cards

    goals = answer.get("goals") or {}
    found = half_time_and_cards(answer.get("events"), home=home_id, away=away_id, home_goals=goals.get("home"),
                                away_goals=goals.get("away"), bookings=answer_bookings(answer))
    half = (answer.get("score") or {}).get("halftime") or {}
    if None not in (half.get("home"), half.get("away")):
        found["ht"] = (half["home"], half["away"])
    return found


def live_fields(stored: Mapping[str, Any], answer: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Status, minute, score, red cards and line-ups: the poller's answer unless the stored row is already final."""
    stored_status = str(stored.get("status") or "NS").upper()
    fields = {"status": stored_status, "elapsed": stored.get("elapsed"), "extra": None,
              "goals": {"home": stored.get("home_goals"), "away": stored.get("away_goals")},
              "red_cards": stored.get("red_cards") or {"home": None, "away": None},
              "lineups_confirmed": None, "corners": stored.get("corners") or {"home": None, "away": None},
              "ht": stored.get("ht"), "cards": stored.get("cards")}
    if not answer:
        return fields
    fields["lineups_confirmed"] = bool(answer.get("lineups_confirmed"))
    if stored_status in FINAL:
        return fields
    status = ((answer.get("fixture") or {}).get("status")) or {}
    teams = answer.get("teams") or {}
    home_id, away_id = (teams.get("home") or {}).get("id"), (teams.get("away") or {}).get("id")
    goals = answer.get("goals") or {}
    fields.update({"status": str(status.get("short") or stored_status).upper(), "elapsed": status.get("elapsed"),
                   "extra": status.get("extra"), "goals": {"home": goals.get("home"), "away": goals.get("away")},
                   "red_cards": red_cards_from_events(answer.get("events"), home_id, away_id),
                   "corners": {"home": statistic(answer, home_id, "Corner Kicks"),
                               "away": statistic(answer, away_id, "Corner Kicks")},
                   **answer_half_time_and_cards(answer, home_id, away_id)})
    return fields


def read_state(kickoff: datetime, now: datetime, *, current: bool, shown_at_kickoff: bool,
               outlook_hours: int) -> Dict[str, Any]:
    """``out`` while the board shows a read (or showed one at kickoff), ``waiting`` with when it can first come out,
    ``none`` for a started match that had no read."""
    if now >= kickoff:
        return {"status": "out" if shown_at_kickoff else "none", "opens_at": None}
    if current:
        return {"status": "out", "opens_at": None}
    opens = kickoff - timedelta(hours=outlook_hours)
    return {"status": "waiting", "opens_at": opens.isoformat() if opens > now else None}


def tally(results: List[Optional[str]]) -> Optional[Dict[str, int]]:
    """Picks won, half won and shown, once every pick is graded (the reel's grades)."""
    if not results or any(result is None for result in results):
        return None
    return {"won": results.count("hit"), "half": results.count("half_hit"), "total": len(results)}


def entry(stored: Mapping[str, Any], live: Mapping[str, Any], *, read: Mapping[str, Any],
          prices: Optional[Mapping[str, Any]], picks: Optional[Mapping[str, int]]) -> Dict[str, Any]:
    side = lambda which: {"name": stored.get(f"{which}_team"), "team_id": stored.get(f"{which}_team_id"),  # noqa: E731
                          "logo": stored.get(f"{which}_logo")}
    return {"event_id": str(stored["event_id"]), "league": stored.get("league"), "kickoff": stored.get("kickoff"),
            "home": side("home"), "away": side("away"),
            **{key: live[key] for key in ("status", "elapsed", "extra", "goals", "red_cards", "lineups_confirmed")},
            "read": dict(read), "prices": {"result": dict(prices) if prices else None}, "picks": picks}


def live_only(item: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: item.get(key) for key in LIVE_KEYS}


def stored_day(target_date, leagues, *, session_factory=None) -> List[Dict[str, Any]]:
    """The day's stored matches in ``leagues`` (UTC date) with score, minute, red cards and corners, and for a finished
    one the half-time score and the cards its picks grade on. The caller holds the refresh gate."""
    from datetime import time, timezone

    from sqlalchemy import select
    from sqlalchemy.orm import aliased

    from ..db import session_scope
    from ..models import Competition, Fixture, FixtureTeamStats, Team
    from .market_results import stored_half_time_and_cards

    start = datetime.combine(target_date, time.min, tzinfo=timezone.utc)
    home, away = aliased(Team), aliased(Team)
    statement = (select(Fixture.id, Fixture.api_football_id, Competition.code, Fixture.kickoff_utc, Fixture.status,
                        Fixture.elapsed, Fixture.home_goals, Fixture.away_goals, home.name, away.name, home.logo_url,
                        away.logo_url)
                 .join(Competition, Competition.id == Fixture.competition_id)
                 .join(home, home.id == Fixture.home_team_id).join(away, away.id == Fixture.away_team_id)
                 .where(Competition.code.in_(list(leagues)), Fixture.kickoff_utc >= start,
                        Fixture.kickoff_utc < start + timedelta(days=1))
                 .order_by(Fixture.kickoff_utc, Competition.code, Fixture.api_football_id))
    rows: Dict[int, Dict[str, Any]] = {}
    with (session_factory or session_scope)() as session:
        for (internal, event_id, league, kickoff, status, elapsed, home_goals, away_goals, home_name, away_name,
             home_logo, away_logo) in session.execute(statement).all():
            kickoff = kickoff.replace(tzinfo=timezone.utc) if kickoff.tzinfo is None else kickoff.astimezone(timezone.utc)
            rows[internal] = {"event_id": str(event_id), "league": league, "kickoff": kickoff.isoformat(),
                              "status": status, "elapsed": elapsed, "home_goals": home_goals, "away_goals": away_goals,
                              "home_team": home_name, "away_team": away_name, "home_logo": home_logo,
                              "away_logo": away_logo, "red_cards": {"home": None, "away": None},
                              "corners": {"home": None, "away": None}}
        if rows:
            for internal, is_home, red, corners in session.execute(
                    select(FixtureTeamStats.fixture_id, FixtureTeamStats.is_home, FixtureTeamStats.red_cards,
                           FixtureTeamStats.corners).where(FixtureTeamStats.fixture_id.in_(list(rows)))):
                side = "home" if is_home else "away"
                rows[internal]["red_cards"][side], rows[internal]["corners"][side] = red, corners
            finished = [internal for internal, row in rows.items() if str(row["status"] or "").upper() == "FT"]
            for internal, facts in stored_half_time_and_cards(session, finished).items():
                rows[internal].update(facts)
    return list(rows.values())


EVENT_TYPES = {("Goal", "Normal Goal"): "goal", ("Goal", "Own Goal"): "own_goal", ("Goal", "Penalty"): "penalty",
               ("Goal", "Missed Penalty"): "missed_penalty",
               ("Card", "Yellow Card"): "yellow", ("Card", "Red Card"): "red",
               ("Card", "Second Yellow card"): "second_yellow"}
ANSWER_STATS = {"possession": "Ball Possession", "xg": "expected_goals", "shots": "Total Shots",
                "shots_on": "Shots on Goal", "shots_inside_box": "Shots insidebox", "corners": "Corner Kicks",
                "fouls": "Fouls", "yellow": "Yellow Cards", "red": "Red Cards", "offsides": "Offsides",
                "saves": "Goalkeeper Saves"}
STORED_STATS = {"possession": "possession", "xg": "expected_goals", "shots": "shots_total", "shots_on": "shots_on",
                "shots_inside_box": "shots_inside_box", "corners": "corners", "fouls": "fouls_committed",
                "yellow": "yellow_cards", "red": "red_cards", "offsides": "offsides", "saves": "goalkeeper_saves"}


def event_items(events: Iterable[Mapping[str, Any]], home_id: Any, away_id: Any) -> List[Dict[str, Any]]:
    """Goals and cards in time order. An own goal's side is the team it counts for, as API-Football files it (11 of
    11 stored matches with own goals agree, 3 Dec)."""
    items = []
    for event in events or []:
        kind = EVENT_TYPES.get(((event or {}).get("type"), event.get("detail")))
        team = (event.get("team") or {}).get("id")
        if kind is None or team not in (home_id, away_id):
            continue
        time = event.get("time") or {}
        items.append({"minute": time.get("elapsed"), "extra": time.get("extra"), "type": kind,
                      "side": "h" if team == home_id else "a", "player": (event.get("player") or {}).get("name")})
    return sorted(items, key=lambda item: ((item["minute"] or 0), (item["extra"] or 0)))


def _number(value: Any) -> Any:
    if isinstance(value, str):
        value = value.strip().rstrip("%")
        try:
            number = float(value)
        except ValueError:
            return None
        return int(number) if number.is_integer() else number
    return value


def stats_from_answer(answer: Mapping[str, Any], home_id: Any, away_id: Any) -> Optional[Dict[str, Dict[str, Any]]]:
    if not answer.get("statistics"):
        return None
    out = {side: {key: _number(statistic(answer, team, name)) for key, name in ANSWER_STATS.items()}
           for side, team in (("home", home_id), ("away", away_id))}
    for values in out.values():
        if isinstance(values["possession"], (int, float)):
            values["possession"] = round(values["possession"] / 100, 2)  # "61%" is a share of 0.61
    return out


def stats_from_rows(rows: Mapping[str, Mapping[str, Any]]) -> Optional[Dict[str, Dict[str, Any]]]:
    """The stored team statistics, possession as a share (0–1) like the poller's."""
    if not rows:
        return None
    out = {}
    for side in ("home", "away"):
        row = rows.get(side) or {}
        values = {key: row.get(column) for key, column in STORED_STATS.items()}
        if values["possession"] is not None:
            values["possession"] = round(float(values["possession"]), 2)
        if values["xg"] is not None:
            values["xg"] = round(float(values["xg"]), 2)
        out[side] = values
    return out


def pick_items(picks: Iterable[Mapping[str, Any]], facts: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Most likely as shown, each with its verdict and, once the match is over, the reel's grade."""
    from .home_wins import grade
    return [{"label": pick.get("label"), "market": pick.get("market"), "side": pick.get("side"),
             "line": pick.get("line"), "chance": pick.get("chance"),
             "price_shown": pick.get("typical_price"), "verdict": (pick.get("evidence") or {}).get("verdict"),
             "result": grade(pick, facts) if facts else None} for pick in picks]


def stored_match(event_id: str, *, session_factory=None) -> Optional[Dict[str, Any]]:
    """One stored match's kickoff, status, both teams' API-Football ids, its events, whose bookings count and its team
    statistics. The caller holds the refresh gate."""
    from sqlalchemy import select
    from sqlalchemy.orm import aliased

    from ..db import session_scope
    from ..models import Fixture, FixtureEvent, FixtureTeamStats, Team
    from .market_results import stored_bookings

    home, away = aliased(Team), aliased(Team)
    with (session_factory or session_scope)() as session:
        found = session.execute(
            select(Fixture.id, Fixture.kickoff_utc, Fixture.status, home.api_football_id, away.api_football_id)
            .join(home, home.id == Fixture.home_team_id).join(away, away.id == Fixture.away_team_id)
            .where(Fixture.api_football_id == int(event_id))).first()
        if found is None:
            return None
        internal, kickoff, status, home_id, away_id = found
        events = [raw for (raw,) in session.execute(select(FixtureEvent.raw_json)
                                                    .where(FixtureEvent.fixture_id == internal)
                                                    .order_by(FixtureEvent.event_index))]
        stats = {}
        for row in session.execute(select(FixtureTeamStats).where(FixtureTeamStats.fixture_id == internal)).scalars():
            stats["home" if row.is_home else "away"] = {column: getattr(row, column)
                                                        for column in STORED_STATS.values()}
        bookings = stored_bookings(session, [internal])[internal]
    from datetime import timezone
    kickoff = kickoff.replace(tzinfo=timezone.utc) if kickoff.tzinfo is None else kickoff.astimezone(timezone.utc)
    return {"kickoff": kickoff.isoformat(), "status": status, "home_id": home_id, "away_id": away_id,
            "events": [raw if isinstance(raw, dict) else __import__("json").loads(raw) for raw in events],
            "stats": stats, "bookings": bookings}


def read_summary(block: Mapping[str, Any]) -> Dict[str, Any]:
    """The panel's part of the research view's read block (``research_match.read_block``)."""
    return {key: block.get(key) for key in ("status", "read_at", "result", "goals", "btts_yes", "corners_expected",
                                            "cards_expected")}
