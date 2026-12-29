"""Replay finished matches through the bet tracker (tracker D143, task 6).

Each match's stored events (``fixture_match_events``, saved since migration 0010) are fed to the real tracker minute by
minute, as API-Football's ``/fixtures`` answer would carry them, on a scratch tracker file. It prints the messages a
member following a standard set of legs would have received, and checks each leg's final grade against the home page
reel's grading (``home_wins.grade``) on the stored full-time score and corners.

Live corners are not stored, so the replay spreads each match's final corners evenly over the 90 minutes; the final
grade uses the stored figure. Cards have no stored reference on Spix's count, so the report shows the replay's count
beside the provider's yellow and red totals; the card handicap and team cards legs (21 Dec) are checked against the
price table's grading on the events' final count, which tests when the tracker settles them, not the count itself.

Reads ``platform.db`` once, inside ``data_access()``; refuses while the refresh runs. Writes nothing to it.

    python -m Scripts.ops.bet_tracker_replay --matches 20 [--leagues EPL LaLiga] [--out Research/<folder>]
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping

from Scripts.data_platform.services.bet_tracker import Tracker
from Scripts.data_platform.services.bet_tracker_rules import label
from Scripts.data_platform.services.bet_tracker_store import Store
from Scripts.data_platform.services.home_wins import grade as reel_grade
from Scripts.data_platform.services.market_results import from_events

LEGS = [("goals", "over", 2.5), ("goals", "under", 2.5), ("goals", "over", 2.25), ("corners", "over", 9.5),
        ("corners", "under", 10.25), ("btts", "yes", None), ("btts", "no", None), ("moneyline", "home", None),
        ("moneyline", "draw", None), ("spreads", "home", -0.75), ("spreads", "away", 0.25), ("cards", "over", 3.5),
        ("cards", "under", 4.5)]
# D158: one leg of every new market (cards is in LEGS), checked against the price table's grading
NEW_LEGS = [("double_chance", "home_draw", None), ("home_goals", "over", 1.5), ("away_goals", "under", 1.5),
            ("h1_goals", "over", 0.5), ("h2_goals", "under", 1.5), ("h1_moneyline", "draw", None),
            ("h2_moneyline", "home", None), ("home_corners", "over", 4.5), ("away_corners", "under", 5.5),
            ("corners_spreads", "home", -0.5), ("cards_spreads", "away", 0.5), ("home_cards", "over", 1.5),
            ("away_cards", "under", 1.5)]  # the owner's list of 21 Dec
REEL = {"hit": "won", "half_hit": "half_won", "push": "stake_back", "half_miss": "half_lost", "miss": "lost"}
DOMESTIC = ("EPL", "LaLiga", "SerieA", "Bundesliga", "Ligue1")


def load(matches: int, leagues: List[str]) -> List[Dict[str, Any]]:
    """The latest finished matches with stored events, their score, corners and provider cards."""
    from sqlalchemy import text

    from Scripts.data_platform.db import session_scope
    from Scripts.data_platform.services.refresh_coordination import data_access

    query = text(f"""
        SELECT f.id, f.api_football_id, f.kickoff_utc, f.home_goals, f.away_goals, h.name, a.name,
               h.api_football_id, a.api_football_id, c.code
        FROM fixtures f JOIN competitions c ON c.id = f.competition_id
        JOIN teams h ON h.id = f.home_team_id JOIN teams a ON a.id = f.away_team_id
        WHERE f.status = 'FT' AND c.code IN ({','.join(f"'{code}'" for code in leagues)})
          AND EXISTS (SELECT 1 FROM fixture_match_events e WHERE e.fixture_id = f.id)
        ORDER BY f.kickoff_utc DESC LIMIT :n""")
    found = []
    with data_access():
        with session_scope() as session:
            for row in session.execute(query, {"n": matches}).all():
                events = [item[0] for item in session.execute(
                    text("SELECT raw_json FROM fixture_match_events WHERE fixture_id = :f ORDER BY event_index"),
                    {"f": row[0]}).all()]
                stats = {bool(item[0]): item[1:] for item in session.execute(
                    text("SELECT is_home, corners, yellow_cards, red_cards FROM fixture_team_stats "
                         "WHERE fixture_id = :f"), {"f": row[0]}).all()}
                found.append({"event_id": str(row[1]), "kickoff": row[2], "goals": (row[3], row[4]),
                              "home": row[5], "away": row[6], "home_id": row[7], "away_id": row[8],
                              "league": row[9], "events": [e if isinstance(e, dict) else __import__("json").loads(e)
                                                          for e in events],
                              "corners": (stats.get(True, (None,))[0], stats.get(False, (None,))[0]),
                              "provider_cards": tuple((stats.get(side) or (None, None, None))[1:] for side in (True, False))})
    return found


def _kickoff(value: Any) -> datetime:
    moment = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace(" ", "T"))
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment


def _score_at(match: Mapping[str, Any], minute: int, *, own_goal_for_event_team: bool) -> tuple:
    home = away = 0
    for event in match["events"]:
        if event.get("type") != "Goal" or event.get("detail") == "Missed Penalty":
            continue
        if (event.get("time") or {}).get("elapsed", 999) > minute:
            continue
        team = (event.get("team") or {}).get("id")
        scorer_home = team == match["home_id"]
        if event.get("detail") == "Own Goal" and not own_goal_for_event_team:
            scorer_home = not scorer_home
        home, away = (home + 1, away) if scorer_home else (home, away + 1)
    return home, away


def _row(match: Mapping[str, Any], minute: int, status: str, own_goal_for_event_team: bool) -> Dict[str, Any]:
    goals = _score_at(match, minute, own_goal_for_event_team=own_goal_for_event_team)
    corners = [None if c is None else (c if status == "FT" else c * minute // 90) for c in match["corners"]]
    statistics = [] if None in corners else [
        {"team": {"id": match["home_id"]}, "statistics": [{"type": "Corner Kicks", "value": corners[0]}]},
        {"team": {"id": match["away_id"]}, "statistics": [{"type": "Corner Kicks", "value": corners[1]}]}]
    if status == "FT":  # the stored card totals are the final ones: they tell a player's card from a coach's
        for side, (yellow, red) in zip(statistics, match["provider_cards"]):
            side["statistics"] += [{"type": "Yellow Cards", "value": yellow}, {"type": "Red Cards", "value": red}]
    return {"fixture": {"id": int(match["event_id"]), "date": _kickoff(match["kickoff"]).isoformat(),
                        "status": {"short": status, "elapsed": minute}},
            "teams": {"home": {"id": match["home_id"], "name": match["home"]},
                      "away": {"id": match["away_id"], "name": match["away"]}},
            "goals": {"home": goals[0], "away": goals[1]},
            "score": {"fulltime": {"home": goals[0] if status == "FT" else None,
                                   "away": goals[1] if status == "FT" else None},
                      "halftime": dict(zip(("home", "away"), _score_at(match, 45, own_goal_for_event_team=own_goal_for_event_team)
                                           if status != "1H" else (None, None)))},
            "events": [e for e in match["events"] if (e.get("time") or {}).get("elapsed", 999) <= minute],
            "statistics": statistics}


def own_goal_rule(matches: List[Mapping[str, Any]]) -> bool:
    """Whether an own goal's ``team`` is the team it counts for, decided by which reading matches the stored scores."""
    agree = {rule: sum(_score_at(m, 200, own_goal_for_event_team=rule) == tuple(m["goals"]) for m in matches)
             for rule in (True, False)}
    return agree[True] >= agree[False]


def replay(match: Mapping[str, Any], *, own_goal_for_event_team: bool, folder: Path) -> Dict[str, Any]:
    store = Store(folder / f"{match['event_id']}.db")
    store.set_settings("replay", mode="every")
    kickoff = _kickoff(match["kickoff"])
    legs = [{"event_id": match["event_id"], "league": match["league"], "home_team": match["home"],
             "away_team": match["away"], "kickoff": kickoff.isoformat(), "market": market, "side": side, "line": line,
             "label": label({"market": market, "side": side, "line": line}, match["home"], match["away"])}
            for market, side, line in LEGS + NEW_LEGS]
    bet_id = store.add_bet("replay", f"{match['home']} v {match['away']}", legs, now=kickoff - timedelta(hours=1))
    current: Dict[str, Any] = {}
    tracker = Tracker(store, fetch=lambda ids: [current["row"]], alert=lambda message: None, cap=10_000)
    for minute in range(0, 91):
        current["row"] = _row(match, minute, "1H" if minute <= 45 else "2H", own_goal_for_event_team)
        tracker.cycle(kickoff + timedelta(minutes=minute + (15 if minute > 45 else 0)))
    for extra in range(3):
        current["row"] = _row(match, 90, "FT", own_goal_for_event_team)
        tracker.cycle(kickoff + timedelta(minutes=110 + extra))
    bet = store.get_bet("replay", bet_id)
    sent = [m for m in store.pending_messages(10_000) if not m["live"]]
    store.close()
    facts = {"status": "FT", "home_goals": match["goals"][0], "away_goals": match["goals"][1],
             "corners_home": match["corners"][0], "corners_away": match["corners"][1],
             "ht": _score_at(match, 45, own_goal_for_event_team=own_goal_for_event_team),
             "cards": from_events(match["events"], home=match["home_id"], away=match["away_id"],
                                  home_goals=match["goals"][0], away_goals=match["goals"][1],
                                  bookings={"booked": dict(zip((match["home_id"], match["away_id"]),
                                                               match["provider_cards"]))}).get("cards")}
    new = {market for market, _, _ in NEW_LEGS}
    checks = []
    for leg in bet["legs"]:
        expected = reel_grade(leg, facts) if leg["market"] != "cards" else None
        checks.append({"label": leg["label"], "state": leg["state"], "count": leg["count"],
                       "reel": REEL.get(expected) if expected else None, "new_market": leg["market"] in new,
                       "agrees": None if expected is None else REEL[expected] == leg["state"]})
    return {"match": match, "bet": bet, "messages": sent, "checks": checks}


def report(results: List[Mapping[str, Any]], own_goal_for_event_team: bool) -> str:
    graded = [c for r in results for c in r["checks"] if c["agrees"] is not None]
    agree = sum(c["agrees"] for c in graded)
    lines = ["# Bet tracker replay (D143)", "",
             f"{len(results)} finished matches, {len(LEGS) + len(NEW_LEGS)} legs each. Final grades agree with the reel's grading on "
             f"{agree} of {len(graded)} legs (cards have no stored reference).",
             f"Own goals: the event's team is {'the team it counts for' if own_goal_for_event_team else 'the team that conceded'}"
             " (the reading that matches the stored scores).", ""]
    for r in results:
        m = r["match"]
        provider = m["provider_cards"]
        lines += [f"## {m['home']} v {m['away']} ({m['league']}, {str(m['kickoff'])[:10]}) "
                  f"{m['goals'][0]}–{m['goals'][1]}, corners {m['corners'][0]}–{m['corners'][1]}",
                  f"Provider cards (yellow, red): {provider[0]} v {provider[1]}", ""]
        for c in r["checks"]:
            mark = "" if c["agrees"] is None else (" ✓" if c["agrees"] else f" ✗ reel says {c['reel']}")
            lines.append(f"- {c['label']}: {c['state']} ({c['count']}){mark}")
        lines += ["", "Messages (every update):", ""]
        for message in r["messages"]:
            lines.append("    " + message["text"].replace("\n", "\n    "))
            lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--matches", type=int, default=20)
    parser.add_argument("--leagues", nargs="+", default=list(DOMESTIC))
    parser.add_argument("--out", type=Path, help="A folder for report.md; default: print")
    args = parser.parse_args(argv)
    from Scripts.data_platform.services.refresh_coordination import RefreshBusy
    try:
        matches = load(args.matches, args.leagues)
    except RefreshBusy:
        print("The daily refresh is writing; try again when it ends.")
        return 1
    rule = own_goal_rule(matches)
    with tempfile.TemporaryDirectory(prefix="bet-tracker-replay-") as folder:
        results = [replay(m, own_goal_for_event_team=rule, folder=Path(folder)) for m in matches]
    text = report(results, rule)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.md").write_text(text)
    graded = [c for r in results for c in r["checks"] if c["agrees"] is not None]
    print(f"{len(results)} matches; final grades agree on {sum(c['agrees'] for c in graded)} of {len(graded)} legs.")
    if not args.out:
        print(text)
    return 0 if all(c["agrees"] for c in graded) else 1


if __name__ == "__main__":
    sys.exit(main())
