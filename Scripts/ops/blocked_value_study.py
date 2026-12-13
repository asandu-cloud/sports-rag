"""Blocked Value picks against Pinnacle's true close (tracker D146, owner 5 Dec 2026).

Since 18 Nov every Value pick the selector chose failed the price check before publication (D142: OddsPapi
refuses pre-match history on the free plan), so nothing was published and the scorecard has nothing to measure.
This one-off study asks what the blocked picks would have been worth: each one's price against Pinnacle's last
pre-kickoff price with the margin removed, measured as the scorecard measures published picks
(``scorecard.record``: value = odds x Pinnacle's fair probability (power) - 1).

- **Which picks:** every pick a Match Read made from ``--since`` whose price check said ``not_confirmed``, once
  per match, market, side and line, as the last blocked read before kickoff quoted it. "Still chosen" marks a
  pick that was in the match's last read before kickoff; the others had dropped out by then (D99: 23 of 61
  published picks lost the 2% edge before kickoff).
- **Pinnacle's close:** ``true_close.true_close`` on OddsPapi's history of the finished match. Fixture ids come
  from the stored check where it found one, otherwise from weekly fixture lists (billable, capped by
  ``--max-lists`` and the account's quota minus ``--reserve``). Histories are free, one per match at OddsPapi's
  5 s cooldown, and cached, so a rerun asks only for what is missing. A 403 stops the run: the free plan no
  longer gives the history either.
- **Won or lost:** on the full-time score, as the home page's reel grades (``home_wins.grade``). Cards picks are
  not graded here; their settlement depends on the bookmaker's card rules.

Reads ``Index/platform.db`` inside ``data_access()`` only, and writes nothing to it. The report goes to ``--out``.

    python -m Scripts.ops.blocked_value_study --out Research/blocked-value-close-2026-12-05
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from Scripts.data_platform import read_json_codec
from Scripts.data_platform.reference_price import norm
from Scripts.data_platform.services.home_wins import grade
from Scripts.data_platform.services.true_close import SIDES, true_close
from Scripts.data_platform.settlement import utc_datetime

SINCE = "2026-11-18"
FINISHED = {"FT", "AET", "PEN"}
LATE = timedelta(hours=6)  # D99: 1 of 42 published over 6 hours before kickoff lasted, 9 of 19 later
WON, LOST = {"hit", "half_hit"}, {"miss", "half_miss"}


class Refused(RuntimeError):
    """OddsPapi refuses the history of finished matches too (403): nothing to measure on this plan."""


def _utc(value):
    """A stored time as UTC; the reads table keeps ``evaluated_at`` without a zone, in UTC."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return utc_datetime(value)


def _checked(read_json):
    """{key: result} of the read's picks that went through the price check; key = (market, side, line)."""
    data = read_json_codec.loads(read_json)
    out = {}
    for result in data.get("canonical_results") or ():
        check = (result.get("context") or {}).get("price_confirmation")
        quote = (result.get("decision") or {}).get("quote") or {}
        if check:
            out[((result.get("market") or {}).get("group"), norm(quote.get("side")), quote.get("line"))] = result
    return out


def blocked_picks(reads):
    """One row per blocked pick, from reads given as dicts with ``fixture``, ``league``, ``home``, ``away``,
    ``kickoff``, ``evaluated_at`` and ``read_json``. Reads at or after kickoff are left out."""
    last_read, picks = {}, {}
    for read in reads:
        kickoff, at = _utc(read["kickoff"]), _utc(read["evaluated_at"])
        if kickoff is None or at is None or at >= kickoff:
            continue
        fixture = str(read["fixture"])
        checked = _checked(read["read_json"])
        if fixture not in last_read or at > last_read[fixture][0]:
            last_read[fixture] = (at, set(checked))
        for key, result in checked.items():
            check = result["context"]["price_confirmation"]
            if check.get("status") != "not_confirmed":
                continue
            row = picks.get((fixture, *key))
            if row is None:
                row = picks[(fixture, *key)] = {"fixture": fixture, "league": read["league"], "home": read["home"],
                                                "away": read["away"], "market": key[0], "first_blocked_at": at,
                                                "last_blocked_at": None, "reads": 0, "oddspapi_fixture_id": None}
            row["reads"] += 1
            row["first_blocked_at"] = min(row["first_blocked_at"], at)
            row["oddspapi_fixture_id"] = row["oddspapi_fixture_id"] or check.get("oddspapi_fixture_id")
            if row["last_blocked_at"] is None or at >= row["last_blocked_at"]:
                decision, quote = result["decision"], result["decision"]["quote"]
                row.update(last_blocked_at=at, kickoff=kickoff, side=quote.get("side"), line=quote.get("line"),
                           bookmaker=quote.get("bookmaker"), odds=quote.get("odds"),
                           chance=decision.get("model_probability"), value_at_read=decision.get("expected_value"),
                           reason=check.get("reason"))
    rows = []
    for (fixture, *key), row in sorted(picks.items(), key=lambda item: (item[1]["kickoff"], str(item[0]))):
        row["still_chosen"] = tuple(key) in last_read[fixture][1]
        row["hours_before_kickoff"] = round((row["kickoff"] - row["last_blocked_at"]).total_seconds() / 3600, 2)
        rows.append(row)
    return rows


def as_prediction(pick, kickoff=None):
    """The pick in the published-prediction shape ``true_close`` and ``TrueCloseService.fixture_ids`` read."""
    kickoff = kickoff or pick["kickoff"]
    return {"fixture_id": pick["fixture"], "league": pick["league"], "home_team": pick["home"],
            "away_team": pick["away"], "kickoff": kickoff.isoformat(), "market": pick["market"],
            "tracking": {"selection": {"side": pick["side"], "line": pick["line"], "bookmaker": pick["bookmaker"]}}}


def outcome(pick, facts):
    """The reel's grade on the full-time score, or None (not finished, cards, or a side it cannot place)."""
    if not facts or pick["market"] == "cards":
        return None
    side = norm(pick["side"])
    if pick["market"] == "spreads":
        side = {norm(pick["home"]): "home", norm(pick["away"]): "away"}.get(side)
    return grade({"market": pick["market"], "side": side, "line": pick["line"]}, facts)


def profit(result, odds):
    """Units won or lost at one unit staked; a half win is a win on half the stake."""
    return {"hit": odds - 1, "half_hit": (odds - 1) / 2, "push": 0.0, "half_miss": -0.5, "miss": -1.0}.get(result)


def measure(picks, facts, client, index, *, fixture_ids=None):
    """Each pick with Pinnacle's close: ``close`` (the ``true_close`` record or the reason it has none),
    ``fair_close`` and ``value_at_close``, plus ``outcome`` and ``profit``. ``fixture_ids`` maps our fixture
    ids to OddsPapi's for picks whose stored check had none (``None``: no lists are asked for)."""
    from Scripts.data_platform import oddspapi

    by_fixture = defaultdict(list)
    for pick in picks:
        by_fixture[pick["fixture"]].append(pick)
    stored = {f: next((p["oddspapi_fixture_id"] for p in ps if p["oddspapi_fixture_id"]), None)
              for f, ps in by_fixture.items()}
    unknown = [as_prediction(ps[0], _kickoff(ps[0], facts)) for f, ps in by_fixture.items()
               if not stored[f] and _finished(facts.get(f)) and ps[0]["market"] in (*SIDES, "spreads")]
    listed, failed = fixture_ids(unknown) if fixture_ids and unknown else ({}, set())
    out = []
    for fixture, group in sorted(by_fixture.items(), key=lambda item: (item[1][0]["kickoff"], item[0])):
        match = facts.get(fixture)
        kickoff, odds_id = _kickoff(group[0], facts), stored[fixture] or listed.get(fixture)
        bodies, reason = None, None
        if not _finished(match):
            reason = "not_played"
        elif odds_id is None:
            reason = "fixture_list_error" if fixture in failed else "fixture_not_matched"
        else:
            try:
                bodies = oddspapi.histories(client, odds_id, {"pinnacle"}, missing_ok=True)
            except oddspapi.OddsPapiError as exc:
                if exc.status == 403:
                    raise Refused(f"history of {odds_id} refused ({exc.code})") from None
                reason = f"history_error:{exc.code or exc.status}"
        for pick in group:
            row = {**pick, "kickoff": kickoff, "oddspapi_fixture_id": odds_id, "close": {"status": "unavailable"},
                   "fair_close": None, "value_at_close": None, "fair_at_read": None, "value_at_read_pinnacle": None,
                   "move": None}
            if bodies is not None and pick["market"] in (*SIDES, "spreads"):
                row["close"] = true_close(as_prediction(pick, kickoff), bodies, index, kickoff)
                fair = (row["close"].get("consensus") or {}).get("fair_probability_power")
                if fair and pick["odds"]:
                    row.update(fair_close=fair, value_at_close=pick["odds"] * fair - 1)
                # Pinnacle's real price when the read chose the pick, from the same history: how far the market
                # moved toward the pick by kickoff, and whether the value was there against Pinnacle at the read.
                then = true_close(as_prediction(pick, kickoff), bodies, index, pick["last_blocked_at"])
                fair_then = (then.get("consensus") or {}).get("fair_probability_power")
                if fair and fair_then and pick["odds"]:
                    row.update(fair_at_read=fair_then, value_at_read_pinnacle=pick["odds"] * fair_then - 1,
                               move=fair - fair_then)
            elif bodies is None:
                row["close"]["reason"] = reason
            else:
                row["close"]["reason"] = "market_not_measured"
            row["outcome"] = outcome(pick, match) if _finished(match) else None
            row["profit"] = profit(row["outcome"], pick["odds"]) if row["outcome"] and pick["odds"] else None
            out.append(row)
    return out


def _finished(match):
    return bool(match) and match.get("status") in FINISHED


def _kickoff(pick, facts):
    """The match's kickoff as the fixtures table has it (a match can be moved after the read), else the read's."""
    return _utc((facts.get(pick["fixture"]) or {}).get("kickoff")) or pick["kickoff"]


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def interval(rows, field="value_at_close", resamples=2000, seed=0):
    """95% interval of the mean, resampling whole matches (picks on one match move together), or None."""
    clusters = defaultdict(list)
    for row in rows:
        if row[field] is not None:
            clusters[row["fixture"]].append(row[field])
    groups = list(clusters.values())
    if len(groups) < 2:
        return None
    rng, means = random.Random(seed), []
    for _ in range(resamples):
        sample = [v for g in rng.choices(groups, k=len(groups)) for v in g]
        means.append(sum(sample) / len(sample))
    means.sort()
    return [means[int(0.025 * (resamples - 1))], means[int(0.975 * (resamples - 1))]]


def slice_of(rows):
    """The measures for one group of picks."""
    measured = [r for r in rows if r["value_at_close"] is not None]
    graded = [r for r in rows if r["profit"] is not None]
    staked = [r for r in graded if r["outcome"] != "push"]
    return {"picks": len(rows), "matches": len({r["fixture"] for r in rows}), "measured": len(measured),
            "value_at_close": _mean(r["value_at_close"] for r in measured), "interval": interval(measured),
            "beat_close": sum(r["value_at_close"] > 0 for r in measured),
            "chance_said": _mean(r["chance"] for r in measured), "fair_close": _mean(r["fair_close"] for r in measured),
            "value_at_read": _mean(r["value_at_read"] for r in measured),
            "value_at_read_pinnacle": _mean(r["value_at_read_pinnacle"] for r in measured),
            "move": _mean(r["move"] for r in measured), "move_interval": interval(measured, field="move"),
            "toward": sum(r["move"] is not None and r["move"] > 0.005 for r in measured),
            "away": sum(r["move"] is not None and r["move"] < -0.005 for r in measured),
            "moved_measured": sum(r["move"] is not None for r in measured),
            "graded": len(graded), "won": sum(r["outcome"] in WON for r in graded),
            "lost": sum(r["outcome"] in LOST for r in graded), "void": len(graded) - len(staked),
            "profit": round(sum(r["profit"] for r in graded), 2) if graded else None,
            "roi": sum(r["profit"] for r in graded) / len(staked) if staked else None}


def summary(rows):
    """The whole study: every pick, split by what would have been on the site and by when it was chosen."""
    def by(key):
        groups = defaultdict(list)
        for row in rows:
            groups[key(row)].append(row)
        return {name: slice_of(group) for name, group in sorted(groups.items(), key=lambda kv: -len(kv[1]))}

    missing = defaultdict(int)
    for row in rows:
        if row["value_at_close"] is None:
            missing[row["close"].get("reason") or "line_not_in_history"] += 1
    return {"all": slice_of(rows),
            "still_chosen": by(lambda r: "still chosen at the last read" if r["still_chosen"] else "dropped before kickoff"),
            "timing": by(lambda r: "under 6 hours before kickoff" if r["kickoff"] - r["last_blocked_at"] < LATE
                         else "6 hours or more before kickoff"),
            "bookmaker": by(lambda r: r["bookmaker"] or "unknown"), "market": by(lambda r: r["market"]),
            "reason": by(lambda r: r["reason"] or "unknown"), "not_measured": dict(missing)}


def _pct(value):
    return "–" if value is None else f"{value * 100:+.1f}%"


def _share(value):
    return "–" if value is None else f"{value * 100:.1f}%"


def _row(name, s):
    iv = s["interval"]
    record = f"{s['won']}–{s['lost']}" + (f" ({s['void']} void)" if s["void"] else "")
    return (f"| {name} | {s['picks']} | {s['measured']} | {_pct(s['value_at_close'])} | "
            f"{'–' if iv is None else f'{_pct(iv[0])} to {_pct(iv[1])}'} | "
            f"{s['beat_close']} of {s['measured']} | {_share(s['chance_said'])} vs {_share(s['fair_close'])} | "
            f"{record if s['graded'] else '–'} | {_pct(s['roi'])} |")


def _points(value):
    return "–" if value is None else f"{value * 100:+.1f}"


def _move_row(name, s):
    iv = s["move_interval"]
    return (f"| {name} | {s['moved_measured']} | {_pct(s['value_at_read_pinnacle'])} | {_pct(s['value_at_close'])} | "
            f"{_points(s['move'])} ({'–' if iv is None else f'{_points(iv[0])} to {_points(iv[1])}'}) | "
            f"{s['toward']} / {s['away']} |")


def markdown(card, *, since, generated_at):
    move_head = ("| Group | Measured | Value against Pinnacle at the read | Value at Pinnacle's close | "
                 "Pinnacle's move toward the pick, points (95% range) | Moved toward / away |\n|---|---|---|---|---|---|")
    head =("| Group | Picks | Measured | Value at Pinnacle's close | 95% range | Beat the close | "
            "Spix said vs Pinnacle's close | Won–lost | Return |\n|---|---|---|---|---|---|---|---|---|")
    a = card["all"]
    lines = [
        "# Blocked Value picks against Pinnacle's closing price",
        "",
        f"Tracker D146. Generated {generated_at:%d %b %Y %H:%M} UTC. Value picks chosen by Match Reads from {since} "
        "that the price check blocked (OddsPapi refused the pre-match price history, D142), on matches already "
        "played. Nothing here was published, and the study changes no pick.",
        "",
        "**How it is measured.** Value at Pinnacle's close is the price Spix would have shown times Pinnacle's "
        "last pre-kickoff chance with its margin removed, minus 1: the scorecard's \"value at true close\". "
        "Above zero, the price beat the fairest closing price there is. The range resamples whole matches. "
        "Won–lost is on the full-time score at one unit a pick; cards picks are not graded here.",
        "",
        "## The answer",
        "",
        f"- {a['measured']} of {a['picks']} picks on {a['matches']} matches could be measured.",
        f"- Value at Pinnacle's close: **{_pct(a['value_at_close'])}** "
        f"({'no range' if a['interval'] is None else f'{_pct(a['interval'][0])} to {_pct(a['interval'][1])}'}); "
        f"{a['beat_close']} of {a['measured']} beat the close.",
        f"- When chosen, Spix put the value at {_pct(a['value_at_read'])} on average; Spix said "
        f"{_share(a['chance_said'])}, Pinnacle closed at {_share(a['fair_close'])}.",
        f"- Against Pinnacle's real price at the moment of the read, the same prices were worth "
        f"{_pct(a['value_at_read_pinnacle'])}. Between the read and kickoff Pinnacle's chance for the pick moved "
        f"{_points(a['move'])} points on average ({a['toward']} picks toward it, {a['away']} away by more than half "
        "a point).",
        f"- For comparison, the Value picks published 3–8 Nov were −0.9% at Pinnacle's close (9 Nov scorecard).",
        "",
        "## Did the market move toward the picks?",
        "",
        "If Spix saw something the market had not, Pinnacle's price would move toward the pick before kickoff. "
        "Value that is already there against Pinnacle at the read and does not grow comes from the bookmaker's "
        "price being above Pinnacle's, which is worth something only if that price was really on offer.",
        "",
        move_head, _move_row("all picks", a), *(_move_row(k, v) for k, v in card["bookmaker"].items()),
        "",
        "## Would it have been on the site at kickoff?",
        "",
        "A pick still chosen in the match's last read before kickoff would have stayed up had the check passed. "
        "The others dropped out before kickoff, most because the price moved and the 2% edge went.",
        "",
        head, *(_row(k, v) for k, v in card["still_chosen"].items()),
        "",
        "## When it was chosen",
        "",
        head, *(_row(k, v) for k, v in card["timing"].items()),
        "",
        "## By bookmaker",
        "",
        head, *(_row(k, v) for k, v in card["bookmaker"].items()),
        "",
        "## By market",
        "",
        head, *(_row(k, v) for k, v in card["market"].items()),
        "",
        "## Why the check blocked it",
        "",
        head, *(_row(k, v) for k, v in card["reason"].items()),
        "",
        "## Not measured",
        "",
        *([f"- {reason}: {n}" for reason, n in sorted(card["not_measured"].items(), key=lambda kv: -kv[1])]
          or ["- none"]),
        "",
        "## Limits",
        "",
        "- Two weeks of matches. This can show a clear signal or its absence, not prove an edge.",
        "- Had the check worked, some still-chosen picks would have failed it anyway because the bookmaker's own "
        "price had moved (D41: about half of the best prices were still on offer at the read). That needs the "
        "pre-match history the free plan refuses, so it is not measured here.",
        "- The price is the one the last blocked read quoted; a pick chosen over several reads may have been shown "
        "at other prices earlier.",
        "",
    ]
    return "\n".join(lines)


def _jsonable(row):
    return {k: v.isoformat() if isinstance(v, datetime) else v for k, v in row.items()}


def load_reads(since):
    """The Match Reads made from ``since``, with their stored price checks (one gated read)."""
    from sqlalchemy import select
    from Scripts.data_platform.db import session_scope
    from Scripts.data_platform.models.match_reads import MatchRead
    from Scripts.data_platform.services.refresh_coordination import data_access

    with data_access(), session_scope() as session:
        query = select(MatchRead.fixture_api_id, MatchRead.league, MatchRead.home_team, MatchRead.away_team,
                       MatchRead.kickoff, MatchRead.evaluated_at, MatchRead.read_json).where(
            MatchRead.evaluated_at >= since).execution_options(yield_per=50)
        return blocked_picks({"fixture": r[0], "league": r[1], "home": r[2], "away": r[3], "kickoff": r[4],
                              "evaluated_at": r[5], "read_json": r[6]} for r in session.execute(query))


def load_facts(fixtures):
    """{fixture: status, kickoff, score and corners} from the fixtures tables (one gated read)."""
    from sqlalchemy import select
    from Scripts.data_platform.db import session_scope
    from Scripts.data_platform.models import Fixture, FixtureTeamStats
    from Scripts.data_platform.services.refresh_coordination import data_access

    ids = sorted({int(f) for f in fixtures})
    found, internal = {}, {}
    with data_access(), session_scope() as session:
        for row in session.execute(select(Fixture.id, Fixture.api_football_id, Fixture.status, Fixture.kickoff_utc,
                                          Fixture.home_goals, Fixture.away_goals).where(
                Fixture.api_football_id.in_(ids))):
            found[str(row.api_football_id)] = {"status": row.status, "kickoff": row.kickoff_utc,
                                               "home_goals": row.home_goals, "away_goals": row.away_goals,
                                               "corners_home": None, "corners_away": None}
            internal[row.id] = str(row.api_football_id)
        if internal:
            for row in session.execute(select(FixtureTeamStats.fixture_id, FixtureTeamStats.is_home,
                                              FixtureTeamStats.corners).where(
                    FixtureTeamStats.fixture_id.in_(list(internal)))):
                found[internal[row.fixture_id]]["corners_home" if row.is_home else "corners_away"] = row.corners
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--since", default=SINCE, help="first read date (UTC)")
    parser.add_argument("--max-lists", type=int, default=30, help="billable fixture lists this run may ask for")
    parser.add_argument("--reserve", type=int, default=40, help="billable requests left unused this month")
    parser.add_argument("--dry-run", action="store_true", help="count the picks and stop before OddsPapi")
    args = parser.parse_args(argv)

    from Scripts.ops.odds_archive import ROOT

    picks = load_reads(args.since)
    facts = load_facts({p["fixture"] for p in picks})
    played = [p for p in picks if _finished(facts.get(p["fixture"]))]
    plan = {"picks": len(picks), "played": len(played), "matches_played": len({p["fixture"] for p in played}),
            "without_oddspapi_id": len({p["fixture"] for p in played if not p["oddspapi_fixture_id"]})}
    print(json.dumps(plan))
    if args.dry_run:
        return 0

    from dotenv import load_dotenv
    from Scripts.data_platform import oddspapi
    from Scripts.data_platform.services.true_close import TrueCloseService
    from Scripts.ops.true_close import AccountUnavailable, quota_budget

    load_dotenv(ROOT / ".env")
    key = os.environ.get("ODDSPAPI_API_KEY")
    if not key:
        parser.error("ODDSPAPI_API_KEY is not set")
    client = oddspapi.OddsPapiClient(key, compress=True)
    try:
        budget, left = quota_budget(client, key, args.reserve)
    except AccountUnavailable as exc:
        print(json.dumps({"status": "oddspapi_unreachable", "reason": str(exc)}))
        return 1
    client.budget = min(budget, client._usage()["billable"] + args.max_lists)
    index = oddspapi.market_index(client.get("/v4/markets"))
    service = TrueCloseService(None, client, index)

    def fixture_ids(predictions):
        try:
            return service.fixture_ids(predictions)
        except oddspapi.BudgetExceeded:
            return {}, {p["fixture_id"] for p in predictions}

    start = client._usage()["billable"]
    try:
        rows = measure(played, facts, client, index, fixture_ids=fixture_ids)
    except Refused as exc:
        print(json.dumps({"status": "refused", "reason": str(exc)}))
        return 1
    generated = datetime.now(timezone.utc)
    card = summary(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "picks.json").write_text(json.dumps([_jsonable(r) for r in rows], indent=1, default=str))
    (args.out / "summary.json").write_text(json.dumps(card, indent=1, default=str))
    (args.out / "report.md").write_text(markdown(card, since=args.since, generated_at=generated))
    print(json.dumps({**plan, "measured": card["all"]["measured"], "value_at_close": card["all"]["value_at_close"],
                      "billable_requests": client._usage()["billable"] - start,
                      "oddspapi_requests_left_before_run": left, "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
