"""Does Priced like this mean anything? (tracker D156, design section 5.7)

On matches the groups never saw, do bets they agree with come in more often than their price said, and bets they
lean against less often? For every past domestic match, each goal bet Most likely could pick (a chance from 50% to
77%) gets the card's three groups, built from earlier matches only with the card's rules: the same window, sizes,
minimums, closest-by-chance order and stand-in sides. The groups are chosen here with arrays (each match's chance
for every bet, from either side, worked out once) instead of calling ``priced_groups.team_group`` per bet, which
would take hours; ``test_study_groups_match_card_rules`` pins that both choose the same matches.

Seasons are split as on the game-read bench (D77): tuning 2013–2022 (2012 is only earlier history), locked
2023–2025 (run once per version), this season as the last check. ``ALPHA`` is chosen on the tuning seasons only.

    python -m Scripts.ops.priced_groups_study run --block tuning --history PATH --out Research/priced-groups-<date>
    python -m Scripts.ops.priced_groups_study run --block locked --alpha 0.10 --history PATH --out ...
    python -m Scripts.ops.priced_groups_study cards --events 1001,1002 --history PATH --out Research/priced-groups-cards-<date>

``cards`` writes real cards for the mockup: each event's last public card, read the way the website reads it, with
today's evidence (D82) and Priced like this side by side.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

import numpy as np

from Scripts.data_platform import market_goals, priced_groups as pg, recommendations
from Scripts.data_platform.priced_history import CLAMP, goal_chance

BETS = (("moneyline", "home", None), ("moneyline", "draw", None), ("moneyline", "away", None),
        ("goals", "over", 1.5), ("goals", "under", 1.5), ("goals", "over", 2.5), ("goals", "under", 2.5),
        ("goals", "over", 3.5), ("goals", "under", 3.5), ("btts", "yes", None), ("btts", "no", None),
        ("spreads", "home", -1.5), ("spreads", "home", -0.5), ("spreads", "home", 0.5), ("spreads", "home", 1.5),
        ("spreads", "away", -1.5), ("spreads", "away", -0.5), ("spreads", "away", 0.5), ("spreads", "away", 1.5))
LOW, HIGH = 0.50, 0.77
BLOCKS = {"tuning": range(2013, 2023), "locked": range(2023, 2026), "fresh": range(2026, 2027)}
ALPHAS = (0.05, 0.10, 0.20)
MIN_SHARE = 0.05  # an alpha must leave at least this share of group verdicts agreeing
RESAMPLES = 1000
KEYS = ("home", "away", "league")
STATES = (pg.AGREES, pg.IN_LINE, pg.AGAINST)


def bet_dict(index: int) -> dict:
    market, side, line = BETS[index]
    return {"market": market, "side": side, "line": line}


@dataclass
class Prepared:
    rows: List[Mapping[str, Any]]
    dates: List[str]
    ordinal: np.ndarray
    season: np.ndarray
    home: np.ndarray
    away: np.ndarray
    chance: np.ndarray  # [match, bet, side]: side 0 reads the match as played, 1 with the teams swapped
    won: np.ndarray
    by_team: Dict[int, List[int]]
    by_league: Dict[str, List[int]]


def prepare(history: Sequence[Mapping[str, Any]]) -> Prepared:
    rows = sorted(history, key=lambda r: (r["date"], str(r.get("match_key"))))
    n = len(rows)
    chance = np.full((n, len(BETS), 2), np.nan)
    won = np.zeros((n, len(BETS), 2), dtype=bool)
    for i, row in enumerate(rows):
        for b in range(len(BETS)):
            bet = bet_dict(b)
            won[i, b, 0] = recommendations.wins(bet, row["home_goals"], row["away_goals"])
            won[i, b, 1] = recommendations.wins(bet, row["away_goals"], row["home_goals"])
            if row.get("home_mean") is not None and row.get("away_mean") is not None:
                chance[i, b, 0] = goal_chance(bet, row["home_mean"], row["away_mean"])
                chance[i, b, 1] = goal_chance(bet, row["away_mean"], row["home_mean"])
    by_team: Dict[int, List[int]] = {}
    by_league: Dict[str, List[int]] = {}
    for i, row in enumerate(rows):
        by_team.setdefault(row["home_id"], []).append(i)
        by_team.setdefault(row["away_id"], []).append(i)
        by_league.setdefault(row["competition"], []).append(i)
    return Prepared(rows=rows, dates=[r["date"] for r in rows],
                    ordinal=np.array([date.fromisoformat(r["date"]).toordinal() for r in rows]),
                    season=np.array([int(str(r["season"])[:4]) for r in rows]),
                    home=np.array([r["home_id"] for r in rows]), away=np.array([r["away_id"] for r in rows]),
                    chance=chance, won=won, by_team=by_team, by_league=by_league)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, CLAMP, 1 - CLAMP)
    return np.log(p / (1 - p))


def _window(p: Prepared, indices: List[int], since: str, before: str) -> np.ndarray:
    dates = [p.dates[i] for i in indices]
    return np.array(indices[bisect_left(dates, since):bisect_left(dates, before)], dtype=int)


def _closest(p: Prepared, idx: np.ndarray, sides: np.ndarray, b: int, chance: float, n: int):
    chances = p.chance[idx, b, sides]
    keep = ~np.isnan(chances)
    idx, sides, chances = idx[keep], sides[keep], chances[keep]
    distance = np.abs(_logit(chances) - _logit(np.array(chance)))
    order = np.lexsort((-p.ordinal[idx], distance))[:n]
    return idx[order], sides[order]


def groups_for(p: Prepared, m: int, b: int, chance: float) -> Dict[str, tuple]:
    """The card's three groups for bet ``b`` on match ``m``: ``{key: (match indices, sides)}``, before minimums."""
    target = p.rows[m]
    before, since = target["date"], pg.window_start(target["date"])
    out = {}
    for key, team in (("home", target["home_id"]), ("away", target["away_id"])):
        idx = _window(p, p.by_team[team], since, before)
        team_was_home = p.home[idx] == team
        # the side to read each match from: the team plays tonight's home side in the home group, the away side in
        # the away group (pick_evidence.roles)
        sides = np.where(team_was_home, 0, 1) if key == "home" else np.where(team_was_home, 1, 0)
        out[key] = _closest(p, idx, sides, b, chance, pg.TEAM_MATCHES)
    idx = _window(p, p.by_league[target["competition"]], since, before)
    out["league"] = _closest(p, idx, np.zeros(len(idx), dtype=int), b, chance, pg.LEAGUE_MATCHES)
    return out


def _reading(chances: Sequence[float], won: int) -> dict:
    dist = pg._distribution(chances)
    return {"n": len(chances), "won": int(won), "expected": float(sum(chances)),
            "upper": min(1.0, sum(dist[won:])), "lower": min(1.0, sum(dist[:won + 1]))}


def rows_for(p: Prepared, seasons: Iterable[int]) -> Iterator[dict]:
    """One row per (match, bet) in ``seasons`` with a chance in Most likely's range and at least two groups."""
    wanted = set(seasons)
    for m in range(len(p.rows)):
        if p.season[m] not in wanted:
            continue
        for b in range(len(BETS)):
            chance = p.chance[m, b, 0]
            if np.isnan(chance) or not LOW <= chance <= HIGH:
                continue
            groups = groups_for(p, m, b, float(chance))
            row: Dict[str, Any] = {"date": p.dates[m], "bet": b, "chance": float(chance),
                                   "won": bool(p.won[m, b, 0])}
            present, seen, union, union_won = 0, set(), [], 0
            for key in KEYS:
                idx, sides = groups[key]
                least = pg.LEAGUE_MINIMUM if key == "league" else pg.TEAM_MINIMUM
                if len(idx) < least:
                    row[key] = None
                    continue
                present += 1
                chances, results = p.chance[idx, b, sides], p.won[idx, b, sides]
                row[key] = _reading(chances.tolist(), int(results.sum()))
                for i, c, r in zip(idx.tolist(), chances.tolist(), results.tolist()):
                    if i not in seen:
                        seen.add(i)
                        union.append(c)
                        union_won += r
            if present < 2:
                continue
            row["combined"] = _reading(union, union_won)
            yield row


def _state(reading: Mapping[str, Any], alpha: float) -> str:
    if reading["upper"] <= alpha:
        return pg.AGREES
    if reading["lower"] <= alpha:
        return pg.AGAINST
    return pg.IN_LINE


def _measures(entries: List[tuple], names: Sequence[str], seed: int = 0) -> Dict[str, dict]:
    """For each state: bets, mean chance, hit rate and hit minus chance (``diff``), and its ``lift`` over every bet in
    the scope (a lean every bet shares is not evidence), each with a 95% interval from one bootstrap over matchdays."""
    empty = {"n": 0, "chance": None, "hit": None, "diff": None, "low": None, "high": None, "lift": None,
             "lift_low": None, "lift_high": None}
    if not entries:
        return {name: dict(empty) for name in names}
    dates, chances, wins, states = zip(*entries)
    chances, wins = np.array(chances), np.array(wins, dtype=float)
    diff, states = wins - chances, np.array(states)
    days, inverse = np.unique(np.array(dates), return_inverse=True)
    pick = np.random.default_rng(seed).integers(0, len(days), (RESAMPLES, len(days)))
    all_sums, all_counts = np.bincount(inverse, diff, len(days)), np.bincount(inverse, minlength=len(days))
    overall = all_sums[pick].sum(1) / all_counts[pick].sum(1)
    out = {}
    for name in names:
        mask = states == name
        if not mask.any():
            out[name] = dict(empty)
            continue
        sums = np.bincount(inverse[mask], diff[mask], len(days))
        counts = np.bincount(inverse[mask], minlength=len(days))
        drawn = counts[pick].sum(1)
        means = np.where(drawn > 0, sums[pick].sum(1) / np.maximum(drawn, 1), np.nan)
        low, high = np.nanpercentile(means, [2.5, 97.5])
        lift_low, lift_high = np.nanpercentile(means - overall, [2.5, 97.5])
        out[name] = {"n": int(mask.sum()), "chance": float(chances[mask].mean()), "hit": float(wins[mask].mean()),
                     "diff": float(diff[mask].mean()), "low": float(low), "high": float(high),
                     "lift": float(diff[mask].mean() - diff.mean()), "lift_low": float(lift_low),
                     "lift_high": float(lift_high)}
    return out


def summarise(rows: Sequence[Mapping[str, Any]], *, alpha: float) -> dict:
    """Each state's record against its price, per group row, all group verdicts pooled ("groups"), the combined
    reading and the card's sentence (``_measures``)."""
    entries: Dict[str, List[tuple]] = {scope: [] for scope in (*KEYS, "groups", "combined", "card")}
    for row in rows:
        base = (row["date"], row["chance"], row["won"])
        states = []
        for key in KEYS:
            if row[key] is not None:
                s = _state(row[key], alpha)
                states.append(s)
                entries[key].append((*base, s))
                entries["groups"].append((*base, s))
        entries["combined"].append((*base, _state(row["combined"], alpha)))
        entries["card"].append((*base, pg.verdict(states)))
    out: Dict[str, Any] = {"alpha": alpha, "bets": len(rows)}
    for scope, found in entries.items():
        names = STATES if scope != "card" else sorted({e[3] for e in found})
        out[scope] = _measures(found, names)
    return out


def passed(summary: Mapping[str, Any]) -> bool:
    """Agreeing group verdicts beat their price by more than every bet does (interval above zero), and leaning
    against ones don't."""
    agrees, against = summary["groups"][pg.AGREES], summary["groups"][pg.AGAINST]
    return bool(agrees["n"] and agrees["lift_low"] > 0 and (not against["n"] or against["lift"] <= 0))


def choose_alpha(tuning_rows: Sequence[Mapping[str, Any]]) -> float:
    """The alpha with the largest lower bound on agreeing group verdicts' lift, among those leaving at least
    ``MIN_SHARE`` of verdicts agreeing; ties and no candidate give 0.10."""
    best, best_low = 0.10, None
    for alpha in sorted(ALPHAS, key=lambda a: a != 0.10):
        found = summarise(tuning_rows, alpha=alpha)["groups"]
        total = sum(found[s]["n"] for s in STATES)
        agrees = found[pg.AGREES]
        if not total or agrees["n"] < MIN_SHARE * total:
            continue
        if best_low is None or agrees["lift_low"] > best_low + 1e-12:
            best, best_low = alpha, agrees["lift_low"]
    return best


def _load(path: Path) -> List[dict]:
    from Scripts.data_platform.services import priced_history_store
    return priced_history_store.read(path)


def _pct(value: Optional[float]) -> str:
    return "—" if value is None else f"{value * 100:+.1f}"


def report(block: str, summary: Mapping[str, Any], *, chosen: Optional[float] = None) -> str:
    lines = [f"## {block.capitalize()} seasons (alpha {summary['alpha']:.2f})", "",
             f"{summary['bets']:,} bets with a chance from 50% to 77% and at least two groups."]
    if chosen is not None:
        lines.append(f"Alpha chosen on these seasons: {chosen:.2f}.")
    if block != "tuning":
        lines.append(f"Result: {'passed' if passed(summary) else 'failed'} (agreeing group verdicts beat their "
                     "price by more than every bet does, with the interval above zero, and leaning-against ones "
                     "don't).")
    for scope in ("groups", *KEYS, "combined", "card"):
        lines += ["", f"### {scope}", "", "| State | Bets | Chance | Came in | Came in − chance (pts) | 95% interval "
                  "| Over all bets (pts) | 95% interval |", "|---|---|---|---|---|---|---|---|"]
        for name, m in summary[scope].items():
            if not m["n"]:
                lines.append(f"| {name} | 0 | | | | | | |")
                continue
            lines.append(f"| {name} | {m['n']:,} | {m['chance'] * 100:.1f}% | {m['hit'] * 100:.1f}% | {_pct(m['diff'])}"
                         f" | {_pct(m['low'])} to {_pct(m['high'])} | {_pct(m['lift'])} | {_pct(m['lift_low'])} to "
                         f"{_pct(m['lift_high'])} |")
    return "\n".join(lines) + "\n"


def cmd_run(args) -> int:
    out = Path(args.out)
    if args.block != "tuning" and args.alpha is None:
        print("[priced-groups-study] --alpha is required for the locked and fresh blocks.")
        return 2
    marker = f"{args.block}-{pg.VERSION}-alpha{args.alpha:.2f}.json" if args.alpha is not None else None
    if args.block == "locked" and any(out.parent.glob(f"priced-groups-*/{marker}")):
        print(f"[priced-groups-study] The locked seasons were already scored for {pg.VERSION} at alpha "
              f"{args.alpha:.2f}; they are run once per version.")
        return 2
    prepared = prepare(_load(Path(args.history)))
    rows = list(rows_for(prepared, BLOCKS[args.block]))
    chosen = choose_alpha(rows) if args.block == "tuning" else None
    alpha = chosen if chosen is not None else args.alpha
    summary = summarise(rows, alpha=alpha)
    out.mkdir(parents=True, exist_ok=True)
    name = marker or f"tuning-{pg.VERSION}.json"
    (out / name).write_text(json.dumps({"block": args.block, "version": pg.VERSION, "chosen_alpha": chosen,
                                        "summary": summary}, indent=1))
    with open(out / "report.md", "a") as handle:
        handle.write(report(args.block, summary, chosen=chosen) + "\n")
    print(f"[priced-groups-study] {args.block}: {summary['bets']:,} bets, alpha {alpha:.2f}"
          + ("" if args.block == "tuning" else f", {'passed' if passed(summary) else 'failed'}") + f" -> {out}")
    return 0


def _picks(block: Mapping[str, Any]) -> dict:
    return {"story": block.get("story"), "evidence": block.get("evidence"),
            "most_likely": [{"label": p.get("label"), "chance": p.get("chance"), "evidence": p.get("evidence")}
                            for p in block.get("most_likely") or []]}


def write_cards(event_ids: Sequence[str], *, reader, v1, v2, out: Path, now) -> List[str]:
    """One ``card-<event>.json`` per event ``reader`` finds: the fixture, then each service's evidence."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    found = reader(list(event_ids))
    written = []
    for event_id in event_ids:
        if event_id not in found:
            continue
        card, canonical = found[event_id]
        sides = {}
        for name, service in (("v1", v1), ("v2", v2)):
            copy = json.loads(json.dumps(card, default=str))
            service.attach(copy, canonical, now=now)
            sides[name] = _picks(copy.get("recommendations") or {})
        (out / f"card-{event_id}.json").write_text(json.dumps({"event_id": event_id, "fixture": card.get("fixture"),
                                                               **sides}, indent=1, default=str))
        written.append(event_id)
    return written


def _website_cards(event_ids: Sequence[str]) -> Dict[str, tuple]:
    """Each event's last public website card through the router's own adapter, with evidence switched off so both
    sides start from the card as it was; read inside ``data_access()``."""
    import os

    scripts = str(Path(__file__).resolve().parents[1])
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    os.environ.pop("SPIX_PICK_EVIDENCE", None)
    from data_platform.services.match_reads import MatchReadService
    from data_platform.services.refresh_coordination import data_access
    from web_app.routers import match_reads

    service, found = MatchReadService(), {}
    with data_access():
        for event_id in event_ids:
            reads = service.list_delivered_for_fixture(str(event_id), surface="website")
            if reads:
                read = max(reads, key=lambda r: r["id"])
                found[event_id] = (match_reads._card_from_read(read),
                                   (read.get("data") or {}).get("canonical_results"))
    return found


def cmd_cards(args) -> int:
    from datetime import datetime, timezone

    scripts = str(Path(__file__).resolve().parents[1])
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from data_platform.services.pick_evidence_service import PickEvidence, PricedHistory, PricedPickEvidence

    events = [e.strip() for e in args.events.split(",") if e.strip()]
    written = write_cards(events, reader=_website_cards, v1=PickEvidence(),
                          v2=PricedPickEvidence(PricedHistory(Path(args.history))), out=Path(args.out),
                          now=datetime.now(timezone.utc))
    missing = sorted(set(events) - set(written))
    print(f"[priced-groups-study] {len(written)} cards -> {args.out}" + (f"; no card for {', '.join(missing)}"
                                                                          if missing else ""))
    return 0 if written else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="Score one block of seasons")
    p.add_argument("--block", choices=sorted(BLOCKS), required=True)
    p.add_argument("--alpha", type=float, choices=ALPHAS)
    p.add_argument("--history", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_run)
    c = sub.add_parser("cards", help="Write real cards with both kinds of evidence, for the mockup")
    c.add_argument("--events", required=True, help="comma-separated API-Football fixture ids")
    c.add_argument("--history", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_cards)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
