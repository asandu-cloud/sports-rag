"""The picks test (Spix's picks phase 0, task 6; tracker D156): how a Most likely rule's picks would have done, with
today's ``likeliest`` and D129's ``fairest`` always reported beside it.

Blocks, as the Priced like this study cut them: ``tuning`` (football-data 2013–2022), ``locked`` (2023–2025) and
``fresh`` (this season). The past seasons offer what football-data priced before kickoff, never its closing prices:
the result, goals 2.5 and the main handicap (half lines only, as the live options), each option's chance from the
average bookmaker's prices without the margin (power method) and its typical price that average. This season offers
the options the read the board showed at kickoff stored (task 4), graded by the price table's results (task 3).

For each rule: picks per match, the hit rate against the chance it said, what the bookmaker keeps at the price, and
the return at one unit a pick, with 95% intervals from resampling matchdays. A push is a stake back and a void no
bet. The locked and fresh blocks run once per rule version; tuning may rerun.

    python -m Scripts.ops.picks_test run --rule fairest --block tuning --out Research/picks-test-<date>
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from Scripts.data_platform import devig, new_markets
from Scripts.data_platform.services import price_table, shadow_picks
from Scripts.data_platform.settlement import asian_outcome

ROOT = Path(__file__).resolve().parents[2]
FOOTBALL_DATA = ROOT / "Index" / "football_data.sqlite3"
BLOCKS = {"tuning": range(2013, 2023), "locked": range(2023, 2026), "fresh": range(2026, 2027)}
RULES: Dict[str, Callable] = dict(shadow_picks.RULES)
VERSIONS = {"likeliest": "1", "fairest": "1", "fairest-wide": "1"}
WIDE_RULES = frozenset({"fairest-wide"})  # D158: they read each match's wide markets where it has them
BASELINES = ("likeliest", "fairest")
LAST_BETBRAIN_SEASON = 2018  # football-data's average: BetBrain's until 2018/19, then its own market average
RESAMPLES = 1000
_ASIAN = {"hit": "won", "half_hit": "half_won", "push": "push", "half_miss": "half_lost", "miss": "lost"}
PROFIT = {"won": None, "half_won": None, "push": 0.0, "half_lost": -0.5, "lost": -1.0}
HIT = {"won": 1.0, "half_won": 0.5, "half_lost": 0.0, "lost": 0.0}


class AlreadyRun(RuntimeError):
    """The locked and fresh blocks are scored once per rule version."""


def _option(market: str, side: str, line, chance: float, price: float, result: Optional[str]) -> dict:
    return {"market": market, "side": side, "line": line, "chance": chance, "typical_price": price, "result": result}


def _priced(prices: Mapping[str, float], sides: Sequence[str]) -> Optional[List[float]]:
    found = [prices.get(side) for side in sides]
    if any(p is None or p <= 1.0 for p in found):
        return None
    return devig.power(found)


def _history_markets(prices: Mapping[tuple, float], home: int, away: int) -> List[dict]:
    markets = []
    result = {(s): prices.get(("1x2", s, None)) for s in ("home", "draw", "away")}
    chances = _priced(result, ("home", "draw", "away"))
    if chances:
        outcome = "home" if home > away else "away" if away > home else "draw"
        markets.append({"market": "moneyline", "options": [
            _option("moneyline", s, None, c, result[s], "won" if s == outcome else "lost")
            for s, c in zip(("home", "draw", "away"), chances)]})
    goals = {s: prices.get(("ou25", s, None)) for s in ("over", "under")}
    chances = _priced(goals, ("over", "under"))
    if chances:
        markets.append({"market": "goals", "options": [
            _option("goals", s, 2.5, c, goals[s], _ASIAN[asian_outcome(home + away, 2.5, over=s == "over")])
            for s, c in zip(("over", "under"), chances)]})
    lines = {line for (market, _, line) in prices if market == "ah" and line is not None}
    for line in sorted(lines)[:1]:
        if round(line * 2) % 2 == 0:
            continue  # half lines only, as the live options
        pair = {s: prices.get(("ah", s, line)) for s in ("home", "away")}
        chances = _priced(pair, ("home", "away"))
        if chances:
            own = {"home": line, "away": -line}  # football-data gives the home side's line
            margin = {"home": home - away, "away": away - home}
            markets.append({"market": "spreads", "options": [
                _option("spreads", s, own[s], c, pair[s], _ASIAN[asian_outcome(margin[s], -own[s])])
                for s, c in zip(("home", "away"), chances)]})
    return markets


def history_matches(path: Path = FOOTBALL_DATA, seasons: Iterable[int] = BLOCKS["tuning"]) -> List[dict]:
    """Football-data's matches in these seasons with the options priced before kickoff (never closing prices)."""
    seasons = list(seasons)
    if not seasons:
        return []
    marks = ",".join("?" * len(seasons))
    found: Dict[int, dict] = {}
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        for match_id, season, day, home, away in db.execute(
                f"SELECT id, season, match_date, fthg, ftag FROM matches WHERE season IN ({marks}) "
                "AND fthg IS NOT NULL AND ftag IS NOT NULL ORDER BY match_date, id", seasons):
            found[match_id] = {"key": f"fd-{match_id}", "day": day, "season": season, "home": home, "away": away,
                               "prices": {}}
        rows = db.execute(f"""SELECT o.match_id, o.market, o.selection, o.line, o.price, o.bookmaker, m.season
                              FROM odds o JOIN matches m ON m.id = o.match_id
                              WHERE m.season IN ({marks}) AND o.closing = 0
                                AND o.bookmaker IN ('BetBrain average', 'Market average')""", seasons)
        for match_id, market, selection, line, price, book, season in rows:
            wanted = "BetBrain average" if season <= LAST_BETBRAIN_SEASON else "Market average"
            if match_id in found and book == wanted:
                found[match_id]["prices"][(market, selection, line)] = price
    matches = []
    for item in found.values():
        markets = _history_markets(item.pop("prices"), item.pop("home"), item.pop("away"))
        if markets:
            matches.append({**item, "markets": markets})
    return matches


def _result_key(option: Mapping[str, Any]) -> Optional[tuple]:
    """The price table's (bet id, selection, line) for one of the read's options."""
    market, side, line = option.get("market"), option.get("side"), option.get("line")
    if market == "moneyline":
        return 1, {"home": "Home", "draw": "Draw", "away": "Away"}.get(side), None
    if market == "goals":
        return 5, {"over": "Over", "under": "Under"}.get(side), line
    if market == "btts":
        return 8, {"yes": "Yes", "no": "No"}.get(side), None
    if market == "spreads" and line is not None:
        return 4, {"home": "Home", "away": "Away"}.get(side), line if side == "home" else -line
    if market == "corners":
        return 45, {"over": "Over", "under": "Under"}.get(side), line
    if market in new_markets.MARKETS:
        return new_markets.bet_of(option)
    return None


def fresh_matches(path: Path = price_table.DEFAULT_PATH, *, now: Optional[datetime] = None) -> List[dict]:
    """This season's graded matches with the options the read the board showed at kickoff stored, each with its
    result; a match that kicks off after ``now`` or is not graded yet is left out. ``wide_markets`` (D158) adds the
    new markets built from the price table's prices before kickoff, double chance in the ±0.5 handicap's place."""
    now = now or datetime.now(timezone.utc)
    if not Path(path).exists():
        return []
    matches = []
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        results: Dict[int, Dict[tuple, str]] = {}
        for fixture_id, bet_id, selection, line, result in db.execute(
                "SELECT fixture_id, bet_id, selection, line, result FROM results WHERE player IS NULL "
                f"AND bet_id IN (1, 4, 5, 8, 45, {', '.join(map(str, sorted(new_markets.BET_IDS)))})"):
            results.setdefault(fixture_id, {})[(bet_id, selection, line)] = result
        graded = {row[0] for row in db.execute("SELECT fixture_id FROM graded")}
        for fixture_id, kickoff, markets_json in db.execute(
                "SELECT fixture_id, kickoff_utc, markets_json FROM matches WHERE markets_json IS NOT NULL "
                "ORDER BY kickoff_utc, fixture_id"):
            if fixture_id not in graded or price_table._at(kickoff) > now:
                continue
            markets = json.loads(markets_json) or []
            extra = new_markets.options(price_table.read(path, fixture_id), home="Home", away="Away")
            wide = [{**m, "options": [o for o in m.get("options") or [] if m.get("market") != "spreads"
                                      or abs(o.get("line") or 0) != 0.5]} for m in markets]
            wide += [{"market": name, "options": found} for name, found in extra.items()
                     if name not in {m.get("market") for m in markets}]
            for market in markets + wide:
                for option in market.get("options") or []:
                    key = _result_key(option)
                    option["result"] = results.get(fixture_id, {}).get(key) if key else None
            matches.append({"key": str(fixture_id), "day": price_table._at(kickoff).date().isoformat(),
                            "season": 2026, "markets": markets, "wide_markets": wide})
    return matches


def _profit(result: str, price: float) -> float:
    if result == "won":
        return price - 1
    if result == "half_won":
        return (price - 1) / 2
    return PROFIT[result]


def _ratio(rows: Sequence[Mapping[str, Any]]) -> Optional[float]:
    staked = [r for r in rows if r["result"] in PROFIT]
    return sum(_profit(r["result"], r["price"]) for r in staked) / len(staked) if staked else None


def summarise(rows: Sequence[Mapping[str, Any]], *, matches: int, seed: int = 0) -> dict:
    """One rule's record over these picks (``day``, ``chance``, ``price``, ``result``)."""
    staked = [r for r in rows if r["result"] in PROFIT]
    settled = [r for r in staked if r["result"] in HIT]
    profit = sum(_profit(r["result"], r["price"]) for r in staked)
    by_day: Dict[str, List[Mapping[str, Any]]] = {}
    for row in staked:
        by_day.setdefault(row["day"], []).append(row)
    days, rng, draws = list(by_day), random.Random(seed), []
    for _ in range(RESAMPLES if days else 0):
        sample = [r for day in (rng.choice(days) for _ in days) for r in by_day[day]]
        value = _ratio(sample)
        if value is not None:
            draws.append(value)
    draws.sort()
    return {"matches": matches, "picks": len(staked), "picks_per_match": len(staked) / matches if matches else None,
            "unknown": sum(r["result"] not in PROFIT and r["result"] != "void" for r in rows),
            "hit": sum(HIT[r["result"]] for r in settled) / len(settled) if settled else None,
            "said": sum(r["chance"] for r in settled) / len(settled) if settled else None,
            "keeps": sum(1 - r["chance"] * r["price"] for r in staked) / len(staked) if staked else None,
            "profit": profit, "return": profit / len(staked) if staked else None,
            "return_low": draws[int(0.025 * len(draws))] if draws else None,
            "return_high": draws[int(0.975 * len(draws)) - 1] if draws else None}


def score(matches: Sequence[Mapping[str, Any]], rule: Callable, *, wide: bool = False) -> List[dict]:
    rows = []
    for match in matches:
        for pick in rule(match.get("wide_markets", match["markets"]) if wide else match["markets"]) or []:
            rows.append({"day": match["day"], "chance": pick["chance"], "price": pick["typical_price"],
                         "result": pick.get("result")})
    return rows


def _line(name: str, summary: Mapping[str, Any]) -> str:
    def pct(value):
        return "n/a" if value is None else f"{value * 100:+.1f}%"
    return (f"| {name} | {summary['picks']:,} | {summary['picks_per_match'] or 0:.2f} | "
            f"{(summary['hit'] or 0) * 100:.1f}% | {(summary['said'] or 0) * 100:.1f}% | "
            f"{(summary['keeps'] or 0) * 100:.1f}% | {pct(summary['return'])} "
            f"({pct(summary['return_low'])} to {pct(summary['return_high'])}) |")


def run(block: str, rule: str, *, out: Path, history_path: Path = FOOTBALL_DATA,
        price_table_path: Path = price_table.DEFAULT_PATH, now: Optional[datetime] = None,
        rules: Optional[Mapping[str, Callable]] = None, versions: Optional[Mapping[str, str]] = None) -> dict:
    rules, versions = dict(rules or RULES), {**VERSIONS, **(versions or {})}
    if rule not in rules:
        raise KeyError(f"unknown rule {rule}")
    out = Path(out)
    marker = f"{block}-{rule}-v{versions.get(rule, '1')}.json"
    if block != "tuning" and any(out.parent.glob(f"*/{marker}")):
        raise AlreadyRun(f"{block} was already scored for {rule} version {versions.get(rule, '1')}")
    matches = fresh_matches(price_table_path, now=now) if block == "fresh" else \
        history_matches(history_path, BLOCKS[block])
    names = [rule] + [name for name in BASELINES if name != rule]
    report = {"block": block, "rule": rule, "version": versions.get(rule, "1"), "matches": len(matches),
              "rules": {name: summarise(score(matches, rules[name], wide=name in WIDE_RULES), matches=len(matches))
                        for name in names}}
    out.mkdir(parents=True, exist_ok=True)
    (out / marker).write_text(json.dumps(report, indent=2) + "\n")
    lines = [f"## {block}: {rule} (version {report['version']}), {len(matches):,} matches", "",
             "| Rule | Picks | A match | Hit | Said | Bookmaker keeps | Return at one unit (95%) |",
             "|---|---|---|---|---|---|---|"] + [_line(name, s) for name, s in report["rules"].items()] + [""]
    with open(out / "report.md", "a") as handle:
        handle.write("\n".join(lines) + "\n")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="picks_test", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--rule", required=True, choices=sorted(RULES))
    p.add_argument("--block", required=True, choices=sorted(BLOCKS))
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = run(args.block, args.rule, out=args.out)
    except AlreadyRun as exc:
        print(f"[picks-test] {exc}; not run again.")
        return 1
    summary = report["rules"][args.rule]
    print(f"[picks-test] {args.block}: {report['matches']:,} matches, {args.rule} {summary['picks']:,} picks, "
          f"return {summary['return'] if summary['return'] is not None else 'n/a'} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
