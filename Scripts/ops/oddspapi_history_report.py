"""OddsPapi history backfill: coverage and agreement (D158, plan 2026-12-18-oddspapi-history-backfill task 4).

Reads ``Index/oddspapi_history.sqlite3`` and, for the agreement, phase 0's price table, both read-only. No database,
no requests.

- Per league and month: OddsPapi's fixtures listed (by the month a listing window starts), ours matched to them,
  priced, without a history, and matched but not asked yet (by kickoff month).
- Per bet id: of the priced matches, how many have the bet priced whole (every side) by at least 2 bookmakers, and
  the median number of bookmakers kept where any one prices it.
- On the matches both files hold (from 6 Oct 2026): each bet's consensus chance (power margin removal per bookmaker,
  the median of at least 2) from each file, and the median absolute difference. Cards (bet 80, OddsPapi's
  ``totals-bookings``) are shown alone: bookmakers count cards their own way.

    python -m Scripts.ops.oddspapi_history_report [--file ...] [--price-table ...] [--out Research/<folder>]
"""
from __future__ import annotations

import argparse
import sqlite3
import statistics
import sys
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from Scripts.data_platform import fair_prices, new_markets
from Scripts.data_platform.services import oddspapi_history, price_table
from Scripts.ops.owner_dashboard.report import LEAGUES, MARKETS as NAMES

CARDS = 80
SIDES = {1: 3, 3: 3, 13: 3, 11: 3, 12: 3}  # selections a whole price needs; every other bet has 2
TODAY = {1: "moneyline", 4: "spreads", 5: "goals", 8: "btts", 45: "corners", 80: "cards"}
BET_NAMES = {**{bet: NAMES[market] for bet, market in TODAY.items()},
             **{spec["bet_id"]: NAMES.get(market, market)  # rows fetched before 21 Dec keep their markets' names
                for market, spec in {**new_markets.RETIRED, **new_markets.MARKETS}.items()}}


def _ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _whole(rows: Iterable[Tuple[str, int, str, Optional[float], float]]) -> Dict[Tuple[int, Any], Dict[str, list]]:
    """``(bet, line) -> {selection: [fair chance per bookmaker]}`` from ``(book, bet, selection, line, price)``, each
    bookmaker counted only where it prices every side of that bet and line."""
    quotes: Dict[Tuple[int, Any], Dict[str, Dict[str, float]]] = {}
    for book, bet, selection, line, price in rows:
        if price is None or price < 1.01:
            continue
        sides = quotes.setdefault((bet, line), {}).setdefault(book, {})
        sides[selection] = max(price, sides.get(selection, 0.0))
    out: Dict[Tuple[int, Any], Dict[str, list]] = {}
    for key, books in quotes.items():
        names = sorted({s for sides in books.values() for s in sides})
        if len(names) < SIDES.get(key[0], 2):
            continue
        total = 2.0 if key[0] == 12 else 1.0
        for sides in books.values():
            if all(name in sides for name in names):
                fair = new_markets._power([sides[name] for name in names], total)
                for name, chance in zip(names, fair):
                    out.setdefault(key, {}).setdefault(name, []).append(chance)
    return out


def coverage(path: Path) -> Dict[str, Any]:
    with closing(_ro(path)) as db:
        windows = db.execute("SELECT league, substr(start, 1, 7), sum(found) FROM windows GROUP BY 1, 2").fetchall()
        matches = db.execute("SELECT m.fixture_id, m.league, substr(m.kickoff_utc, 1, 7), d.status FROM matches m "
                             "LEFT JOIN done d USING (fixture_id)").fetchall()
        priced = [r[0] for r in db.execute("SELECT fixture_id FROM done WHERE status = 'priced'")]
        by_match: Dict[int, list] = {}
        for fixture_id, *rest in db.execute("SELECT fixture_id, book, bet_id, selection, line, price FROM prices"):
            by_match.setdefault(fixture_id, []).append(tuple(rest))
    months: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def month(league, when):
        return months.setdefault((league, when), {"league": league, "month": when, "listed": 0, "matched": 0,
                                                  "priced": 0, "no_history": 0, "waiting": 0})

    for league, when, found in windows:
        month(league, when)["listed"] += found or 0
    for _, league, when, status in matches:
        row = month(league, when)
        row["matched"] += 1
        row["priced" if status == "priced" else "no_history" if status == "no_history" else "waiting"] += 1
    books: Dict[int, List[int]] = {}
    for fixture_id in priced:
        most: Dict[int, int] = {}
        for (bet, _), sides in _whole(by_match.get(fixture_id, [])).items():
            most[bet] = max(most.get(bet, 0), max(len(chances) for chances in sides.values()))
        for bet, n in most.items():
            books.setdefault(bet, []).append(n)
    seen = {row[1] for rows in by_match.values() for row in rows}
    bets = {}
    for bet in sorted(seen):
        counts = books.get(bet, [])
        with_two = sum(n >= fair_prices.MIN_BOOKS for n in counts)
        bets[bet] = {"priced": len(priced), "with_two": with_two, "share": with_two / len(priced) if priced else 0.0,
                     "median_books": statistics.median(counts) if counts else 0}
    return {"months": sorted(months.values(), key=lambda r: (r["league"], r["month"])), "bets": bets}


def _consensus(rows) -> Dict[Tuple[int, Any, str], float]:
    return {(bet, line, name): statistics.median(chances)
            for (bet, line), sides in _whole(rows).items() for name, chances in sides.items()
            if len(chances) >= fair_prices.MIN_BOOKS}


def agreement(path: Path, price_table_path: Path) -> Dict[int, Dict[str, Any]]:
    with closing(_ro(path)) as db:
        ours = {r[0] for r in db.execute("SELECT fixture_id FROM done WHERE status = 'priced'")}
    with closing(_ro(price_table_path)) as db:
        shared = sorted(ours & {r[0] for r in db.execute("SELECT fixture_id FROM built")})
        table: Dict[int, list] = {}
        for i in range(0, len(shared), 500):
            part = shared[i:i + 500]
            for fixture_id, *rest in db.execute(
                    f"SELECT p.fixture_id, k.name, p.bet_id, p.selection, p.line, p.price FROM prices p JOIN books k "
                    f"USING (book_id) WHERE p.player IS NULL AND p.fixture_id IN ({','.join('?' * len(part))})", part):
                table.setdefault(fixture_id, []).append(tuple(rest))
    gaps: Dict[int, List[float]] = {}
    with closing(_ro(path)) as db:
        for fixture_id in shared:
            theirs = _consensus(db.execute("SELECT book, bet_id, selection, line, price FROM prices WHERE fixture_id = ?",
                                           (fixture_id,)).fetchall())
            mine = _consensus(table.get(fixture_id, []))
            for key in theirs.keys() & mine.keys():
                gaps.setdefault(key[0], []).append(abs(theirs[key] - mine[key]))
    return {bet: {"compared": len(found), "median_abs": statistics.median(found)} for bet, found in sorted(gaps.items())}


def _bet(bet: int) -> str:
    return BET_NAMES.get(bet, f"bet {bet}")


def report(found: Mapping[str, Any], agreed: Optional[Mapping[int, Mapping[str, Any]]]) -> str:
    lines = ["# OddsPapi history backfill: coverage and agreement", "", "## Coverage by league and month", "",
             "| League | Month | Listed | Matched | Priced | No history | Not asked yet |", "|---|---|---|---|---|---|---|"]
    for r in found["months"]:
        lines.append(f"| {LEAGUES.get(r['league'], r['league'])} | {r['month']} | {r['listed']} | {r['matched']} | "
                     f"{r['priced']} | {r['no_history']} | {r['waiting']} |")
    lines += ["", "## Coverage by bet", "", "Of the priced matches, those with the bet priced whole by at least 2 "
              "bookmakers, and the median number of bookmakers where any one prices it.", "",
              "| Bet | Market | Priced matches | With 2 bookmakers | Share | Median bookmakers |",
              "|---|---|---|---|---|---|"]
    for bet, r in found["bets"].items():
        lines.append(f"| {bet} | {_bet(bet)} | {r['priced']} | {r['with_two']} | {r['share']:.0%} | "
                     f"{r['median_books']:g} |")
    if agreed is not None:
        rows = [(bet, r) for bet, r in agreed.items() if bet != CARDS]
        lines += ["", "## Agreement with the price table", "", "On the matches both files hold: each chance from at "
                  "least 2 bookmakers in each file, and the median absolute difference.", "",
                  "| Bet | Market | Chances compared | Median difference |", "|---|---|---|---|"]
        lines += [f"| {bet} | {_bet(bet)} | {r['compared']} | {r['median_abs']:.3f} |" for bet, r in rows]
        lines += ["", "## Cards", "", "OddsPapi's cards (totals-bookings) against API-Football's bookmakers (bet 80); "
                  "bookmakers count cards their own way, so a gap here is expected.", "",
                  "| Bet | Market | Chances compared | Median difference |", "|---|---|---|---|"]
        cards = agreed.get(CARDS)
        lines.append(f"| {CARDS} | {_bet(CARDS)} | {cards['compared']} | {cards['median_abs']:.3f} |" if cards
                     else "No cards chance in both files.")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--file", type=Path, default=oddspapi_history.DEFAULT_PATH)
    parser.add_argument("--price-table", type=Path, default=price_table.DEFAULT_PATH)
    parser.add_argument("--out", type=Path, help="A folder for report.md; printed when left out")
    args = parser.parse_args(argv)
    if not args.file.exists():
        print(f"No backfill file at {args.file}.")
        return 1
    agreed = agreement(args.file, args.price_table) if args.price_table.exists() else None
    text = report(coverage(args.file), agreed)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.md").write_text(text + "\n")
        print(f"Written to {args.out / 'report.md'}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
