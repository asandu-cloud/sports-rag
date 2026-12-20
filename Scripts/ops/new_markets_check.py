"""Size and load check for the new markets (D158, plan 2026-12-17-new-markets task 9).

Each stored event is evaluated twice, with ``SPIX_NEW_MARKETS`` off and on, the switch set inline for that call only
(never in ``.env``, which this tool does not read). For each match it prints the options per market, the read's
stored size packed as ``SPIX_READ_JSON_STORE=zlib`` stores it, and the time the card takes to build with
``SPIX_RECOMMENDATIONS=on``. No database, no requests: the golden bundle replays its recorded reads.

A stored event from before D158 carries no ``extra_markets``; ``--prices`` gives them, one match's price-table rows
by fixture id (``price_table.read``), and an event's own rows win.

    python -m Scripts.ops.new_markets_check --golden [--prices prices.json] [--out Research/<folder>]
    python -m Scripts.ops.new_markets_check --events <dir of {league, event, kwargs} files> [--prices prices.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from Scripts.data_platform import new_markets, read_json_codec, recommendations


@contextmanager
def switches(**values: str):
    """Set environment switches for one call and put back what was there."""
    before = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def price_rows(rows: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Price-table rows as the odds call keeps them on the event: the catalogue's bets, no player, price 1.01 up."""
    return [{"bookmaker": r["bookmaker"], "bet_id": r["bet_id"], "selection": r["selection"], "line": r["line"],
             "price": r["price"]}
            for r in rows if r.get("bet_id") in new_markets.BET_IDS and not r.get("player")
            and (r.get("price") or 0) >= 1.01]


def _plain(results) -> List[Dict[str, Any]]:
    return [r.to_dict() if hasattr(r, "to_dict") else r for r in results]


def _measure(results: List[Dict[str, Any]], event: Mapping[str, Any], league: str) -> Dict[str, Any]:
    from Scripts.data_platform.services.match_read_cards import build_match_read_card

    fixture = {"event_id": str(event.get("id")), "league": league, "home_team": event.get("home_team"),
               "away_team": event.get("away_team"),
               **next((r["fixture"] for r in results if r.get("fixture", {}).get("event_id")), {})}
    read = {"id": 1, "fixture": fixture, "stage": "pre_match", "version": 1, "status": "no_bet", "thesis": "No bet.",
            "selections": [], "packages": [], "game_script": {}, "data": {"canonical_results": results},
            "provenance": {"evaluated_at": "2026-12-20T12:00:00Z"}}
    packed = len(read_json_codec.pack_text(json.dumps(read, default=str)))
    with switches(SPIX_RECOMMENDATIONS="on"):
        started = time.perf_counter()
        build_match_read_card(read)
        card_ms = (time.perf_counter() - started) * 1000
    options = {market: len(found) for market, found in recommendations.options(results).items() if found}
    return {"markets": len(options), "options": options, "packed_bytes": packed, "card_ms": round(card_ms, 2)}


def run(fixtures: Iterable[Mapping[str, Any]], evaluate: Callable, *, prices: Optional[Mapping[int, list]] = None,
        reset: Optional[Callable] = None) -> List[Dict[str, Any]]:
    """One row per match: ``{"fixture", "off", "on"}``, each with markets, options, packed_bytes and card_ms."""
    found = []
    for item in fixtures:
        event, league, kwargs = dict(item["event"]), item["league"], item.get("kwargs") or {}
        own = event.pop("extra_markets", None)
        rows = own or (prices or {}).get(event.get("_fixture_id")) or (prices or {}).get(str(event.get("_fixture_id")))
        entry = {"fixture": f"{league} {event.get('home_team')} v {event.get('away_team')}"}
        for switch, sent in (("off", event), ("on", {**event, "extra_markets": rows} if rows else event)):
            if reset:
                reset()
            with switches(SPIX_NEW_MARKETS=switch):
                results = _plain(evaluate(sent, league, **kwargs))
            entry[switch] = _measure(results, sent, league)
        found.append(entry)
    return found


def load_events(folder: Path) -> List[Dict[str, Any]]:
    return [json.loads(path.read_text()) for path in sorted(Path(folder).glob("*.json"))]


def report(found: List[Mapping[str, Any]]) -> str:
    lines = ["# New markets: size and load check (D158)", "",
             "| Match | Markets off → on | Options on | Read packed off → on (KB) | Card off → on (ms) |",
             "|---|---|---|---|---|"]
    for row in found:
        off, on = row["off"], row["on"]
        lines.append(f"| {row['fixture']} | {off['markets']} → {on['markets']} | {sum(on['options'].values())} | "
                     f"{off['packed_bytes'] / 1024:.1f} → {on['packed_bytes'] / 1024:.1f} | "
                     f"{off['card_ms']:.1f} → {on['card_ms']:.1f} |")
    if found:
        grow = [r["on"]["packed_bytes"] - r["off"]["packed_bytes"] for r in found]
        lines += ["", f"{len(found)} matches. Median packed read {median(r['off']['packed_bytes'] for r in found) / 1024:.1f}"
                  f" KB off, {median(r['on']['packed_bytes'] for r in found) / 1024:.1f} KB on (median growth "
                  f"{median(grow) / 1024:.1f} KB). Median card build {median(r['off']['card_ms'] for r in found):.1f} ms"
                  f" off, {median(r['on']['card_ms'] for r in found):.1f} ms on."]
        per_market: Dict[str, int] = {}
        for r in found:
            for market in r["on"]["options"]:
                per_market[market] = per_market.get(market, 0) + 1
        lines += ["", "Matches with options, by market (on): " + ", ".join(
            f"{m} {per_market[m]}" for m in new_markets.WIDE_ORDER if m in per_market)]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--events", type=Path, help="A folder of {league, event, kwargs} JSON files")
    source.add_argument("--golden", nargs="?", const="default", help="The golden bundle (replays recorded reads)")
    parser.add_argument("--prices", type=Path, help="JSON {fixture_id: [price-table rows]}")
    parser.add_argument("--out", type=Path, help="A folder for report.md; default: print")
    args = parser.parse_args(argv)
    prices = {int(k): price_rows(v) for k, v in json.loads(args.prices.read_text()).items()} if args.prices else {}
    from Scripts.ops import golden_snapshots as golden

    if args.events:
        found = run(load_events(args.events), golden.engine_evaluate, prices=prices, reset=golden.engine_reset)
    else:
        bundle = golden.load(golden.BUNDLE if args.golden == "default" else Path(args.golden))
        with golden.Capture("replay", bundle["reads"]):
            found = run(bundle["fixtures"], golden.engine_evaluate, prices=prices, reset=golden.engine_reset)
    text = report(found)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
