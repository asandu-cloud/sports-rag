"""Replay Spix's picks chosen by price (tracker D181) with the production rule.

This season's stored morning odds and team statistics (``Research/mixed-parlays-2026-12-29/``) become reads as the worker
stores them, ``reasoned_picks`` picks from each, and the picks are compared with the test's own (``two always, third from
-2%`` in ``Research/picks-signals-2026-12-31/picks_card.json``: the card's bets, without the Priced like this check) and counted by reason. Every
reason is checked against its bet. Reads those files only.

    python -m Scripts.ops.reasoned_picks_replay
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping

from Scripts.data_platform import reasoned_picks as rule
from Scripts.data_platform import fair_prices, new_markets, recommendations
from Scripts.data_platform.services import mixed_parlays_v2
from Scripts.data_platform.services.pick_signals_store import KEPT
from Scripts.ops.mixed_parlays_replay import FOLDER, compare, load

EXPECTED = FOLDER.parent / "picks-signals-2026-12-31" / "picks_card.json"
RULE = "two always, third from -2%"
TEAMS = {"Home": "Home FC", "Away": "Away FC"}


def stored_read(quotes, form: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The canonical results a read of these odds and signals keeps, as far as the rule looks."""
    audits, rows = defaultdict(list), []
    markets = {bet_id: market for market, bet_id in rule.CORE.items()}
    for q in quotes:
        market = markets.get(q.bet_id)
        if market is None:
            if q.bet_id in new_markets.BY_BET:
                rows.append({"bookmaker": q.bookmaker, "bet_id": q.bet_id, "selection": q.selection, "line": q.line, "price": q.price})
            continue
        option = {"market_key": fair_prices.MARKET_KEYS[market], "bookmaker": q.bookmaker, "odds": q.price, "point": q.line}
        if market == "spreads":
            option.update(team=TEAMS[q.selection], point=-q.line if q.selection == "Away" and q.line is not None else q.line)
        else:
            option["side"] = q.selection
        audits[market].append(option)
    fixture = {"home_team": TEAMS["Home"], "away_team": TEAMS["Away"]}
    switches = {"SPIX_NEW_MARKETS": "on", "SPIX_BEST_BETS": rule.NAME}
    found = [{"market": {"group": market, "key": market}, "fixture": fixture,
              "context": {"engine_switches": switches, "decision_audit": {"input_options": options}}}
             for market, options in audits.items()]
    signals = json.loads(json.dumps({name: form.get(name) for name in KEPT}))
    return [*found, {"market": {"group": "priced_markets", "key": "priced_markets"}, "fixture": fixture,
                     "context": {"engine_switches": switches, "priced_rows": rows, "pick_signals": signals}}]


def against(option: Mapping[str, Any], reason: Mapping[str, Any]) -> bool:
    """Whether a goals reason speaks against its Over or Under."""
    if reason.get("raises") is None or option["side"] not in ("over", "under"):
        return False
    return (reason["raises"] == "goals") != (option["side"] == "over")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--expected", type=Path, default=EXPECTED)
    parser.add_argument("--out", type=Path, help="write every pick here as JSON")
    args = parser.parse_args(argv)
    past, fixtures, quotes = load(args.folder)
    form = mixed_parlays_v2.form(past, fixtures)
    theirs = {(f, bet, selection, line) for f, bet, selection, line, _ in json.loads(args.expected.read_text())[RULE]}
    matches = {key[0] for key in theirs}
    ours, reasons, sizes, wrong = [], Counter(), Counter(), 0
    for fixture in fixtures:
        if fixture.fixture_id not in matches:
            continue
        read = stored_read(quotes[fixture.fixture_id], form[fixture.fixture_id])
        picks, _ = rule.picks(read, recommendations.options(read))
        sizes[len(picks)] += 1
        for pick in picks:
            bet_id, line, selection = rule._key(pick)
            ours.append((fixture.fixture_id, bet_id, selection, line))
            reasons[pick["reason"]["kind"]] += 1
            wrong += against(pick, pick["reason"])
    found = compare(ours, theirs)
    print(f"{len(matches)} matches, {len(ours)} picks (the test {len(theirs)}): {found['same']} the same, "
          f"{len(found['missing'])} missing, {len(found['extra'])} extra")
    print("picks a match:", dict(sorted(sizes.items())), "| reasons:", dict(reasons.most_common()), "| against their bet:", wrong)
    if args.out:
        args.out.write_text(json.dumps(ours))
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main())
