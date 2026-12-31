"""Spix's picks chosen by price, with a reason (tracker D181, design
``docs/superpowers/specs/2026-12-31-spix-picks-selection-design.md``).

The rule behind ``SPIX_BEST_BETS=reasoned``: of a read's likely bets (half or better) at everyday odds, the ones the
bookmakers keep least on, by the market's chance moved by the parlays' signals: teams the odds overrate or underrate
(``mixed_parlays_v2``) and a clearly strict referee (``mixed_parlays_v3``). The first two always, a third only when it is
fairly priced. Pure: it reads the prices and the signals the read kept (``pick_signals_store``), so the same read always
gives the same picks. The numbers are frozen on the owner's approval of 31 Dec 2026.
"""
from __future__ import annotations

import logging
import math
import statistics
from collections import defaultdict
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from . import devig, new_markets, recommendations as rec
from . import fair_prices as fp
from .services import mixed_parlays as first
from .services import mixed_parlays_v2 as second
from .services.mixed_parlays_v3 import LOWEST_STRICTNESS

logger = logging.getLogger(__name__)

NAME = "reasoned"
MIN_PRICE, MAX_PRICE, MIN_CHANCE = 1.30, 1.90, 0.50
ALWAYS, MOST = 2, 3
THIRD_VALUE = 0.98  # chance x typical odds the third needs
MIN_BOOKS = 2  # beside Pinnacle
NO_CANDIDATE = "no_candidate"  # why a priced read has no picks: no likely bet at these odds that Pinnacle prices
CARDS = first.CARDS
CORE = {"moneyline": 1, "goals": 5, "btts": 8, "spreads": 4, "corners": 45}
BETS = frozenset({*CORE.values(), *new_markets.BY_BET})
PRICE = {"kind": "price", "also": None}


def _quotes(canonical_results: List[Mapping[str, Any]]) -> List[first.Quote]:
    """Every bookmaker's prices the read kept, as the parlays' rules take them."""
    results, found = fp._results(canonical_results), []
    for market, bet_id in CORE.items():
        result = results.get(market)
        if result is None:
            continue
        home, away = fp._teams(result)
        names = {home: "Home", away: "Away"} if market == "spreads" else {side: side.capitalize() for side in fp.SIDES[market]}
        for book, outcomes in fp._books(result, market).items():
            for side, line, price in outcomes:
                if side in names:  # the feed gives both sides of a handicap the home side's line
                    line = -line if market == "spreads" and side == away and line is not None else line
                    found.append(first.Quote(0, book, bet_id, names[side], None if line is None else float(line), price))
    for row in new_markets.rows_from_result(canonical_results):
        line = row.get("line")
        if isinstance(row.get("price"), bool) or not isinstance(row.get("price"), (int, float)):
            continue
        found.append(first.Quote(0, str(row.get("bookmaker") or ""), row.get("bet_id"), row.get("selection"),
                                 None if line is None else float(line), float(row["price"])))
    return found


def _key(option: Mapping[str, Any]) -> tuple:
    """An option as ``(bet, line, selection)``, the feed's way."""
    market, side, line = option["market"], option["side"], option.get("line")
    if market not in CORE:
        bet_id, selection, line = new_markets.bet_of(option)
        return bet_id, line, selection
    if market == "spreads" and side == "away":
        line = -line
    return CORE[market], line, side.capitalize()


def signals_of(canonical_results: Iterable[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """The signals the read kept, or None when it has none or they are damaged."""
    for result in canonical_results or []:
        kept = ((result or {}).get("context") or {}).get("pick_signals")
        if not isinstance(kept, Mapping):
            continue
        try:
            teams = {}
            for side in second.SIDES:
                team = kept["signals"][side]
                facts = {**team["facts"], **{name: {int(window): shown for window, shown in team["facts"][name].items()}
                                             for name in ("finishing", "keeping")}}  # JSON made the windows words
                teams[side] = {"values": {name: team["values"][name] for *_, name, _, _ in second.SIGNALS}, "facts": facts}
            strictness = kept.get("strictness")
            return {**kept, "signals": teams, "strictness": None if strictness is None else float(strictness)}
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            logger.warning("A read's pick signals are damaged (%s); its picks go by price", type(exc).__name__)
            return None
    return None


def _cards(quotes: List[first.Quote], market: Mapping[tuple, Mapping[str, Any]], told: Optional[Mapping[str, Any]]
           ) -> Tuple[Dict[tuple, Tuple[float, float]], Dict[str, Any]]:
    """Total cards' chances and typical odds. With a clearly strict referee the chance is the other bookmakers' average,
    moved as the parlays move it, and an Over has its reason; otherwise the market's chance, or that average where
    Pinnacle has no price."""
    lines: Dict[float, List[Tuple[float, float, float]]] = defaultdict(list)
    for (book, _, line), prices in first._offers(quotes, (CARDS,)).items():
        if book != first.PINNACLE and set(prices) == {"Over", "Under"}:
            both = prices["Over"], prices["Under"]
            lines[line].append((devig.proportional(list(both))[0], *both))
    strictness = (told or {}).get("strictness")
    strict = strictness is not None and strictness > LOWEST_STRICTNESS
    chances = {}
    for line, offers in lines.items():
        if len(offers) < MIN_BOOKS:
            continue
        over = first._mean([chance for chance, *_ in offers])
        if strict:
            over = first._sigmoid(first._logit(over) + first.CARD_WEIGHTS[0] + first.CARD_WEIGHTS[1] * strictness)
        elif (CARDS, line, "Over") in market:
            over = market[CARDS, line, "Over"]["chance"]
        chances[CARDS, line, "Over"] = over, statistics.median(price for _, price, _ in offers)
        chances[CARDS, line, "Under"] = 1 - over, statistics.median(price for *_, price in offers)
    if not strict:
        return chances, PRICE
    return chances, {"kind": "strict_referee", "referee": told.get("referee"), "referee_key": told.get("referee_key"),
                     "average": told.get("referee_average"), "league_average": told.get("league_cards"),
                     "matches": told.get("referee_matches"), "also": None}


def candidates(canonical_results: Iterable[Mapping[str, Any]], by_market: Mapping[str, List[dict]], *,
               signals: bool = True) -> List[dict]:
    """The read's bets the rule may pick, best first: ``{option, chance_moved, value, reason()}``, the value at the typical
    odds of the bookmakers but Pinnacle (the option's own typical price counts Pinnacle). ``by_market`` is
    ``recommendations.options`` of the same read."""
    canonical_results = list(canonical_results or [])
    quotes = _quotes(canonical_results)
    told = signals_of(canonical_results) if signals else None
    market = first.market_chances(quotes, BETS, least=MIN_BOOKS)
    scorelines = first.Scorelines.of(market) if told else None
    teams = told and told["signals"]
    moves = second.moves(teams) if scorelines else None
    cards, strict = _cards(quotes, market, told)

    def reason_of(key: tuple, chance: float) -> Dict[str, Any]:
        return second._reason(teams, lambda moves: scorelines.goals(key[0], moves), chance,
                              lambda moves: scorelines.chance(key, moves))

    found = []
    for option in (o for options in by_market.values() for o in options):
        key, reason = _key(option), lambda: PRICE
        priced = market.get(key)
        chance, typical = cards.get(key, (None, None)) if key[0] == CARDS else (priced["chance"], priced["typical"]) if priced \
            else (None, None)
        if chance is None or not MIN_PRICE <= typical <= MAX_PRICE:
            continue
        if key[0] == CARDS and key[2] == "Over":
            reason = lambda: strict  # noqa: E731
        elif key[0] in first.OTHER_BETS and scorelines:
            moved = scorelines.chance(key, moves)
            if moved is not None:
                chance, reason = moved, lambda key=key, moved=moved: reason_of(key, moved)  # noqa: E731
        if chance >= MIN_CHANCE:
            found.append({"option": option, "chance_moved": chance, "value": chance * typical, "reason": reason})
    return sorted(found, key=lambda one: (-one["value"], -one["chance_moved"]))


def picks(canonical_results: Iterable[Mapping[str, Any]], by_market: Mapping[str, List[dict]], *,
          keep: Optional[Callable[[dict], bool]] = None) -> Tuple[List[dict], bool]:
    """The read's picks, each its option with a ``reason``, best first, and whether there was any candidate. One bet a
    family, all able to win together, never the same bet twice; ``keep`` (D162) is asked only about a bet that fits."""
    canonical_results = list(canonical_results or [])
    try:
        return _picks(candidates(canonical_results, by_market), keep)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:  # damaged signals never cost the card its picks
        logger.warning("Spix's picks go by price alone for one read (%s)", type(exc).__name__)
        return _picks(candidates(canonical_results, by_market, signals=False), keep)


def _picks(pool: List[dict], keep: Optional[Callable[[dict], bool]]) -> Tuple[List[dict], bool]:
    kept: List[dict] = []
    for one in pool:
        option, others = one["option"], [k["option"] for k in kept]
        if len(kept) == MOST or (len(kept) >= ALWAYS and one["value"] < THIRD_VALUE):
            break
        if all(rec._family(o) != rec._family(option) and not rec.same_bet(o, option, halves=True) for o in others) \
                and rec._all_win_together_halves([*others, option]) and (keep is None or keep(option)):
            kept.append(one)
    return [{**one["option"], "reason": _rounded(one["reason"]())} for one in kept], bool(pool)


def _rounded(reason: Mapping[str, Any]) -> Dict[str, Any]:
    return {name: round(value, 2) if isinstance(value, float) and math.isfinite(value)
            else _rounded(value) if isinstance(value, Mapping) else value for name, value in reason.items()}
