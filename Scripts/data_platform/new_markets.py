"""The new markets (tracker D158, design ``docs/superpowers/specs/2026-12-17-new-markets-design.md``): the catalogue
of bets priced from the bookmakers only, behind ``SPIX_NEW_MARKETS``.

Each market is one API-Football bet id. A raw bookmaker row (``price_table.parse`` splits its value) becomes an option
in the card's shape, and an option maps back to the bet the price table stores, so the reel, the dashboard and the
tracker grade it with ``market_results.grade``. Handicap bets carry API-Football's "Away −1" meaning the away side
gets +1, so the away side's line is flipped both ways, as ``odds_provider`` does for bet 4.
"""
from __future__ import annotations

import statistics
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

try:
    from rag_ingest.core import engine_switches
except ImportError:  # run from the repo root (the jobs, the website): Scripts is a package there
    from Scripts.rag_ingest.core import engine_switches

SWITCH = "SPIX_NEW_MARKETS"

OVER_UNDER = ("over", "under")
RESULT = ("home", "draw", "away")
MARKETS: Dict[str, Dict[str, Any]] = {
    "cards": {"bet_id": 80, "family": "cards", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "cards_spreads": {"bet_id": 81, "family": "cards", "sides": ("home", "away"), "has_line": True, "kind": "handicap"},
    "home_cards": {"bet_id": 82, "family": "cards", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "away_cards": {"bet_id": 83, "family": "cards", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "home_goals": {"bet_id": 16, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "away_goals": {"bet_id": 17, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "h1_goals": {"bet_id": 6, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "h2_goals": {"bet_id": 26, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "home_corners": {"bet_id": 57, "family": "corners", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "away_corners": {"bet_id": 58, "family": "corners", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "corners_spreads": {"bet_id": 56, "family": "corners", "sides": ("home", "away"), "has_line": True,
                        "kind": "handicap"},
    "h1_moneyline": {"bet_id": 13, "family": "result", "sides": RESULT, "has_line": False, "kind": "three_way"},
    "h2_moneyline": {"bet_id": 3, "family": "result", "sides": RESULT, "has_line": False, "kind": "three_way"},
    "double_chance": {"bet_id": 12, "family": "result", "sides": ("home_draw", "home_away", "draw_away"),
                      "has_line": False, "kind": "double_chance"},
}
# Out since the owner's list of 21 Dec: never offered again, but a read or a tracked leg from before still maps back to
# its bet (``bet_of``) and its words (``label``), so it keeps grading.
RETIRED: Dict[str, Dict[str, Any]] = {
    "h1_home_goals": {"bet_id": 105, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "h1_away_goals": {"bet_id": 106, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "h2_home_goals": {"bet_id": 107, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "h2_away_goals": {"bet_id": 108, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "highest_half": {"bet_id": 11, "family": "goals", "sides": ("first", "second", "equal"), "has_line": False,
                     "kind": "three_way"},
    "h1_spreads": {"bet_id": 19, "family": "handicap", "sides": ("home", "away"), "has_line": True,
                   "kind": "handicap"},
    "h1_btts": {"bet_id": 34, "family": "btts", "sides": ("yes", "no"), "has_line": False, "kind": "two_way"},
    "h2_btts": {"bet_id": 35, "family": "btts", "sides": ("yes", "no"), "has_line": False, "kind": "two_way"},
}
BET_IDS = frozenset(spec["bet_id"] for spec in MARKETS.values())
BY_BET = {spec["bet_id"]: name for name, spec in MARKETS.items()}
FAMILY = {"moneyline": "result", "goals": "goals", "btts": "btts", "spreads": "handicap", "corners": "corners",
          **{name: spec["family"] for name, spec in {**RETIRED, **MARKETS}.items()}}
WIDE_ORDER: Tuple[str, ...] = (
    "moneyline", "double_chance", "goals", "btts", "spreads", "corners",
    "home_goals", "away_goals", "h1_goals", "h2_goals", "h1_moneyline", "h2_moneyline",
    "home_corners", "away_corners", "corners_spreads", "cards", "cards_spreads", "home_cards", "away_cards")

# Raw selection (as the price table stores it) -> side, per kind of market, and back.
_RAW = {"total": {"Over": "over", "Under": "under"},
        "three_way": {"Home": "home", "Draw": "draw", "Away": "away"},
        "two_way": {"Yes": "yes", "No": "no"},
        "handicap": {"Home": "home", "Away": "away"},
        "double_chance": {"Home/Draw": "home_draw", "Home/Away": "home_away", "Draw/Away": "draw_away"}}
_HALVES_RAW = {"1st Half": "first", "2nd Half": "second", "Draw": "equal"}


def enabled() -> bool:
    """The switch as it is now (accepted ``off`` and ``on``; anything else is ``off``)."""
    return engine_switches.value(SWITCH) == "on"


def recorded(canonical_results: Iterable[Mapping[str, Any]]) -> bool:
    """Whether the read recorded ``SPIX_NEW_MARKETS=on`` in any result's switches; a read from before has none."""
    for result in canonical_results or []:
        switches = ((result or {}).get("context") or {}).get("engine_switches") or {}
        if SWITCH in switches:
            return switches[SWITCH] == "on"
    return False


def spec_of(market: str) -> Dict[str, Any]:
    """A market of the catalogue, or one retired on 21 Dec (for what was stored before)."""
    return MARKETS[market] if market in MARKETS else RETIRED[market]


def raw_sides(bet_id: int) -> Optional[Mapping[str, str]]:
    """``{the feed's selection: side}`` of one of the catalogue's bets, or None."""
    name = BY_BET.get(bet_id)
    if name is None:
        return None
    return _RAW[MARKETS[name]["kind"]]


def side_of(bet_id: int, selection: str) -> Optional[str]:
    """The side a raw selection names in one of the catalogue's bets; None for anything else."""
    sides = raw_sides(bet_id)
    return sides.get(str(selection).strip()) if sides else None


def option_of(bet_id: int, selection: str, line: Optional[float]) -> Optional[Dict[str, Any]]:
    """``{market, side, line}`` for one stored row, the away handicap flipped to the line that side gets."""
    side = side_of(bet_id, selection)
    if side is None:
        return None
    market = BY_BET[bet_id]
    if not MARKETS[market]["has_line"]:
        line = None
    elif MARKETS[market]["kind"] == "handicap" and side == "away" and line is not None:
        line = -line
    return {"market": market, "side": side, "line": line}


def bet_of(option: Mapping[str, Any]) -> Tuple[int, str, Optional[float]]:
    """The bet id, raw selection and line as the price table stores the option's bet (away handicap flipped back)."""
    market, side, line = option["market"], option["side"], option.get("line")
    spec = spec_of(market)
    raw = {v: k for k, v in (_HALVES_RAW if spec["bet_id"] == 11 else _RAW[spec["kind"]]).items()}[side]
    if not spec["has_line"]:
        return spec["bet_id"], raw, None
    line = float(line)
    if spec["kind"] == "handicap" and side == "away":
        line = -line
    return spec["bet_id"], raw, line


def _signed(line: float) -> str:
    return f"{'−' if line < 0 else '+'}{abs(line):g}"


_HALF = {"h1": "first", "h2": "second"}


def label(market: str, side: str, line: Optional[float], home: str, away: str) -> str:
    """The option in plain words, as the card shows it."""
    team = {"home": home, "away": away}
    half = _HALF.get(market[:2])
    tail = f" in the {half} half" if half else ""
    base = market[3:] if half else market
    if market == "cards":
        return f"{side.capitalize()} {line:g} cards"
    if market in ("home_cards", "away_cards"):
        return f"{team[market[:4]]} {side} {line:g} cards"
    if market == "cards_spreads":
        return f"{team[side]} {_signed(line)} cards"
    if base == "goals":
        return f"{side.capitalize()} {line:g} goals{tail}"
    if base in ("home_goals", "away_goals"):
        return f"{team[base[:4]]} {side} {line:g} goals{tail}"
    if market in ("home_corners", "away_corners"):
        return f"{team[market[:4]]} {side} {line:g} corners"
    if market == "corners_spreads":
        return f"{team[side]} {_signed(line)} corners"
    if base == "spreads":
        return f"{team[side]} {_signed(line)}{tail}"
    if base == "btts":
        return ("Both teams to score" if side == "yes" else "Not both teams to score") + tail
    if base == "moneyline":
        return f"{half.capitalize()} half drawn" if side == "draw" else f"{team[side]} to win the {half} half"
    if market == "double_chance":
        return {"home_draw": f"{home} or draw", "home_away": f"{home} or {away}", "draw_away": f"{away} or draw"}[side]
    if market == "highest_half":
        return {"first": "More goals in the first half", "second": "More goals in the second half",
                "equal": "Same goals in each half"}[side]
    raise ValueError(f"not a new market: {market!r}")


_FLIP_MARKET = {"home_goals": "away_goals", "h1_home_goals": "h1_away_goals", "h2_home_goals": "h2_away_goals",
                "home_corners": "away_corners", "home_cards": "away_cards"}
_FLIP_MARKET.update({v: k for k, v in _FLIP_MARKET.items()})
_FLIP_SIDE = {"home": "away", "away": "home", "home_draw": "draw_away", "draw_away": "home_draw"}


def flip(option: Mapping[str, Any]) -> Dict[str, Any]:
    """The same bet with home and away swapped, as ``{market, side, line}``: a team's total becomes the other side's
    total, a result, handicap or double chance its other side (a handicap keeps the line its side gets). Markets of
    both teams (match and half totals, both teams to score, total cards) are unchanged."""
    market, side = option["market"], option["side"]
    return {"market": _FLIP_MARKET.get(market, market), "side": _FLIP_SIDE.get(side, side), "line": option.get("line")}


def from_view(option: Mapping[str, Any], view: str) -> Dict[str, Any]:
    """Tonight's bet as the home team sees it (``view="home"``) or flipped for a past match the team played away."""
    if view == "home":
        return {"market": option["market"], "side": option["side"], "line": option.get("line")}
    if view == "away":
        return flip(option)
    raise ValueError(f"view is home or away, not {view!r}")


def rows_from_result(canonical_results: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The rows a read's ``priced_markets`` result keeps (task 3); [] when the read has none."""
    for result in canonical_results or []:
        if ((result or {}).get("market") or {}).get("key") == "priced_markets":
            return list(((result.get("context") or {}).get("priced_rows")) or [])
    return []


def _power(prices: List[float], total: float) -> List[float]:
    """Power margin removal to a chosen sum: 1 for a market's exclusive sides, 2 for double chance (each match
    outcome sits in two of its three sides)."""
    from .devig import _bisect

    implied = [1 / p for p in prices]
    k = _bisect(lambda k: sum(q ** k for q in implied) - total, 1e-6, 50.0)
    fair = [q ** k for q in implied]
    return [q * total / sum(fair) for q in fair]


def _half(line: Optional[float]) -> bool:
    return line is not None and abs(abs(float(line)) % 1 - 0.5) < 1e-9


def options(rows: Iterable[Mapping[str, Any]], *, home: str, away: str) -> Dict[str, List[Dict[str, Any]]]:
    """Every option of each new market the rows price, in today's option shape: lines ascending (a handicap by the
    home side's line, each side with its own), sides in the catalogue's order. A line is kept only when at least
    ``fair_prices.MIN_BOOKS`` bookmakers price all its sides; half lines only."""
    from . import fair_prices
    from .recommendations import LONG_SHOT

    # market -> stored line -> bookmaker -> side -> best price; market -> bookmaker -> [(side, own line, price)]
    lines: Dict[str, Dict[Any, Dict[str, Dict[str, float]]]] = {}
    books: Dict[str, Dict[str, List[tuple]]] = {}
    for r in rows or []:
        option = option_of(r.get("bet_id"), r.get("selection"), r.get("line"))
        try:
            price = float(r.get("price"))
        except (TypeError, ValueError):
            continue
        if option is None or price < 1.01:
            continue
        market, side = option["market"], option["side"]
        spec = MARKETS[market]
        stored = None if not spec["has_line"] else float(r["line"])
        if spec["has_line"] and not _half(stored):
            continue
        book = str(r.get("bookmaker") or "")
        sides = lines.setdefault(market, {}).setdefault(stored, {}).setdefault(book, {})
        sides[side] = max(price, sides.get(side, 0.0))
        books.setdefault(market, {}).setdefault(book, []).append((side, option["line"], price))
    found: Dict[str, List[Dict[str, Any]]] = {}
    for market in MARKETS:
        spec, out = MARKETS[market], []
        total = 2.0 if spec["kind"] == "double_chance" else 1.0
        for stored in sorted(lines.get(market, {}), key=lambda line: -1e9 if line is None else line):
            full = [quotes for quotes in lines[market][stored].values() if all(s in quotes for s in spec["sides"])]
            if len(full) < fair_prices.MIN_BOOKS:
                continue
            fair = [_power([quotes[s] for s in spec["sides"]], total) for quotes in full]
            entries = []
            for index, side in enumerate(spec["sides"]):
                line = -stored if spec["kind"] == "handicap" and side == "away" else stored
                price = fair_prices.typical_price(books[market], market, side, line)
                if price is None:
                    break
                chance = statistics.median(f[index] for f in fair)
                entries.append({"market": market, "side": side, "line": line,
                                "label": label(market, side, line, home, away), "chance": chance,
                                "typical_price": price, "long_shot": chance < LONG_SHOT})
            else:
                out.extend(entries)
        if out:
            found[market] = out
    return found
