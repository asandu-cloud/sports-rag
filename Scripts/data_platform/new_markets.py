"""The new markets (tracker D158, design ``docs/superpowers/specs/2026-12-17-new-markets-design.md``): the catalogue
of bets priced from the bookmakers only, behind ``SPIX_NEW_MARKETS``.

Each market is one API-Football bet id. A raw bookmaker row (``price_table.parse`` splits its value) becomes an option
in the card's shape, and an option maps back to the bet the price table stores, so the reel, the dashboard and the
tracker grade it with ``market_results.grade``. Handicap bets carry API-Football's "Away −1" meaning the away side
gets +1, so the away side's line is flipped both ways, as ``odds_provider`` does for bet 4.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from rag_ingest.core import engine_switches

SWITCH = "SPIX_NEW_MARKETS"

OVER_UNDER = ("over", "under")
RESULT = ("home", "draw", "away")
MARKETS: Dict[str, Dict[str, Any]] = {
    "cards": {"bet_id": 80, "family": "cards", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "home_goals": {"bet_id": 16, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "away_goals": {"bet_id": 17, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "h1_goals": {"bet_id": 6, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "h2_goals": {"bet_id": 26, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "h1_home_goals": {"bet_id": 105, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "h1_away_goals": {"bet_id": 106, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "h2_home_goals": {"bet_id": 107, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "h2_away_goals": {"bet_id": 108, "family": "goals", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "highest_half": {"bet_id": 11, "family": "goals", "sides": ("first", "second", "equal"), "has_line": False,
                     "kind": "three_way"},
    "home_corners": {"bet_id": 57, "family": "corners", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "away_corners": {"bet_id": 58, "family": "corners", "sides": OVER_UNDER, "has_line": True, "kind": "total"},
    "corners_spreads": {"bet_id": 56, "family": "corners", "sides": ("home", "away"), "has_line": True,
                        "kind": "handicap"},
    "h1_moneyline": {"bet_id": 13, "family": "result", "sides": RESULT, "has_line": False, "kind": "three_way"},
    "h2_moneyline": {"bet_id": 3, "family": "result", "sides": RESULT, "has_line": False, "kind": "three_way"},
    "double_chance": {"bet_id": 12, "family": "result", "sides": ("home_draw", "home_away", "draw_away"),
                      "has_line": False, "kind": "double_chance"},
    "h1_spreads": {"bet_id": 19, "family": "handicap", "sides": ("home", "away"), "has_line": True,
                   "kind": "handicap"},
    "h1_btts": {"bet_id": 34, "family": "btts", "sides": ("yes", "no"), "has_line": False, "kind": "two_way"},
    "h2_btts": {"bet_id": 35, "family": "btts", "sides": ("yes", "no"), "has_line": False, "kind": "two_way"},
}
BET_IDS = frozenset(spec["bet_id"] for spec in MARKETS.values())
BY_BET = {spec["bet_id"]: name for name, spec in MARKETS.items()}
FAMILY = {"moneyline": "result", "goals": "goals", "btts": "btts", "spreads": "handicap", "corners": "corners",
          **{name: spec["family"] for name, spec in MARKETS.items()}}
WIDE_ORDER: Tuple[str, ...] = (
    "moneyline", "double_chance", "goals", "btts", "spreads", "corners",
    "home_goals", "away_goals", "h1_goals", "h2_goals", "h1_home_goals", "h1_away_goals", "h2_home_goals",
    "h2_away_goals", "highest_half", "h1_moneyline", "h2_moneyline", "h1_spreads", "h1_btts", "h2_btts",
    "home_corners", "away_corners", "corners_spreads", "cards")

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


def _raw_sides(bet_id: int) -> Optional[Mapping[str, str]]:
    name = BY_BET.get(bet_id)
    if name is None:
        return None
    return _HALVES_RAW if bet_id == 11 else _RAW[MARKETS[name]["kind"]]


def side_of(bet_id: int, selection: str) -> Optional[str]:
    """The side a raw selection names in one of the catalogue's bets; None for anything else."""
    sides = _raw_sides(bet_id)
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
    spec = MARKETS[market]
    raw = {v: k for k, v in _raw_sides(spec["bet_id"]).items()}[side]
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
