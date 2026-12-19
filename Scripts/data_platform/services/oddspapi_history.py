"""OddsPapi price history for past matches (tracker D158, plan ``2026-12-18-oddspapi-history-backfill``).

OddsPapi keeps every price change since 1 Jan 2026, free to read (``/v4/historical-odds``), for every market the new
list needs, halves as ``p1``/``p2``. Each match's history becomes the price table's rows: each bookmaker's last
active price before kickoff per outcome, in API-Football's bet ids and words, so ``new_markets.options`` reads both
files alike. Asian handicaps keep the market's (home side's) handicap on both sides, as API-Football stores them.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .. import oddspapi

# (OddsPapi market type, period) -> API-Football bet id.
MARKETS: Dict[Tuple[str, str], int] = {
    ("1x2", "fulltime"): 1, ("1x2", "p1"): 13, ("1x2", "p2"): 3,
    ("doublechance", "fulltime"): 12,
    ("totals", "fulltime"): 5, ("totals", "p1"): 6, ("totals", "p2"): 26,
    ("teamtotals-team1", "fulltime"): 16, ("teamtotals-team2", "fulltime"): 17,
    ("teamtotals-team1", "p1"): 105, ("teamtotals-team2", "p1"): 106,
    ("teamtotals-team1", "p2"): 107, ("teamtotals-team2", "p2"): 108,
    ("highestscoringh", "fulltime"): 11,
    ("bothteamsscore", "fulltime"): 8, ("bothteamsscore", "p1"): 34, ("bothteamsscore", "p2"): 35,
    ("spreads", "fulltime"): 4, ("spreads", "p1"): 19,
    ("totals-corners", "fulltime"): 45,
    ("teamtotals-corners-team1", "fulltime"): 57, ("teamtotals-corners-team2", "fulltime"): 58,
    ("spreads-corners", "fulltime"): 56,
    ("totals-bookings", "fulltime"): 80,
}
_RESULT = {"1": "Home", "X": "Draw", "2": "Away"}
_SELECTIONS = {"1x2": _RESULT, "doublechance": {"1X": "Home/Draw", "12": "Home/Away", "2X": "Draw/Away"},
               "highestscoringh": {"1st": "1st Half", "X": "Draw", "2nd": "2nd Half"},
               "bothteamsscore": {"Yes": "Yes", "No": "No"}, "spreads": {"1": "Home", "2": "Away"},
               "spreads-corners": {"1": "Home", "2": "Away"}}
_OVER_UNDER = {"Over": "Over", "Under": "Under"}
_NO_LINE = {"1x2", "doublechance", "highestscoringh", "bothteamsscore"}
BOOK_NAMES = {slug: name for name, slug in oddspapi.BOOKS.items()}


def catalogue(markets: Iterable[Mapping[str, Any]]) -> Dict[str, Tuple[int, Dict[str, str], Optional[float]]]:
    """``{market id: (bet id, {outcome id: API-Football selection}, line)}`` for football's markets in ``MARKETS``."""
    out = {}
    for m in markets or []:
        if m.get("sportId") != 10 or m.get("playerProp"):
            continue
        kind = m.get("marketType")
        bet_id = MARKETS.get((kind, m.get("period")))
        if bet_id is None:
            continue
        names = _SELECTIONS.get(kind, _OVER_UNDER)
        selections = {str(o["outcomeId"]): names[o["outcomeName"]] for o in m.get("outcomes") or []
                      if o.get("outcomeName") in names}
        line = None if kind in _NO_LINE else float(m["handicap"]) + 0.0
        out[str(m["marketId"])] = (bet_id, selections, line)
    return out


def rows(bodies: Mapping[str, Any], catalogue: Mapping[str, tuple], kickoff: datetime) -> List[tuple]:
    """``(book, bet id, selection, line, price, updated_at)``: each bookmaker's last active price strictly before
    kickoff for every outcome of a catalogue market (a suspension as the last entry means no price)."""
    out = []
    for slug, body in sorted(bodies.items()):
        markets = ((((body or {}).get("bookmakers") or {}).get(slug) or {}).get("markets") or {})
        for market_id in sorted(markets, key=str):
            known = catalogue.get(str(market_id))
            if known is None:
                continue
            bet_id, selections, line = known
            for outcome_id in sorted((markets[market_id].get("outcomes") or {}), key=str):
                selection = selections.get(str(outcome_id))
                if selection is None:
                    continue
                found = oddspapi.last_before(oddspapi.series(body, slug, str(market_id), str(outcome_id)), kickoff)
                if found:
                    when, price = found
                    out.append((BOOK_NAMES.get(slug, slug), bet_id, selection, line, price, when.isoformat()))
    return out
