"""New-markets bench (D158, plan 2026-12-18-new-markets-bench task 1): 2026's bets with their market chance and result.

Every calendar-2026 league match in the bench's file that football-data links to an API-Football fixture
(``fixture_api_id``) and that the price table or the OddsPapi backfill priced: each new-market option the card would
build from those prices (``new_markets.options``: power margin removal, the median of at least two bookmakers, half
lines only), the price table winning where both priced a match (as ``priced_markets_store``). The result is graded by
``market_results.grade`` on football-data's own facts (``match_fields``): the score, the half-time score, corners, and
cards on Spix's count (a yellow 1, a red 2). A bet that settles void, or that the grader cannot settle, is left out.

Football-data counts a second yellow as a yellow and a red, so a sent-off player can count 4 where Spix's own count
stops at 3; ``agreement`` measures how often that changes a cards result against the price table's grades.
"""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional

from .. import new_markets
from ..services import market_results, oddspapi_history, price_table, priced_markets_store
from .history import BENCH_DB, connect

SINCE = "2026-01-01"
COLUMNS = ("id", "date", "competition", "fixture_api_id", "fthg", "ftag", "hthg", "htag", "hc", "ac", "hy", "ay",
           "hr", "ar")


class Bet(NamedTuple):
    match_id: int
    date: str
    competition: str
    market: str
    side: str
    line: Optional[float]
    chance: float
    typical_price: float
    result: str  # "won" or "lost"


def load(path: Path = BENCH_DB, *, since: str = SINCE) -> List[Dict[str, Any]]:
    """The bench file's linked league matches from ``since`` with their scores, half-time scores, corners and cards."""
    with closing(connect(path)) as conn:
        rows = conn.execute(
            "SELECT id, match_date, competition, fixture_api_id, fthg, ftag, hthg, htag, hc, ac, hy, ay, hr, ar"
            " FROM matches WHERE match_date >= ? AND fixture_api_id IS NOT NULL AND fthg IS NOT NULL"
            " AND ftag IS NOT NULL ORDER BY match_date, id", (since,)).fetchall()
    return [dict(zip(COLUMNS, row)) for row in rows]


def _pair(row: Mapping[str, Any], home: str, away: str):
    return (row[home], row[away]) if row.get(home) is not None and row.get(away) is not None else None


def match_fields(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Football-data's facts in the grader's fields; a fact football-data lacks is left out."""
    fields: Dict[str, Any] = {"status": "FT", "home_goals": row["fthg"], "away_goals": row["ftag"]}
    for key, home, away in (("ht", "hthg", "htag"), ("corners", "hc", "ac")):
        found = _pair(row, home, away)
        if found:
            fields[key] = found
    if all(row.get(k) is not None for k in ("hy", "ay", "hr", "ar")):
        fields["cards"] = (row["hy"] + 2 * row["hr"], row["ay"] + 2 * row["ar"])
    return fields


def bets(rows: Iterable[Mapping[str, Any]], *, price_table_path: Path = price_table.DEFAULT_PATH,
         oddspapi_path: Path = oddspapi_history.DEFAULT_PATH, since: str = SINCE) -> List[Bet]:
    rows = [r for r in rows if r["date"] >= since and r.get("fixture_api_id") is not None]
    from_table = priced_markets_store._price_table_rows(price_table_path)
    from_papi = priced_markets_store._oddspapi_rows(oddspapi_path)
    out: List[Bet] = []
    for row in rows:
        source = from_table.get(row["fixture_api_id"]) or from_papi.get(row["fixture_api_id"])
        if not source:
            continue
        fields = match_fields(row)
        for market, options in new_markets.options(source["rows"], home="Home", away="Away").items():
            for option in options:
                result = market_results.grade(*new_markets.bet_of(option), None, fields)
                if result in ("won", "lost"):
                    out.append(Bet(row["id"], row["date"], row["competition"], market, option["side"],
                                   option["line"], option["chance"], option["typical_price"], result))
    return out


def agreement(found: Iterable[Bet], price_table_path: Path, rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """How often football-data's grade matches the price table's own, on the bets both settle: ``{compared, differ,
    by_market: {market: (compared, differ)}}``. ``rows`` (``load``'s) give each bet's fixture."""
    tables = priced_markets_store._price_table_rows(price_table_path)
    fixture_of = {r["id"]: r["fixture_api_id"] for r in rows}
    compared, differ, by_market = 0, 0, {}
    for bet in found:
        fixture = fixture_of.get(bet.match_id)
        stored = (tables.get(fixture) or {}).get("results", {}).get(
            new_markets.bet_of({"market": bet.market, "side": bet.side, "line": bet.line}))
        if stored not in ("won", "lost"):
            continue
        compared += 1
        differ += stored != bet.result
        seen = by_market.setdefault(bet.market, [0, 0])
        seen[0] += 1
        seen[1] += stored != bet.result
    return {"compared": compared, "differ": differ, "by_market": {m: tuple(v) for m, v in by_market.items()}}
