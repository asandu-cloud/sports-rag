"""OddsPapi price history for past matches (tracker D158, plan ``2026-12-18-oddspapi-history-backfill``).

OddsPapi keeps every price change since 1 Jan 2026, free to read (``/v4/historical-odds``), for every market the new
list needs, halves as ``p1``/``p2``. Each match's history becomes the price table's rows: each bookmaker's last
active price before kickoff per outcome, in API-Football's bet ids and words, so ``new_markets.options`` reads both
files alike. Asian handicaps keep the market's (home side's) handicap on both sides, as API-Football stores them.
"""
from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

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
FINISHED = ("FT", "AET", "PEN")
ANCHOR = date(2026, 1, 1)  # OddsPapi keeps nothing earlier; windows are counted from here
FIXTURES = "/v4/fixtures"
SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (fixture_id INTEGER PRIMARY KEY, oddspapi_id TEXT NOT NULL, league TEXT NOT NULL,
    kickoff_utc TEXT NOT NULL, home TEXT, away TEXT);
CREATE TABLE IF NOT EXISTS windows (league TEXT NOT NULL, start TEXT NOT NULL, end TEXT NOT NULL,
    listed_at TEXT NOT NULL, found INTEGER NOT NULL, PRIMARY KEY (league, start));
CREATE TABLE IF NOT EXISTS prices (fixture_id INTEGER NOT NULL, book TEXT NOT NULL, bet_id INTEGER NOT NULL,
    selection TEXT NOT NULL, line REAL, price REAL NOT NULL, updated_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS prices_fixture ON prices (fixture_id);
CREATE TABLE IF NOT EXISTS done (fixture_id INTEGER PRIMARY KEY, status TEXT NOT NULL, rows INTEGER NOT NULL,
    done_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS billable (month TEXT PRIMARY KEY, used INTEGER NOT NULL);
"""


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


def _utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def our_fixtures(since: str, until: str, *, gate=None, session_factory=None) -> List[Dict[str, Any]]:
    """Finished matches of the competitions OddsPapi carries, kickoff from ``since`` through ``until`` (dates),
    ``{fixture_id, league, kickoff, home, away}``; one short read of the platform database inside the gate."""
    from sqlalchemy import select
    from sqlalchemy.orm import aliased

    from ..db import get_sessionmaker
    from ..models import Competition, Fixture, Team
    from .refresh_coordination import data_access

    start = datetime.fromisoformat(since).replace(tzinfo=timezone.utc)
    end = datetime.fromisoformat(until).replace(tzinfo=timezone.utc) + timedelta(days=1)
    home, away = aliased(Team), aliased(Team)
    with (gate or data_access)(), (session_factory or get_sessionmaker())() as session:
        found = session.execute(
            select(Fixture.api_football_id, Competition.code, Fixture.kickoff_utc, home.name, away.name)
            .join(Competition, Competition.id == Fixture.competition_id)
            .join(home, home.id == Fixture.home_team_id).join(away, away.id == Fixture.away_team_id)
            .where(Competition.code.in_(sorted(oddspapi.TOURNAMENTS)), Fixture.status.in_(FINISHED),
                   Fixture.kickoff_utc >= start, Fixture.kickoff_utc < end)
            .order_by(Fixture.kickoff_utc, Fixture.api_football_id)).all()
    return [{"fixture_id": fid, "league": code, "kickoff": _utc(kickoff), "home": h, "away": a}
            for fid, code, kickoff, h, a in found]


def _window(kickoff: datetime, days: int) -> Tuple[str, str, str]:
    """(window start date, OddsPapi ``from``, ``to``): windows of ``days`` counted from ``ANCHOR``, padded a day."""
    start = ANCHOR + timedelta(days=((kickoff.date() - ANCHOR).days // days) * days)
    return (start.isoformat(), (start - timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z"),
            (start + timedelta(days=days + 1)).strftime("%Y-%m-%dT00:00:00Z"))


def _used(conn: sqlite3.Connection, month: str) -> int:
    row = conn.execute("SELECT used FROM billable WHERE month = ?", (month,)).fetchone()
    return row[0] if row else 0


def match(conn: sqlite3.Connection, client, fixtures: Iterable[Mapping[str, Any]], *, cap: int, window_days: int = 7,
          now: Optional[datetime] = None) -> Dict[str, Any]:
    """Find each fixture's OddsPapi id: one ``/v4/fixtures`` list per competition and window not listed before,
    each new list counted against this month's ``cap`` before it is asked (an answer already cached costs
    nothing). A window is listed only once it is over. A fixture is matched only when ``oddspapi.match_fixtures``
    finds exactly one; the rest are counted."""
    now = now or datetime.now(timezone.utc)
    month = now.strftime("%Y-%m")
    groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for f in fixtures:
        if f["league"] not in oddspapi.TOURNAMENTS:
            continue
        start, frm, to = _window(f["kickoff"], window_days)
        groups.setdefault((f["league"], start), {"from": frm, "to": to, "fixtures": []})["fixtures"].append(f)
    listed = {tuple(r) for r in conn.execute("SELECT league, start FROM windows")}
    out = {"listed": 0, "matched": 0, "unmatched": 0, "failed": 0, "waiting": 0, "stopped_at_cap": False}
    for (league, start), group in sorted(groups.items(), key=lambda g: (g[0][1], g[0][0])):
        if (league, start) in listed:
            continue
        if oddspapi.utc(group["to"]) > now:  # still running: listed once over, so no later match is left out
            out["waiting"] += 1
            continue
        params = {"tournamentId": oddspapi.TOURNAMENTS[league], "from": group["from"], "to": group["to"]}
        billable = not client.cached(FIXTURES, **params)
        if billable and _used(conn, month) >= cap:
            out["stopped_at_cap"] = True
            break
        try:
            theirs = client.get(FIXTURES, **params)
        except oddspapi.OddsPapiError:
            out["failed"] += 1
            continue
        finally:
            if billable:
                with conn:
                    conn.execute("INSERT INTO billable VALUES (?, 1) ON CONFLICT(month) DO UPDATE SET used = used + 1",
                                 (month,))
        theirs = theirs if isinstance(theirs, list) else []
        found = oddspapi.match_fixtures(group["fixtures"], theirs)
        with conn:
            conn.executemany("INSERT OR REPLACE INTO matches VALUES (?, ?, ?, ?, ?, ?)",
                             [(f["fixture_id"], str(found[f["fixture_id"]]), league, f["kickoff"].isoformat(),
                               f["home"], f["away"]) for f in group["fixtures"] if f["fixture_id"] in found])
            conn.execute("INSERT INTO windows VALUES (?, ?, ?, ?, ?)",
                         (league, start, group["to"], now.isoformat(), len(theirs)))
        out["listed"] += 1
        out["matched"] += len(found)
        out["unmatched"] += len(group["fixtures"]) - len(found)
    return out


HISTORY = "/v4/historical-odds"
FOUR = ("pinnacle", "bet365.es", "1xbet", "williamhill")
# The six that answered on the first 488 priced matches (20 Dec): Bet365 (ES) and Marathonbet returned nothing.
ANSWERING = ("pinnacle", "1xbet", "williamhill", "sbobet", "dafabet", "betano")
DEFAULT_PATH = oddspapi.CACHE.parent / "oddspapi_history.sqlite3"
LISTS = oddspapi.CACHE / "history-lists"  # the fixture lists only; price histories are never cached


def NOW() -> datetime:
    return datetime.now(timezone.utc)


def book_groups(books: str) -> List[List[str]]:
    """Pinnacle alone, the others three a request (OddsPapi's limit), as ``oddspapi.histories`` asks; "answering" puts
    the six that answer three a request with Pinnacle in the first (no history is cached here), two requests a match."""
    if books == "answering":
        return [list(ANSWERING[i:i + 3]) for i in range(0, len(ANSWERING), 3)]
    slugs = FOUR if books == "four" else tuple(oddspapi.BOOKS.values())
    others = sorted(set(slugs) - {"pinnacle"}, key=slugs.index)
    return [["pinnacle"]] + [others[i:i + 3] for i in range(0, len(others), 3)]


def _history(client, odds_id: str, groups: List[List[str]]) -> Optional[Dict[str, Any]]:
    """``{slug: body}`` from ``client.fresh``; None when OddsPapi has no history for any group (404 NOT_FOUND)."""
    bodies, missing = {}, 0
    for group in groups:
        try:
            body = client.fresh(HISTORY, fixtureId=odds_id, bookmakers=",".join(group))
        except oddspapi.OddsPapiError as exc:
            if exc.code != "NOT_FOUND":
                raise
            missing += 1
            continue
        bodies.update({slug: body if isinstance(body, dict) else {} for slug in group})
    return None if missing == len(groups) else bodies


def run(conn: sqlite3.Connection, client, fixtures: List[Mapping[str, Any]], catalogue: Mapping[str, tuple], *,
        cap: int, window_days: int = 7, books: str = "all", limit: Optional[int] = None,
        leagues: Optional[Sequence[str]] = None, now: Optional[datetime] = None, log=print) -> Dict[str, Any]:
    """List, then fetch each matched match not done yet: its rows and its ``done`` line in one transaction, a count
    line every 50 matches. An error answer other than "no history" stops the run (raised) after what is saved.
    ``leagues`` keeps only those competitions' matches, and lists nothing for the others."""
    now = now or NOW()
    if leagues is not None:
        fixtures = [f for f in fixtures if f["league"] in leagues]
    out = {**match(conn, client, fixtures, cap=cap, window_days=window_days, now=now),
           "priced": 0, "no_history": 0, "rows": 0}
    done = {r[0] for r in conn.execute("SELECT fixture_id FROM done")}
    wanted = {f["fixture_id"] for f in fixtures}
    todo = [(fid, oid, kickoff) for fid, oid, kickoff in
            conn.execute("SELECT fixture_id, oddspapi_id, kickoff_utc FROM matches ORDER BY kickoff_utc, fixture_id")
            if fid in wanted and fid not in done]
    groups = book_groups(books)
    for n, (fixture_id, odds_id, kickoff) in enumerate(todo[:limit] if limit is not None else todo, 1):
        bodies = _history(client, odds_id, groups)
        found = rows(bodies or {}, catalogue, datetime.fromisoformat(kickoff))
        status = "no_history" if bodies is None else "priced"
        with conn:
            conn.executemany("INSERT INTO prices VALUES (?, ?, ?, ?, ?, ?, ?)", [(fixture_id, *r) for r in found])
            conn.execute("INSERT INTO done VALUES (?, ?, ?, ?)", (fixture_id, status, len(found), NOW().isoformat()))
        out[status] += 1
        out["rows"] += len(found)
        if n % 50 == 0:
            log(f"[oddspapi-history] {n} of {len(todo)}: priced {out['priced']}, no history {out['no_history']}, "
                f"rows {out['rows']}, billable this month {_used(conn, now.strftime('%Y-%m'))}")
    out["billable_used"] = _used(conn, now.strftime("%Y-%m"))
    return out


def make_client(key: str, cap: int):
    """A client whose fixture lists are cached apart; its own budget leaves the month's cap to ``match``."""
    client = oddspapi.OddsPapiClient(key, LISTS, compress=True)
    client.budget = client._usage()["billable"] + cap
    return client


def load_catalogue() -> Optional[Dict[str, tuple]]:
    """The market list from a cached ``/v4/markets`` answer (the price confirmation's or the studies'); None if none
    is cached, so the run never pays for it unasked."""
    for folder in (oddspapi.CACHE / "confirmation", oddspapi.CACHE):
        if folder.is_dir():
            client = oddspapi.OddsPapiClient("", folder)
            if client.cached("/v4/markets"):
                return catalogue(client.get("/v4/markets"))
    return None


def open_store(path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=10)
    conn.executescript(SCHEMA)
    return conn
