"""The Fixtures tab's prices (tracker D144), read from the odds archive (``Index/odds_archive/odds.sqlite3``).

Each match's last archived update before kickoff gives the row's result prices: the middle (median) price across
bookmakers and the best one. Once a match has kicked off the block is ``frozen`` at that update. API-Football can stop
updating 90 minutes before kickoff, so the tab calls it "price before kickoff", never closing odds. The panel adds goals
2.5, both teams to score and the main corners line, each outcome's first archived middle price, and a short history.

The Prices tab (D177) takes every archived update up to kickoff and all 19 markets with their lines, as each price's
changes (``Archive.every_price``).

The archive is read-only here. Bodies are cached by their sha: an archived answer never changes.
"""
from __future__ import annotations

import gzip
import json
import sqlite3
import statistics
import threading
from collections import OrderedDict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .. import new_markets
from .price_table import parse

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "Index" / "odds_archive" / "odds.sqlite3"
HISTORY_POINTS = 10
CACHED_BODIES = 64
CACHED_HISTORIES = 100
OUTCOMES = {"result": ("home", "draw", "away"), "goals": ("over", "under"), "btts": ("yes", "no"),
            "corners": ("over", "under")}


HISTORY_VERSION = "fixture-prices.v1"
_CORE = {1: ("moneyline", {"Home": "home", "Draw": "draw", "Away": "away"}), 5: ("goals", {"Over": "over", "Under": "under"}),
         8: ("btts", {"Yes": "yes", "No": "no"}), 4: ("spreads", {"Home": "home", "Away": "away"}),
         45: ("corners", {"Over": "over", "Under": "under"})}
# bet id -> (market, {the feed's selection: side}, a handicap): the five first markets and the 14 of ``new_markets``
BETS = {**{number: (market, sides, market == "spreads") for number, (market, sides) in _CORE.items()},
        **{spec["bet_id"]: (market, new_markets.raw_sides(spec["bet_id"]), spec["kind"] == "handicap")
           for market, spec in new_markets.MARKETS.items()}}


def every_line(books: Iterable[Mapping[str, Any]]) -> Dict[tuple, Dict[str, tuple]]:
    """``{(market, line): {side: (middle, lowest, highest, bookmakers)}}`` across one update's bookmakers, each counted
    where it prices every side: half lines, and 0 for a handicap. A handicap goes by the home side's line, which the
    feed gives both sides ("Away -1" is the partner of "Home -1")."""
    found: Dict[tuple, List[Dict[str, float]]] = {}
    for book in books or []:
        offers: Dict[tuple, Dict[str, float]] = {}
        for bet in book.get("bets") or []:
            if bet.get("id") not in BETS:
                continue
            market, sides, handicap = BETS[bet["id"]]
            for value in bet.get("values") or []:
                selection, line, player = parse(bet.get("name") or "", value.get("value"))
                try:
                    price = float(value.get("odd"))
                except (TypeError, ValueError):
                    continue
                needs_line = market not in _WITHOUT_LINES
                if (selection not in sides or player or price <= 1 or (line is None) == needs_line
                        or not (line is None or line % 1 == 0.5 or (handicap and line == 0))):
                    continue
                offers.setdefault((market, None if line is None else line + 0.0), {})[sides[selection]] = price
        for key, prices in offers.items():
            if len(prices) == len(_SIDES[key[0]]):
                found.setdefault(key, []).append(prices)
    return {key: {side: (round(statistics.median(row[side] for row in rows), 3), min(row[side] for row in rows),
                         max(row[side] for row in rows), len(rows)) for side in _SIDES[key[0]]}
            for key, rows in found.items()}


_SIDES = {market: tuple(sides.values()) for market, sides, _ in BETS.values()}
_WITHOUT_LINES = {"moneyline", "btts", *(market for market, spec in new_markets.MARKETS.items() if not spec["has_line"])}


def _line_key(line: Optional[float]) -> str:
    return "" if line is None else f"{line or 0:g}"


def spaced(items: Sequence[Any], count: int) -> List[Any]:
    """Up to ``count`` items evenly spaced from first to last."""
    if len(items) <= count:
        return list(items)
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


def _at(value: str) -> datetime:
    """The archive's and the schedule's times as UTC datetimes, so their different spellings compare."""
    moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def book_prices(bets: Iterable[Mapping[str, Any]]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """One bookmaker's prices by market: ``{"result": {"home": 1.6, ...}, "goals": {"2.5": {"over": ..}}, ...}``."""
    out: Dict[str, Any] = {}
    for bet in bets or []:
        values = {}
        for value in bet.get("values") or []:
            try:
                values[str(value.get("value"))] = float(value.get("odd"))
            except (TypeError, ValueError):
                continue
        if bet.get("id") == 1:
            out["result"] = {side: values[name] for side, name in (("home", "Home"), ("draw", "Draw"), ("away", "Away"))
                             if name in values}
        elif bet.get("id") == 8:
            out["btts"] = {side: values[name] for side, name in (("yes", "Yes"), ("no", "No")) if name in values}
        elif bet.get("id") in (5, 45):
            lines: Dict[str, Dict[str, float]] = {}
            for name, odd in values.items():
                side, _, line = name.partition(" ")
                if side in ("Over", "Under") and line:
                    lines.setdefault(line, {})[side.lower()] = odd
            out["goals" if bet.get("id") == 5 else "corners"] = {line: pair for line, pair in lines.items()
                                                                  if len(pair) == 2}
    return out


def _summary(values: List[float]) -> Optional[Dict[str, Any]]:
    return {"middle": round(statistics.median(values), 3), "best": max(values), "books": len(values)} if values else None


def market_block(books: Sequence[Mapping[str, Any]], market: str) -> Optional[Dict[str, Any]]:
    """Middle, best and book count per outcome across bookmakers. Goals use the 2.5 line; corners the line most
    bookmakers quote, then the one whose two prices are closest."""
    line = None
    if market == "goals":
        line = "2.5"
    elif market == "corners":
        quoted: Dict[str, List[float]] = {}
        for prices in books:
            for name, pair in (prices.get("corners") or {}).items():
                quoted.setdefault(name, []).append(abs(pair["over"] - pair["under"]))
        if not quoted:
            return None
        line = min(quoted, key=lambda name: (-len(quoted[name]), statistics.mean(quoted[name])))
    rows = [(prices.get(market) or {}) if line is None else ((prices.get(market) or {}).get(line) or {})
            for prices in books]
    block = {side: _summary([row[side] for row in rows if side in row]) for side in OUTCOMES[market]}
    if not all(block.values()):
        return None
    return {**({"line": float(line)} if line is not None else {}), **block}


class Archive:
    def __init__(self, path: Path | str = DEFAULT_PATH) -> None:
        self.path = Path(path)
        self._bodies: "OrderedDict[str, Dict[int, list]]" = OrderedDict()
        self._lock = threading.Lock()
        self._histories: "OrderedDict[str, tuple]" = OrderedDict()  # event id -> (its last update, frozen, the answer)
        self._history_locks: Dict[str, threading.Lock] = {}  # one per match being worked out: half a second of reading

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=2)

    def _snapshots(self, db, event_id: int, kickoff: str, now_iso: str) -> List[tuple]:
        """``(updated_at, sha)`` per distinct update with quotes, oldest first, up to kickoff once it has passed."""
        until = kickoff if _at(now_iso) >= _at(kickoff) else now_iso
        rows = db.execute("""SELECT s.source_updated_at, r.raw_sha256 FROM fixture_snapshots s
                             JOIN requests r ON r.id = s.request_id
                             WHERE s.fixture_id = ? AND s.quote_count > 0 AND r.raw_sha256 IS NOT NULL
                             ORDER BY s.source_updated_at, r.requested_at""", (event_id,)).fetchall()
        latest: Dict[str, str] = {}
        for updated_at, sha in rows:
            if updated_at and _at(updated_at) <= _at(until):
                latest[updated_at] = sha  # the last request carrying each update
        return sorted(latest.items(), key=lambda item: _at(item[0]))

    def _books(self, db, sha: str, event_id: int) -> List[Dict[str, Any]]:
        with self._lock:
            parsed = self._bodies.get(sha)
            if parsed is not None:
                self._bodies.move_to_end(sha)
        if parsed is None:
            found = db.execute("SELECT body_gzip FROM raw_bodies WHERE sha256 = ?", (sha,)).fetchone()
            body = json.loads(gzip.decompress(found[0])) if found else {}
            parsed = {}
            for item in body.get("response") or []:
                fixture_id = (item.get("fixture") or {}).get("id")
                if isinstance(fixture_id, int):
                    parsed[fixture_id] = [book_prices(b.get("bets")) for b in item.get("bookmakers") or []]
            with self._lock:
                self._bodies[sha] = parsed
                while len(self._bodies) > CACHED_BODIES:
                    self._bodies.popitem(last=False)
        return parsed.get(event_id, [])

    def last_books_before(self, event_id: int, kickoff: str) -> List[Dict[str, Any]]:
        """Each bookmaker's prices (``book_prices``) at the last archived update up to kickoff, or [] (D156)."""
        with self._connect() as db:
            snapshots = self._snapshots(db, int(event_id), kickoff, kickoff)
            return self._books(db, snapshots[-1][1], int(event_id)) if snapshots else []

    def day_prices(self, fixtures: Iterable[Mapping[str, Any]], *, now_iso: str) -> Dict[str, Dict[str, Any]]:
        """``{event_id: {"home", "draw", "away", "as_of", "frozen"}}`` for each fixture with an archived price."""
        found: Dict[str, Dict[str, Any]] = {}
        with self._connect() as db:
            for fixture in fixtures:
                event_id, kickoff = str(fixture["event_id"]), str(fixture["kickoff"])
                snapshots = self._snapshots(db, int(event_id), kickoff, now_iso)
                if not snapshots:
                    continue
                updated_at, sha = snapshots[-1]
                block = market_block(self._books(db, sha, int(event_id)), "result")
                if block:
                    found[event_id] = {**block, "as_of": updated_at, "frozen": _at(now_iso) >= _at(kickoff)}
        return found

    def match_prices(self, event_id: str, kickoff: str, *, now_iso: str) -> Optional[Dict[str, Any]]:
        """The panel's prices: four markets with each outcome's first archived middle price, and the result history."""
        with self._connect() as db:
            snapshots = self._snapshots(db, int(event_id), kickoff, now_iso)
            if not snapshots:
                return None
            loaded = [(updated_at, self._books(db, sha, int(event_id))) for updated_at, sha in snapshots]
        markets: Dict[str, Any] = {market: None for market in OUTCOMES}  # a market the bookmakers did not quote: null
        for market in OUTCOMES:
            block = market_block(loaded[-1][1], market)
            if not block:
                continue
            for side in OUTCOMES[market]:
                for updated_at, books in loaded:
                    first = market_block(books, market)
                    if first and first.get("line") == block.get("line"):
                        block[side] = {**block[side], "first": first[side]["middle"], "first_at": updated_at}
                        break
            markets[market] = block
        history = []
        for updated_at, books in spaced(loaded, HISTORY_POINTS):
            block = market_block(books, "result")
            if block:
                history.append({"at": updated_at, **{side: block[side]["middle"] for side in OUTCOMES["result"]}})
        return {"markets": markets, "history": history, "as_of": loaded[-1][0],
                "frozen": _at(now_iso) >= _at(kickoff)}

    def _every_update(self, db, sha: str, event_id: int) -> Dict[tuple, Dict[str, tuple]]:
        found = db.execute("SELECT body_gzip FROM raw_bodies WHERE sha256 = ?", (sha,)).fetchone()
        for item in (json.loads(gzip.decompress(found[0])) if found else {}).get("response") or []:
            if (item.get("fixture") or {}).get("id") == event_id:
                return every_line(item.get("bookmakers"))
        return {}

    def every_price(self, event_id: str, kickoff: str, *, now_iso: str) -> bytes:
        """The Prices tab's answer as JSON (``fixture-prices.v1``, D177): each side's changes ``[time index, middle,
        lowest, highest, bookmakers]`` for every line that the last update prices on every side. Kept until the match
        has a new update; a match that has kicked off gets no more."""
        frozen = _at(now_iso) >= _at(kickoff)
        with closing(self._connect()) as db:
            snapshots = self._snapshots(db, int(event_id), kickoff, now_iso)
            stamp = (snapshots[-1] if snapshots else None, kickoff, frozen)
            kept = self._kept_history(event_id, stamp)
            if kept is not None:
                return kept
            with self._lock:
                own = self._history_locks.setdefault(event_id, threading.Lock())
            with own:  # the same match asked twice at once is worked out once; other matches do not wait
                kept = self._kept_history(event_id, stamp)
                if kept is None:
                    kept = self._work_out_history(db, event_id, kickoff, frozen, snapshots)
                    with self._lock:
                        self._histories[event_id] = (stamp, kept)
                        while len(self._histories) > CACHED_HISTORIES:
                            self._history_locks.pop(self._histories.popitem(last=False)[0], None)
        return kept

    def _kept_history(self, event_id: str, stamp: tuple) -> Optional[bytes]:
        with self._lock:
            kept = self._histories.get(event_id)
            if kept is None or kept[0] != stamp:
                return None
            self._histories.move_to_end(event_id)
            return kept[1]

    def _work_out_history(self, db, event_id: str, kickoff: str, frozen: bool, snapshots: Sequence[tuple]) -> bytes:
        changes: Dict[tuple, Dict[str, list]] = {}
        last: Dict[tuple, Any] = {}
        for index, (_, sha) in enumerate(snapshots):
            last = self._every_update(db, sha, int(event_id))
            for key, sides in last.items():
                for side, price in sides.items():
                    moves = changes.setdefault(key, {}).setdefault(side, [])
                    if not moves or tuple(moves[-1][1:]) != price:
                        moves.append([index, *price])
        markets: Dict[str, Dict[str, Any]] = {}
        for market in new_markets.WIDE_ORDER:
            for line in sorted((line for name, line in last if name == market), key=lambda line: line or 0):
                markets.setdefault(market, {})[_line_key(line)] = changes[market, line]
        return json.dumps({"schema_version": HISTORY_VERSION, "event_id": str(event_id), "kickoff": kickoff,
                           "frozen": frozen, "times": [updated_at for updated_at, _ in snapshots],
                           "markets": markets}, separators=(",", ":")).encode()
