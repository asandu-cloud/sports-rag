"""Shadow recording (Spix's picks phase 0, task 5; tracker D156): what each candidate Most likely rule would have
picked from the read the board showed at kickoff, kept in ``Index/shadow_picks.sqlite3`` and shown nowhere.

The rules read only the options the read stored (task 4's ``markets_json``), so a rule added later is recorded for
every read already kept, and no published pick moves. Today's rules: ``likeliest`` (the live Most likely: today's
five markets, with double chance on a wide read), ``fairest`` (D129, built behind ``SPIX_BEST_BETS``, today's five
markets only) and ``fairest-wide`` (D158: every market the read stored, one bet a family, checked on both halves).

Two more need the read itself, so ``match_before_kickoff`` keeps their picks (D181, reads with signals):
``likeliest-priced``, the rule the board had until then, and ``reasoned``, the rule by price, both with the board's Priced
like this check and whichever of them is live.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from .. import recommendations as rec
from .price_table import DEFAULT_PATH as PRICE_TABLE

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "Index" / "shadow_picks.sqlite3"
SCHEMA = """
CREATE TABLE IF NOT EXISTS shadow (fixture_id INTEGER NOT NULL, read_id INTEGER NOT NULL, rule TEXT NOT NULL,
    position INTEGER NOT NULL, market TEXT NOT NULL, side TEXT, line REAL, chance REAL, price REAL,
    PRIMARY KEY (read_id, rule, position));
CREATE TABLE IF NOT EXISTS recorded (read_id INTEGER NOT NULL, rule TEXT NOT NULL, fixture_id INTEGER NOT NULL,
    picks INTEGER NOT NULL, recorded_at TEXT NOT NULL, PRIMARY KEY (read_id, rule));
"""


def _likeliest(markets: Sequence[Mapping[str, Any]]) -> List[dict]:
    return rec.most_likely(rec.suggestion(m.get("options") or []) for m in markets
                           if m.get("market") in rec.LIKELIEST_WIDE)


def _fairest(markets: Sequence[Mapping[str, Any]]) -> List[dict]:
    return rec.best_bets(o for m in markets if m.get("market") in rec.MARKETS for o in m.get("options") or [])


def _fairest_wide(markets: Sequence[Mapping[str, Any]]) -> List[dict]:
    return rec.best_bets((o for m in markets for o in m.get("options") or []), wide=True)


RULES: Dict[str, Callable[[Sequence[Mapping[str, Any]]], List[dict]]] = {"likeliest": _likeliest,
                                                                         "fairest": _fairest,
                                                                         "fairest-wide": _fairest_wide}


STORED = ("likeliest-priced", "reasoned")


def record(path: Path = DEFAULT_PATH, *, matches_path: Path = PRICE_TABLE,
           rules: Optional[Mapping[str, Callable]] = None, now: Optional[datetime] = None) -> Dict[str, int]:
    """Record each rule's picks for every kept read it has not seen; returns ``{reads, picks}`` added (a read counts
    once however many rules were new for it)."""
    rules = rules or RULES
    stamp = (now or datetime.now(timezone.utc)).isoformat()
    added = {"reads": 0, "picks": 0}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(path))) as out, \
            closing(sqlite3.connect(f"file:{matches_path}?mode=ro", uri=True, timeout=5)) as source:
        out.executescript(SCHEMA)
        seen: Dict[int, set] = {}
        for read_id, rule in out.execute("SELECT read_id, rule FROM recorded"):
            seen.setdefault(read_id, set()).add(rule)
        hidden = dict(source.execute("SELECT read_id, picks_json FROM hidden_picks")) if source.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'hidden_picks'").fetchone() else {}
        reads = source.execute("SELECT fixture_id, last_read_id, markets_json FROM matches "
                               "WHERE last_read_id IS NOT NULL AND markets_json IS NOT NULL ORDER BY fixture_id")
        for fixture_id, read_id, markets_json in reads:
            stored = json.loads(hidden.get(read_id, "{}"))
            new = [name for name in (*rules, *(name for name in STORED if name in stored)) if name not in seen.get(read_id, set())]
            if not new:
                continue
            markets = json.loads(markets_json) or []
            with out:
                for name in new:
                    picks = (rules[name](markets) if name in rules else stored[name]) or []
                    out.executemany("INSERT INTO shadow VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                    [(fixture_id, read_id, name, position, o.get("market"), o.get("side"),
                                      o.get("line"), o.get("chance"), o.get("typical_price"))
                                     for position, o in enumerate(picks, 1)])
                    out.execute("INSERT INTO recorded VALUES (?, ?, ?, ?, ?)",
                                (read_id, name, fixture_id, len(picks), stamp))
                    added["picks"] += len(picks)
            added["reads"] += 1
    return added
