"""The mixed parlays' own file and morning run (tracker D171); ``mixed_parlays_view`` compiles what the site shows.

Once a day, on the first schedule sync that ends after 11:00 Romanian time, the rules (``mixed_parlays``) pick from the
odds archived so far and everything they picked is written to ``Index/mixed_parlays.sqlite3`` in one transaction. A day
is never written twice and never filled in later. Reads the odds archive and, in one short read inside the gate,
``platform.db``; the arithmetic runs after the gate is released. Makes no request and writes nowhere else.

The daily refresh then settles them (``settle``): each bet's result with the price table's grader, and each parlay's
typical odds three hours after publishing and at its first kickoff.
"""
from __future__ import annotations

import gzip
import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import mixed_parlays as rules
from .price_table import ARCHIVE, _values

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "Index" / "mixed_parlays.sqlite3"
OPENS, CLOSES = time(11), time(14)
LEAD = timedelta(minutes=30)  # a match must leave this long to place the parlay
OLDEST_ODDS = timedelta(hours=12)  # the archive runs every three hours: older means it has stopped
LATER = timedelta(hours=4)  # "three hours on": a cycle takes a little over three, so the next one always counts
BETS = frozenset({rules.CARDS, *rules.OTHER_BETS})
SCHEMA = """
CREATE TABLE IF NOT EXISTS days (day TEXT NOT NULL, version TEXT NOT NULL, published_at TEXT NOT NULL,
    status TEXT NOT NULL, matches INTEGER NOT NULL, with_card_odds INTEGER NOT NULL, referees_named INTEGER NOT NULL,
    PRIMARY KEY (day, version));
CREATE TABLE IF NOT EXISTS bets (day TEXT NOT NULL, version TEXT NOT NULL, pool TEXT NOT NULL,
    fixture_id INTEGER NOT NULL, kickoff_utc TEXT NOT NULL, bet_id INTEGER NOT NULL, selection TEXT NOT NULL, line REAL,
    market_chance REAL NOT NULL, chance REAL NOT NULL, typical REAL NOT NULL, bookmakers INTEGER NOT NULL,
    reason_json TEXT NOT NULL, odds_seen_at TEXT NOT NULL, result TEXT, PRIMARY KEY (day, version, pool, fixture_id));
CREATE TABLE IF NOT EXISTS parlays (id INTEGER PRIMARY KEY, day TEXT NOT NULL, version TEXT NOT NULL,
    kind TEXT NOT NULL, position INTEGER NOT NULL, chance REAL NOT NULL, typical REAL NOT NULL, good_at REAL NOT NULL,
    status TEXT NOT NULL, settled_odds REAL, UNIQUE (day, version, kind, position));
CREATE TABLE IF NOT EXISTS parlay_bets (parlay_id INTEGER NOT NULL REFERENCES parlays(id), position INTEGER NOT NULL,
    fixture_id INTEGER NOT NULL, bet_id INTEGER NOT NULL, selection TEXT NOT NULL, line REAL, typical REAL NOT NULL,
    PRIMARY KEY (parlay_id, position));
CREATE TABLE IF NOT EXISTS later_odds (parlay_id INTEGER NOT NULL REFERENCES parlays(id), moment TEXT NOT NULL,
    typical REAL, measured INTEGER NOT NULL, PRIMARY KEY (parlay_id, moment));
"""


def _utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)


def quotes_before(archive: Path, fixture_ids: Iterable[int], moment: datetime, *, after: Optional[datetime] = None
                  ) -> Tuple[List[rules.Quote], Dict[int, str]]:
    """Each match's odds as last archived by ``moment``, and when that was; none older than ``OLDEST_ODDS``, and with
    ``after`` none from that time or before."""
    earliest = after + timedelta(microseconds=1) if after else moment - OLDEST_ODDS
    ids = sorted(set(fixture_ids))
    if not ids:
        return [], {}
    quotes: List[rules.Quote] = []
    with closing(sqlite3.connect(f"file:{archive}?mode=ro", uri=True, timeout=5)) as db:
        rows = db.execute(
            f"SELECT s.fixture_id, r.requested_at, r.raw_sha256 FROM fixture_snapshots s JOIN requests r "
            f"ON r.id = s.request_id WHERE s.fixture_id IN ({', '.join('?' * len(ids))}) AND s.quote_count > 0 "
            "AND r.raw_sha256 IS NOT NULL", ids).fetchall()
        latest: Dict[int, Tuple[datetime, str]] = {}
        for fixture_id, asked, sha in rows:
            when = _utc(datetime.fromisoformat(asked.replace("Z", "+00:00")))
            if earliest <= when <= moment and (fixture_id not in latest or when > latest[fixture_id][0]):
                latest[fixture_id] = (when, sha)
        for sha in sorted({sha for _, sha in latest.values()}):
            (raw,) = db.execute("SELECT body_gzip FROM raw_bodies WHERE sha256 = ?", (sha,)).fetchone()
            for item in json.loads(gzip.decompress(raw)).get("response") or []:
                fixture_id = (item.get("fixture") or {}).get("id")
                if latest.get(fixture_id, (None, None))[1] == sha:
                    quotes += [rules.Quote(fixture_id, book, bet_id, selection, line, price)
                               for _, book, bet_id, _, selection, line, _, price in _values(item) if bet_id in BETS]
    return quotes, {fixture_id: when.isoformat() for fixture_id, (when, _) in latest.items()}


def day_inputs(session, *, now: datetime) -> Tuple[List[rules.Past], List[rules.Fixture]]:
    """Every finished match with its team statistics, oldest first, and today's matches (Romanian time) that leave
    ``LEAD`` before kickoff. The caller holds the gate."""
    from sqlalchemy import select
    from sqlalchemy.orm import aliased

    from ..models import Fixture, FixtureTeamStats
    from ..repositories.research import ResearchRepository
    from .research_upcoming import refs_for

    home, away = aliased(FixtureTeamStats), aliased(FixtureTeamStats)
    played = session.execute(
        select(Fixture.api_football_id, Fixture.kickoff_utc, Fixture.competition_id, Fixture.home_team_id,
               Fixture.away_team_id, Fixture.referee, home.goals, away.goals, home.shots_on, away.shots_on,
               home.yellow_cards, away.yellow_cards, home.red_cards, away.red_cards)
        .join(home, (home.fixture_id == Fixture.id) & home.is_home.is_(True))
        .join(away, (away.fixture_id == Fixture.id) & away.is_home.is_(False))
        .where(Fixture.status == "FT").order_by(Fixture.kickoff_utc, Fixture.id)).all()
    start = datetime.combine(now.astimezone(rules.ZONE).date(), time(0), rules.ZONE)
    today = session.execute(
        select(Fixture.api_football_id, Fixture.kickoff_utc, Fixture.competition_id, Fixture.home_team_id,
               Fixture.away_team_id, Fixture.referee)
        .where(Fixture.status.in_(("NS", "TBD")), Fixture.kickoff_utc >= _utc(now) + LEAD,
               Fixture.kickoff_utc < _utc(start + timedelta(days=1)))
        .order_by(Fixture.kickoff_utc, Fixture.api_football_id)).all()
    keys = rules.referee_keys(row.referee for row in (*played, *today))
    names = {raw: ref["name"] for raw, ref in refs_for(ResearchRepository(), session,
                                                       [row.referee for row in today]).items()}

    def pair(one, other):
        return None if None in (one, other) else (one, other)

    past = []
    for (number, kickoff, league, home_id, away_id, referee, goals_home, goals_away, on_home, on_away, yellow_home,
         yellow_away, red_home, red_away) in played:
        cards = pair(yellow_home, yellow_away)
        past.append(rules.Past(number, rules.local_day(_utc(kickoff)), league, home_id, away_id, keys.get(referee),
                               pair(goals_home, goals_away), pair(on_home, on_away),
                               cards and (cards[0] + 2 * (red_home or 0), cards[1] + 2 * (red_away or 0))))
    return past, [rules.Fixture(number, _utc(kickoff), league, home_id, away_id, keys.get(referee),
                                names.get(referee))
                  for number, kickoff, league, home_id, away_id, referee in today]


def _write_day(path: Path, day: str, status: str, now: datetime, *, fixtures: Sequence[rules.Fixture] = (),
               card_odds: Sequence[int] = (), bets: Sequence[rules.Bet] = (), found: Sequence[rules.Parlay] = (),
               seen: Optional[Mapping[int, str]] = None) -> bool:
    """The whole day in one transaction; False when another run wrote it first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    kickoffs = {f.fixture_id: f.kickoff.isoformat() for f in fixtures}
    named = sum(1 for f in fixtures if f.referee and f.fixture_id in card_odds)
    with closing(sqlite3.connect(str(path), timeout=5)) as db:
        db.executescript(SCHEMA)
        with db:
            first = db.execute("INSERT INTO days VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                               (day, rules.VERSION, now.isoformat(), status, len(fixtures), len(card_odds), named))
            if not first.rowcount:
                return False
            db.executemany(
                "INSERT INTO bets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                [(day, rules.VERSION, b.pool, b.fixture_id, kickoffs[b.fixture_id], b.bet_id, b.selection, b.line,
                  b.market_chance, b.chance, b.typical, b.bookmakers, json.dumps(b.reason), (seen or {})[b.fixture_id])
                 for b in bets])
            positions: Dict[str, int] = {}
            for parlay in found:
                positions[parlay.kind] = positions.get(parlay.kind, 0) + 1
                row = db.execute(
                    "INSERT INTO parlays (day, version, kind, position, chance, typical, good_at, status) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 'open')", (day, rules.VERSION, parlay.kind, positions[parlay.kind],
                                                            parlay.chance, parlay.typical, parlay.good_at))
                db.executemany("INSERT INTO parlay_bets VALUES (?, ?, ?, ?, ?, ?, ?)",
                               [(row.lastrowid, position, b.fixture_id, b.bet_id, b.selection, b.line, b.typical)
                                for position, b in enumerate(parlay.bets, 1)])
    return True


def _recorded(path: Path, day: str) -> bool:
    if not Path(path).exists():
        return False
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'days'").fetchone():
            return False  # a run stopped between making the file and its tables
        return db.execute("SELECT 1 FROM days WHERE day = ? AND version = ?", (day, rules.VERSION)).fetchone() is not None


def run_day(path: Path = DEFAULT_PATH, *, now: Optional[datetime] = None, archive: Path = ARCHIVE, session_factory=None,
            gate=None, dry_run: bool = False) -> Dict[str, Any]:
    """Pick and record today's parlays once. ``status``: ``not_yet``, ``done``, ``busy`` (try again next hour),
    ``missed`` (nobody could before 14:00), ``nothing`` or ``published``."""
    from ..db import session_scope
    from .refresh_coordination import RefreshBusy, read_gate

    now = now or datetime.now(timezone.utc)
    local, path = now.astimezone(rules.ZONE), Path(path)
    day = local.date().isoformat()
    if local.time() < OPENS:
        return {"status": "not_yet"}
    if _recorded(path, day):
        return {"status": "done", "day": day}
    if local.time() >= CLOSES:
        if not dry_run:
            _write_day(path, day, "missed", now)
        return {"status": "missed", "day": day}
    try:
        with (gate or read_gate)(), (session_factory or session_scope)() as session:
            past, fixtures = day_inputs(session, now=now)
        quotes, seen = quotes_before(archive, [f.fixture_id for f in fixtures], now)
    except (RefreshBusy, sqlite3.OperationalError):
        return {"status": "busy"}
    offered: Dict[int, List[rules.Quote]] = {f.fixture_id: [] for f in fixtures}
    for quote in quotes:
        offered[quote.fixture_id].append(quote)
    form = rules.form(past, fixtures)
    pools: Dict[str, List[rules.Bet]] = {"card": [], "other": []}
    for fixture in fixtures:
        for pick in (rules.card_bet, rules.other_bet):
            bet = pick(fixture, offered[fixture.fixture_id], form[fixture.fixture_id])
            if bet is not None:
                pools[bet.pool].append(bet)
    found = rules.parlays(pools["card"], pools["other"])
    bets, status = [*pools["card"], *pools["other"]], "published" if found else "nothing"
    card_odds = [i for i, kept in offered.items() if any(q.bet_id == rules.CARDS for q in kept)]
    if not dry_run and not _write_day(path, day, status, now, fixtures=fixtures, card_odds=card_odds, bets=bets,
                                      found=found, seen=seen):
        return {"status": "done", "day": day}
    return {"status": status, "day": day, "bets": len(bets), "parlays": len(found)}


# Later odds and results --------------------------------------------------------------------------------------------

def _later_odds(db: sqlite3.Connection, archive: Path, now: datetime
                ) -> List[Tuple[int, str, Optional[float], bool]]:
    """Each parlay's typical odds about three hours after publishing (or at its first kickoff, if sooner) and at its
    first kickoff, once the moment has passed. Only odds archived since publishing count: without any for one of its
    matches the parlay is not ``measured``; measured with no odds means a bet is no longer offered."""
    noted = set(db.execute("SELECT parlay_id, moment FROM later_odds"))
    found = []
    for parlay_id, published, kickoff in db.execute(
            "SELECT p.id, d.published_at, MIN(b.kickoff_utc) FROM parlays p JOIN days d USING (day, version) "
            "JOIN parlay_bets l ON l.parlay_id = p.id JOIN bets b ON b.day = p.day AND b.version = p.version "
            "AND b.fixture_id = l.fixture_id AND b.bet_id = l.bet_id GROUP BY p.id").fetchall():
        published, kickoff = datetime.fromisoformat(published), datetime.fromisoformat(kickoff)
        for name, moment in (("three_hours", min(published + LATER, kickoff)), ("kickoff", kickoff)):
            if (parlay_id, name) in noted or moment > now:
                continue
            bets = db.execute("SELECT fixture_id, bet_id, selection, line FROM parlay_bets WHERE parlay_id = ?",
                              (parlay_id,)).fetchall()
            quotes, seen = quotes_before(archive, [bet[0] for bet in bets], moment, after=published)
            odds = [rules.typical_odds([q for q in quotes if q.fixture_id == fixture_id], bet_id, selection, line)
                    for fixture_id, bet_id, selection, line in bets]
            measured = all(bet[0] in seen for bet in bets)
            found.append((parlay_id, name, math.prod(odds) if measured and None not in odds else None, measured))
    return found


def _moved(kickoff: str, match: Optional[Mapping[str, Any]]) -> bool:
    """The match has a new date (Romanian day) since the bet was published: it was postponed, whatever its status says
    by now, and the bet does not follow it."""
    current = (match or {}).get("kickoff")
    return current is not None and rules.local_day(_utc(current)) != rules.local_day(datetime.fromisoformat(kickoff))


def _outcome(results: Sequence[Tuple[Optional[str], float]]) -> Optional[Tuple[str, Optional[float]]]:
    """A parlay's status and what one stake returned, from its bets' results and odds; None while a match is still to
    end. An extra-time match leaves the parlay out whether the others won or lost, so the record leans neither way."""
    states = [result for result, _ in results]
    if None in states:
        return None
    if "unknown" in states:
        return "ungraded", None
    if "lost" in states:
        return "lost", 0.0
    if set(states) == {"void"}:
        return "void", 1.0
    return "won", math.prod(odds for result, odds in results if result == "won")


def settle(path: Path = DEFAULT_PATH, *, now: Optional[datetime] = None, archive: Path = ARCHIVE,
           loader: Optional[Callable[[List[int]], Mapping[int, Mapping[str, Any]]]] = None) -> Dict[str, int]:
    """Note the later odds, then grade every bet whose match has finished and every parlay that decides; returns how
    many of each. ``loader`` gives each match's facts (``market_results.stored_matches``)."""
    from .market_results import EXTRA_TIME, grade, stored_matches
    from .refresh_coordination import read_gate

    now, path = now or datetime.now(timezone.utc), Path(path)
    counts = {"bets": 0, "parlays": 0, "odds": 0}
    if not path.exists():
        return counts
    with closing(sqlite3.connect(str(path), timeout=5)) as db:
        db.executescript(SCHEMA)
        try:
            later = _later_odds(db, archive, now)
        except sqlite3.OperationalError:  # the archive is away: the results do not wait for it
            later = []
        with db:
            db.executemany("INSERT INTO later_odds VALUES (?, ?, ?, ?)", later)
        counts["odds"] = len(later)
        waiting = db.execute("SELECT rowid, fixture_id, kickoff_utc, bet_id, selection, line FROM bets WHERE result IS NULL "
                             "AND kickoff_utc <= ? ORDER BY fixture_id", (_utc(now).isoformat(),)).fetchall()
        facts = (loader or (lambda ids: stored_matches(ids, gate=read_gate)))(sorted({row[1] for row in waiting})) \
            if waiting else {}
        graded = []
        for rowid, fixture_id, kickoff, bet_id, selection, line in waiting:
            match = facts.get(fixture_id)
            result = "void" if _moved(kickoff, match) else grade(bet_id, selection, line, None, match) if match \
                else "unknown"
            if result != "unknown" or (match and match.get("status") in EXTRA_TIME):
                graded.append((result, rowid))
        decided = []
        with db:
            db.executemany("UPDATE bets SET result = ? WHERE rowid = ?", graded)
            for (parlay_id,) in db.execute("SELECT id FROM parlays WHERE status = 'open'").fetchall():
                outcome = _outcome(db.execute(
                    "SELECT b.result, l.typical FROM parlay_bets l JOIN parlays p ON p.id = l.parlay_id "
                    "JOIN bets b ON b.day = p.day AND b.version = p.version AND b.fixture_id = l.fixture_id "
                    "AND b.bet_id = l.bet_id WHERE l.parlay_id = ?", (parlay_id,)).fetchall())
                if outcome:
                    decided.append((*outcome, parlay_id))
            db.executemany("UPDATE parlays SET status = ?, settled_odds = ? WHERE id = ?", decided)
        counts.update(bets=len(graded), parlays=len(decided))
    return counts
