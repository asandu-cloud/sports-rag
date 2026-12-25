"""Pick evidence on the website's cards (tracker D82), behind the display switch ``SPIX_PICK_EVIDENCE``.

Each card's ``recommendations.v1`` block gains ``story`` (How Spix reads it) and, in the ten domestic leagues,
``evidence`` (the shared groups of past matches) plus each Most likely item's ``evidence`` (``pick_evidence.build``).
The history is football-data's 2024/25 and 2025/26 (a static file, read once) and this season's finished matches
from the platform database, refreshed once every ``KEEP``; a match's final pre-kickoff price is read once. Every
database read goes through the refresh gate without waiting (``refresh_coordination.read_gate``), so nothing is read
while the daily refresh writes. After a failed read the next try waits ``RETRY``; meanwhile the last good history is
kept, or the picks show no evidence if there is none yet. Nothing that was on the card changes.

``SPIX_PICK_EVIDENCE=priced`` shows Priced like this instead (D156, ``priced_groups.build_v2``): each pick's own
groups of past matches where the same bet was priced like tonight, from the past-prices file the daily refresh
builds (``priced_history_store``). The website only reads that file, reloading it when it changes; the teams'
ids still come from the platform database through the gate.
"""
from __future__ import annotations

from contextlib import closing, nullcontext
from datetime import timedelta
import logging
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Optional, Sequence, Union

from .. import new_markets, pick_evidence

logger = logging.getLogger(__name__)
KEEP = timedelta(hours=1)
RETRY = timedelta(minutes=5)
FIRST_SEASON = int(pick_evidence.SINCE[:4])
FOOTBALL_DATA = Path(__file__).resolve().parents[3] / "Index/football_data.sqlite3"
PRICE = ("1x2", "Market average", 0)  # football-data's average of the bookmakers' pre-closing 1X2 prices


def mode() -> str:
    """``"priced"`` (Priced like this, D156), ``"on"`` (D82's groups) or ``"off"``."""
    value = os.environ.get("SPIX_PICK_EVIDENCE", "").strip().lower()
    return value if value in ("priced", "on") else "off"


def enabled() -> bool:
    return mode() != "off"


class HistoryUnavailable(RuntimeError):
    pass


def football_data_rows(path: Path) -> List[dict]:
    """Seasons from ``FIRST_SEASON`` of the ten leagues, each match with both team ids, corners and the 1X2."""
    if not Path(path).exists():
        return []
    leagues = pick_evidence.DOMESTIC
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)) as db:
        rows = db.execute(f"""
            select m.season, m.match_date, m.competition, m.home_team_api_id, m.away_team_api_id, m.home_name,
                   m.away_name, m.fthg, m.ftag, m.hc + m.ac,
                   max(case when o.selection = 'home' then o.price end),
                   max(case when o.selection = 'draw' then o.price end),
                   max(case when o.selection = 'away' then o.price end)
            from matches m join odds o on o.match_id = m.id and o.market = ? and o.bookmaker = ? and o.closing = ?
            where m.season >= ? and m.competition in ({','.join('?' * len(leagues))})
              and m.home_team_api_id is not null and m.away_team_api_id is not null
              and m.fthg is not null and m.ftag is not null and m.hc is not null and m.ac is not null
            group by m.id""", (*PRICE, FIRST_SEASON, *leagues)).fetchall()
    return [{"date": day, "season": f"{season}/{(season + 1) % 100:02d}", "competition": competition,
             "home_id": home_id, "away_id": away_id, "home": home, "away": away, "home_goals": hg, "away_goals": ag,
             "corners": corners, "home_price": ph, "draw_price": pd, "away_price": pa}
            for season, day, competition, home_id, away_id, home, away, hg, ag, corners, ph, pd, pa in rows
            if all(p and p > 1 for p in (ph, pd, pa))]


class History:
    def __init__(self, *, football_data: Path = FOOTBALL_DATA, platform=None, keep: timedelta = KEEP, gate=None,
                 retry: timedelta = RETRY):
        """``gate`` makes the context each database read runs in; by default the refresh gate for the real database
        and none for an injected ``platform`` (tests)."""
        self._path, self._platform, self._keep, self._retry = Path(football_data), platform, keep, retry
        self._gate = gate if gate is not None else (nullcontext if platform is not None else None)
        self._failed_at = None
        self._static: Optional[List[dict]] = None
        self._names: Dict[int, str] = {}
        self._prices: Dict[str, dict] = {}
        self._teams: Dict[str, tuple] = {}
        self._loaded = None  # (when, rows, by_team, by_league)
        self._lock = threading.Lock()

    def _repository(self):
        if self._platform is None:
            from ..repositories.pick_evidence import PickEvidenceRepository
            self._platform = PickEvidenceRepository()
        return self._platform

    def _load(self) -> List[dict]:
        if self._static is None:
            self._static = football_data_rows(self._path)
        platform = self._repository()
        if not self._names and self._static:
            self._names = platform.names(sorted({r[k] for r in self._static for k in ("home_id", "away_id")}))
        after = max((int(r["season"][:4]) for r in self._static), default=FIRST_SEASON - 1)
        finished = platform.finished(after_season=after, competitions=pick_evidence.DOMESTIC)
        missing = [r["event_id"] for r in finished if r["event_id"] not in self._prices]
        if missing:
            self._prices.update(platform.prices(missing))
        rows = [{**r, "home": self._names.get(r["home_id"], r["home"]),
                 "away": self._names.get(r["away_id"], r["away"])} for r in self._static]
        for r in finished:
            price = self._prices.get(r["event_id"])
            if price and r["corners"] is not None:
                rows.append({key: value for key, value in r.items() if key != "event_id"} | {
                    "home_price": price["home"], "draw_price": price["draw"], "away_price": price["away"]})
        return rows

    def _read(self, now, read):
        """Run one database read inside the gate, or refuse at once while the last failure is under ``RETRY`` old."""
        if self._failed_at is not None and now - self._failed_at < self._retry:
            raise HistoryUnavailable("the platform database was busy; trying again later")
        if self._gate is None:
            from .refresh_coordination import read_gate
            self._gate = read_gate
        try:
            with self._gate():
                value = read()
        except Exception:
            self._failed_at = now
            raise
        self._failed_at = None
        return value

    def _current(self, now):
        with self._lock:
            if self._loaded is None or now - self._loaded[0] >= self._keep:
                try:
                    rows = self._read(now, self._load)
                except Exception as exc:
                    if self._loaded is None:
                        raise
                    if not isinstance(exc, HistoryUnavailable):
                        logger.warning("Pick evidence keeps the history loaded at %s (%s)",
                                       self._loaded[0].isoformat(), type(exc).__name__)
                    return self._loaded
                by_team: Dict[int, list] = {}
                by_league: Dict[str, list] = {}
                for row in rows:
                    by_team.setdefault(row["home_id"], []).append(row)
                    by_team.setdefault(row["away_id"], []).append(row)
                    by_league.setdefault(row["competition"], []).append(row)
                self._loaded = (now, rows, by_team, by_league)
            return self._loaded

    def rows(self, now) -> List[dict]:
        return self._current(now)[1]

    def subset(self, now, league: str, team_ids: Sequence[int]) -> List[dict]:
        """The matches either team played or tonight's league had, each once."""
        _, _, by_team, by_league = self._current(now)
        chosen = {id(r): r for r in by_league.get(league, [])}
        for team in team_ids:
            chosen.update((id(r), r) for r in by_team.get(team, []))
        return list(chosen.values())

    def teams(self, event_id: str, now) -> Optional[tuple]:
        if event_id not in self._teams:
            found = self._read(now, lambda: self._repository().teams(event_id))
            if not found:
                return None
            self._teams[event_id] = tuple(found)
        return self._teams[event_id]


def _corners(canonical_results) -> Optional[float]:
    from ..recommendations import corners_figure

    results = canonical_results if isinstance(canonical_results, Sequence) and not isinstance(
        canonical_results, (str, bytes)) else []
    return corners_figure(r for r in results if isinstance(r, Mapping))


class PickEvidence:
    def __init__(self, history: Optional[History] = None):
        self._history = history or History()

    def attach(self, card: MutableMapping[str, Any], canonical_results, *, now) -> None:
        """Add ``story``, ``evidence`` and the picks' ``evidence`` to ``card`` in place; on any failure the card keeps
        what it had."""
        block = card.get("recommendations")
        if not isinstance(block, MutableMapping):
            return
        fixture, metrics = card.get("fixture") or {}, card.get("metrics") or {}
        figures = {"result_chances": metrics.get("result_probabilities"), "goals_expected": metrics.get("team_goals"),
                   "corners_expected": _corners(canonical_results)}
        history, teams = [], None
        if fixture.get("league") in pick_evidence.DOMESTIC and block.get("most_likely"):
            try:
                teams = self._history.teams(str(fixture.get("event_id") or ""), now)
                history = self._history.subset(now, fixture["league"], teams) if teams else []
            except Exception as exc:  # the card must never fail for its evidence
                logger.warning("Pick evidence history unavailable for %s (%s)", fixture.get("event_id"),
                               type(exc).__name__)
                history, teams = [], None
        try:
            built = pick_evidence.build(block, fixture, history=history, team_ids=teams, figures=figures)
        except Exception as exc:
            logger.warning("Pick evidence skipped for %s (%s)", fixture.get("event_id"), type(exc).__name__)
            return
        if built["story"]:
            block["story"] = built["story"]
        if built["evidence"]:
            block["evidence"] = built["evidence"]
        for index, evidence in built["picks"].items():
            block["most_likely"][index]["evidence"] = evidence


REACH = timedelta(days=366)  # a card can be up to a year old (a past match's page); its window starts before that


class PricedHistory:
    """Priced like this's past-prices file in memory: its modification time is checked at most once per ``keep``,
    and the file is read again only when it changed. A failed or empty reload keeps the last good rows. Only the
    matches a card can reach are kept (from the window of a match ``REACH`` old), not the file's 14 seasons."""

    def __init__(self, path: Optional[Path] = None, *, keep: timedelta = KEEP):
        from . import priced_history_store

        self._path = Path(path) if path is not None else priced_history_store.DEFAULT_PATH
        self._keep = keep
        self._checked_at = None
        self._mtime = None
        self._index: tuple = ({}, {})  # (by_team, by_league)
        self._lock = threading.Lock()

    def _refresh(self, now) -> None:
        from . import priced_history_store

        if self._checked_at is not None and now - self._checked_at < self._keep:
            return
        self._checked_at = now
        try:
            mtime = self._path.stat().st_mtime
        except OSError:
            return
        if mtime == self._mtime:
            return
        try:
            rows = priced_history_store.read(self._path)
        except Exception as exc:
            logger.warning("Priced like this keeps its last past-prices rows (%s)", type(exc).__name__)
            return
        from .. import priced_groups

        since = priced_groups.window_start((now - REACH).date().isoformat())
        rows = [row for row in rows if row["date"] >= since]
        if not rows and any(self._index):
            return
        by_team: Dict[int, list] = {}
        by_league: Dict[str, list] = {}
        for row in rows:
            by_team.setdefault(row["home_id"], []).append(row)
            by_team.setdefault(row["away_id"], []).append(row)
            by_league.setdefault(row["competition"], []).append(row)
        self._index, self._mtime = (by_team, by_league), mtime

    def loaded(self, now) -> bool:
        """Whether any past prices are in memory (the file read at least once)."""
        with self._lock:
            self._refresh(now)
            return any(self._index)

    def subset(self, now, league: str, team_ids: Sequence[int]) -> List[dict]:
        """The matches either team played or tonight's league had, each once."""
        with self._lock:
            self._refresh(now)
            by_team, by_league = self._index
        chosen = {id(r): r for r in by_league.get(league, [])}
        for team in team_ids:
            chosen.update((id(r), r) for r in by_team.get(team, []))
        return list(chosen.values())


class PricedMarkets:
    """The new markets' past-chances file in memory (D158, ``priced_markets_store``), by market, with its start date:
    checked at most once per ``keep`` and read again only when it changed; a failed reload keeps the last good rows."""

    def __init__(self, path: Optional[Path] = None, *, keep: timedelta = KEEP):
        from . import priced_markets_store

        self._path = Path(path) if path is not None else priced_markets_store.DEFAULT_PATH
        self._keep = keep
        self._checked_at = None
        self._mtime = None
        self._data: tuple = ({}, None)  # (rows by market, since)
        self._lock = threading.Lock()

    def get(self, now) -> tuple:
        with self._lock:
            if self._checked_at is None or now - self._checked_at >= self._keep:
                self._checked_at = now
                self._reload()
            return self._data

    def _reload(self) -> None:
        from .. import new_markets
        from . import priced_markets_store

        try:
            mtime = self._path.stat().st_mtime
        except OSError:
            return
        if mtime == self._mtime:
            return
        try:
            by_market = {market: priced_markets_store.read(self._path, market) for market in new_markets.MARKETS}
            since = priced_markets_store.since(self._path)
        except Exception as exc:
            logger.warning("Priced like this keeps its last new-market chances (%s)", type(exc).__name__)
            return
        self._data, self._mtime = (by_market, since), mtime


ANSWERS_KEPT = 50_000  # Most likely's cached answers (D162); about a week of boards


class PricedPickEvidence:
    def __init__(self, history: Optional[PricedHistory] = None, *, teams: Optional[History] = None,
                 markets: Optional[PricedMarkets] = None):
        """``teams`` answers each fixture's team ids (``History.teams``: gated and cached); it reads no history.
        ``markets`` holds the new markets' past chances (D158), read only when a Most likely pick is in one."""
        self._history = history or PricedHistory()
        self._teams = teams or History()
        self._markets = markets or PricedMarkets()
        self._answers: Dict[tuple, bool] = {}  # Most likely's check (D162), kept while the files are unchanged
        self._answers_stamp = None

    def check_for(self, fixture: Mapping[str, Any], *, now) -> Union[str, Callable[[dict, List[dict]], bool]]:
        """Most likely's check for one card (D162): ``check(option, every option)`` is true when Priced like this can
        back the bet (two groups with their matches, as the card would show). ``not_domestic`` outside the ten
        leagues; ``unavailable`` when the teams or the past prices cannot be read, so the list fails closed."""
        from .. import priced_groups

        if fixture.get("league") not in pick_evidence.DOMESTIC:
            return "not_domestic"
        try:
            teams = self._teams.teams(str(fixture.get("event_id") or ""), now)
            if not teams or None in teams or not self._history.loaded(now):
                return "unavailable"
            history = self._history.subset(now, fixture["league"], teams)
        except Exception as exc:  # the card must never fail for its evidence
            logger.warning("Most likely's check unavailable for %s (%s)", fixture.get("event_id"), type(exc).__name__)
            return "unavailable"
        markets: list = []
        stamp = (self._history._mtime, self._markets._mtime)
        if stamp != self._answers_stamp or len(self._answers) > ANSWERS_KEPT:
            self._answers, self._answers_stamp = {}, stamp
        answers, event = self._answers, str(fixture.get("event_id") or "")

        def check(option: Mapping[str, Any], options: List[dict]) -> bool:
            key = (event, option.get("market"), option.get("side"), option.get("line"), option.get("chance"))
            if key not in answers:
                if option.get("market") in new_markets.MARKETS and not markets:
                    try:
                        markets.append(self._markets.get(now))
                    except Exception as exc:  # no new-market chances: those bets are not backed
                        logger.warning("Most likely's new-market chances unavailable (%s)", type(exc).__name__)
                        markets.append((None, None))
                chances, since = markets[0] if markets else (None, None)
                try:
                    answers[key] = priced_groups.pick_evidence_v2(
                        option, fixture, history=history, team_ids=teams, options=options, chances=chances,
                        chances_since=since) is not None
                except Exception as exc:
                    logger.warning("Most likely's check skipped a bet (%s)", type(exc).__name__)
                    answers[key] = False
            return answers[key]
        return check

    def attach(self, card: MutableMapping[str, Any], canonical_results, *, now) -> None:
        """As ``PickEvidence.attach``, with Priced like this (``pick-evidence.v2``)."""
        from .. import priced_groups

        block = card.get("recommendations")
        if not isinstance(block, MutableMapping):
            return
        fixture, metrics = card.get("fixture") or {}, card.get("metrics") or {}
        figures = {"result_chances": metrics.get("result_probabilities"), "goals_expected": metrics.get("team_goals"),
                   "corners_expected": _corners(canonical_results)}
        history, teams = [], None
        if fixture.get("league") in pick_evidence.DOMESTIC and block.get("most_likely"):
            try:
                teams = self._teams.teams(str(fixture.get("event_id") or ""), now)
                history = self._history.subset(now, fixture["league"], teams) if teams else []
            except Exception as exc:  # the card must never fail for its evidence
                logger.warning("Priced like this history unavailable for %s (%s)", fixture.get("event_id"),
                               type(exc).__name__)
                history, teams = [], None
        chances, chances_since = None, None
        if teams and any((item or {}).get("market") in new_markets.MARKETS for item in block.get("most_likely") or []):
            try:
                chances, chances_since = self._markets.get(now)
            except Exception as exc:  # the card must never fail for its evidence
                logger.warning("Priced like this new-market chances unavailable (%s)", type(exc).__name__)
        try:
            built = priced_groups.build_v2(block, fixture, history=history, team_ids=teams, figures=figures,
                                           chances=chances, chances_since=chances_since)
        except Exception as exc:
            logger.warning("Priced like this skipped for %s (%s)", fixture.get("event_id"), type(exc).__name__)
            return
        if built["story"]:
            block["story"] = built["story"]
        if built["evidence"]:
            block["evidence"] = built["evidence"]
        for index, evidence in built["picks"].items():
            block["most_likely"][index]["evidence"] = evidence
