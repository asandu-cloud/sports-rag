"""Canonical data platform CLI — ``spixctl``.

Entry points
------------
``init-db``
    Apply Alembic migrations to create/upgrade the schema.

``bootstrap --competition EPL --season 2025 [--no-players]``
    Full backfill of a competition + season. Idempotent.

``refresh [--competition EPL] [--season 2025] [--lookback-days 7]``
    Incremental refresh driven by ``sync_watermarks``.

``refresh-season [--season 2025]``
    Run the complete, fail-fast weekly refresh for both the canonical platform
    and the legacy Output/Chroma/model path that serves live predictions.

``match-reads --league EPL --date 2026-09-06 [--persist]``
    Generate fixture-level Match Read drafts from one shared canonical slate.
    The default is review-only; ``--persist`` stores immutable shadow records
    but never sends Discord messages or creates tracked public releases.

``publish-match-reads --league EPL --date 2026-09-06 [--dry-run]``
    Explicitly promote fresh, reviewed persisted Match Reads to the public
    website surface.  This is intentionally separate from generation.

``match-read-cycle --once [--mode shadow|website]``
    One scheduler-safe Match Read refresh. It reads the upcoming fixture
    schedule from the platform database, records every check, and only in
    explicit ``website`` mode promotes fresh final-window cards.

``build-features [--competition EPL] [--season 2025]``
    Import feature snapshots from existing ``Output/*_feature_engineering``
    JSON files — useful for bringing historical data into the DB without
    re-running the pull/FE pipeline.

``build-canonical-features [--competition Eredivisie] [--season 2025]``
    Build feature snapshots directly from canonical fixture/team/player stats.
    This is the generic path for newly onboarded leagues and does not depend
    on a bespoke ``Output/`` script folder.

``research-build [--competition EPL] [--season 2025]``
    Atomically replace descriptive research peer ranks from canonical data.
    Omitting both filters rebuilds every stored competition and season.

``home-wins [--out PATH]``
    Rebuild the home page's wins reel (``Index/home_wins.json``): last full week's best wins as the board showed
    them at kickoff, with the week's whole record. Read only; the daily refresh runs it at the end.

``priced-history [--out PATH] [--football-data-only]``
    Rebuild Priced like this's past-prices file (``Index/priced_history.sqlite3``, D156): football-data's seasons
    fitted once and reused while that file is unchanged, then this season's matches. Written whole and swapped in.

``price-table [--out PATH] [--archive PATH]``
    Add every match that kicked off since the last build to the price table (``Index/price_table.sqlite3``, Spix's
    picks phase 0, D156): each bookmaker's last price before kickoff for every bet, from the odds archive. Read only
    on the archive; never touches platform.db.

``market-results [--out PATH] [--regrade-cards]``
    Grade every option in the price table for each match that has finished since the last run (table ``results`` in
    ``Index/price_table.sqlite3``, phase 0, D156). Reads the platform database briefly inside the gate.
    ``--regrade-cards`` grades the stored card bets again instead, once and by hand (D172).

``match-before-kickoff [--out PATH]``
    Keep each newly kicked-off match as it stood before kickoff (table ``matches`` in ``Index/price_table.sqlite3``,
    phase 0, D156): the read the board showed at kickoff, the line-ups named before it, the referee. Reads the
    platform database inside the gate.

``mixed-parlays-day [--out PATH] [--dry-run]``
    Pick today's mixed parlays from the odds archived so far and record them once (``Index/mixed_parlays.sqlite3``,
    D171). Runs by itself after the first ``sync-schedule`` past 11:00 Romanian time.

``mixed-parlays-settle [--out PATH]``
    Grade the recorded mixed parlays and note their odds three hours on and at kickoff (D171), after the results.

``shadow-picks [--out PATH]``
    Record what each candidate Most likely rule would have picked from every read kept before kickoff
    (``Index/shadow_picks.sqlite3``, phase 0, D156). Shown nowhere; reads only the price table's file.

``bet-tracker [--once] [--db PATH]``
    Follow members' tracked bets live and queue their messages (tracker D143). Off unless ``SPIX_BET_TRACKER=on``;
    ``--db`` runs it on another file whatever the switch, for a dry run.

``fixtures-live [--once]``
    The Fixtures tab's live poller (tracker D144): the public leagues' matches every minute while live, and the bet
    tracker from the same answers when ``SPIX_BET_TRACKER=on``. Off unless ``SPIX_FIXTURES_TAB=on``, the one switch
    for all live API-Football spending here: live minutes, tracked bets settling and the board's live answers (D153;
    the tab itself always answers). While it runs, run it instead of ``bet-tracker``.

``migrate-users [--sqlite-path ...] [--dry-run]``
    Copy users / subscription_events / referrals from
    ``Index/predictions.db`` into the canonical tables.

``status``
    Print watermarks + recent sync runs.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
import logging
import sys
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, List, Mapping, Optional

from sqlalchemy import select

from .config import SETTINGS
from .db import session_scope
from .models import SyncRun, SyncWatermark

logger = logging.getLogger("spixctl")


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def cmd_init_db(args) -> int:
    from alembic import command
    from alembic.config import Config

    here = Path(__file__).resolve().parent
    cfg = Config(str(here / "alembic.ini"))
    cfg.set_main_option("script_location", str(here / "alembic"))
    cfg.set_main_option("sqlalchemy.url", SETTINGS.database_url)
    command.upgrade(cfg, "head")
    print(f"[init-db] Schema upgraded on {SETTINGS.database_url}")
    return 0


def cmd_research_build(args) -> int:
    from .services import refresh_coordination
    from .services.research_profiles import ResearchProfileService

    # A writer: inside refresh-season it inherits the refresh's gate; by hand it stops while a refresh runs.
    try:
        with refresh_coordination.data_access(writer=True):
            result = ResearchProfileService().build(season=args.season, competition=args.competition)
    except refresh_coordination.RefreshBusy as exc:
        print(f"[research-build] {exc} Research keeps its last ranks.")
        return 1
    print(json.dumps(result, indent=2))
    return 0


def cmd_fixtures_live(args) -> int:
    import logging
    from .services import live_feed

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    return live_feed.run(once=args.once)


def cmd_bet_tracker(args) -> int:
    import logging
    from .services import bet_tracker
    from .services.bet_tracker_store import Store

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    store = Store(args.db) if args.db else None
    try:
        return bet_tracker.run(once=args.once, store=store)
    finally:
        if store is not None:
            store.close()


def cmd_priced_history(args) -> int:
    from .services import priced_history_store

    try:
        fresh = []
        if not args.football_data_only:
            from .repositories.pick_evidence import PickEvidenceRepository
            from .services.fixture_prices import Archive
            from .services.refresh_coordination import read_gate

            fresh = priced_history_store.platform_rows(
                repository=PickEvidenceRepository(), archive=Archive(), gate=read_gate,
                after_season=priced_history_store.last_football_data_season(priced_history_store.FOOTBALL_DATA))
        counts = priced_history_store.build(args.out or priced_history_store.DEFAULT_PATH,
                                            football_data=priced_history_store.FOOTBALL_DATA, fresh_rows=fresh)
    except Exception as exc:  # a failure is a warning: the website keeps the last file
        print(f"[priced-history] Not rebuilt ({type(exc).__name__}); the website keeps the last file.")
        return 1
    print(f"[priced-history] {counts['football_data']} football-data matches ({counts['fitted']} fitted, "
          f"{counts['left_out']} left out), {counts['platform']} from this season, "
          f"{counts['corners_lines']} corners lines.")
    return 0


def cmd_price_table(args) -> int:
    from .services import price_table

    try:
        counts = price_table.build(args.out or price_table.DEFAULT_PATH, archive_path=args.archive or price_table.ARCHIVE)
    except Exception as exc:  # best effort: the table keeps what it had
        print(f"[price-table] Not updated ({type(exc).__name__}); the table keeps what it had.")
        return 1
    print(f"[price-table] {counts['fixtures']} matches added, {counts['prices']} prices.")
    return 0


def cmd_market_results(args) -> int:
    from .services import market_results, price_table
    from .services.refresh_coordination import read_gate

    if args.regrade_cards:  # once, by hand: a failure must be seen, not retried
        counts = market_results.regrade_cards(
            args.out or price_table.DEFAULT_PATH, lambda ids: market_results.stored_matches(ids, gate=read_gate))
        print(f"[market-results] Card bets graded again: {counts['checked']} in {counts['matches']} matches, "
              f"{counts['changed']} changed in {counts['matches_changed']} matches; {counts['left']} matches left as "
              "they were (no card count).")
        return 0
    try:
        counts = market_results.grade_pending(
            args.out or price_table.DEFAULT_PATH,
            lambda ids: market_results.stored_matches(ids, gate=read_gate))
    except Exception as exc:  # best effort: the next run grades what this one could not
        print(f"[market-results] Not graded ({type(exc).__name__}); the next run tries again.")
        return 1
    print(f"[market-results] {counts['matches']} matches graded, {counts['results']} results.")
    return 0


def cmd_priced_markets(args) -> int:
    from .services import priced_markets_store
    from .services.refresh_coordination import read_gate

    try:
        counts = priced_markets_store.build(args.out or priced_markets_store.DEFAULT_PATH, gate=read_gate)
    except Exception as exc:  # a failure is a warning: the website keeps the last file
        print(f"[priced-markets] Not rebuilt ({type(exc).__name__}); the website keeps the last file.")
        return 1
    print(f"[priced-markets] {counts['matches']} matches, {counts['rows']} rows "
          f"(price table {counts['sources']['price_table']}, OddsPapi {counts['sources']['oddspapi']}), "
          f"since {counts['since']}.")
    return 0


def cmd_match_before_kickoff(args) -> int:
    from .services import home_wins, match_before_kickoff, price_table
    from .services.refresh_coordination import read_gate

    try:
        counts = match_before_kickoff.build(
            args.out or price_table.DEFAULT_PATH,
            load_cards=lambda days, now: home_wins.shown_at_kickoff(days, now=now, gate=read_gate, shadow=True),
            load_fixtures=lambda ids: match_before_kickoff.stored_fixtures(ids, gate=read_gate))
    except Exception as exc:  # best effort: the next run adds what this one could not
        print(f"[match-before-kickoff] Not updated ({type(exc).__name__}); the next run tries again.")
        return 1
    print(f"[match-before-kickoff] {counts['matches']} matches added ({counts['with_read']} with the read shown at "
          f"kickoff, {counts['with_lineups']} with line-ups).")
    return 0


def cmd_mixed_parlays_day(args) -> int:
    from .services import mixed_parlays_store

    try:
        found = mixed_parlays_store.run_day(args.out or mixed_parlays_store.DEFAULT_PATH, dry_run=args.dry_run)
    except Exception as exc:  # best effort: the next hour tries again
        print(f"[mixed-parlays] Not run ({type(exc).__name__}); the next hour tries again.")
        return 1
    print(f"[mixed-parlays] {found.get('day', 'Today')}: {found['status'].replace('_', ' ')}"
          + (f", {found['bets']} bets, {found['parlays']} parlays." if "bets" in found else "."))
    return 0


def cmd_mixed_parlays_settle(args) -> int:
    from .services import mixed_parlays_store

    try:
        counts = mixed_parlays_store.settle(args.out or mixed_parlays_store.DEFAULT_PATH)
    except Exception as exc:  # best effort: the next run settles what this one could not
        print(f"[mixed-parlays] Not settled ({type(exc).__name__}); the next run tries again.")
        return 1
    print(f"[mixed-parlays] {counts['bets']} bets graded, {counts['parlays']} parlays settled, "
          f"{counts['odds']} later odds noted.")
    return 0


def _mixed_parlays_after_sync() -> None:
    """Today's mixed parlays (D171), once the schedule sync has let go of the database: its referees are fresh. Never
    changes the sync's answer."""
    try:
        from .services import mixed_parlays_store
        logger.info("mixed parlays: %s", mixed_parlays_store.run_day())
    except Exception as exc:
        logger.warning("mixed parlays not run (%s); the next hour tries again", type(exc).__name__)


def _pick_signals_after_sync() -> None:
    """The coming matches' signals for Spix's picks (D181), after the parlays. Never changes the sync's answer."""
    try:
        from .services import pick_signals_store
        logger.info("pick signals: %s", pick_signals_store.build())
    except Exception as exc:
        logger.warning("pick signals not written (%s); the next hour tries again", type(exc).__name__)


def cmd_shadow_picks(args) -> int:
    from .services import shadow_picks

    try:
        counts = shadow_picks.record(args.out or shadow_picks.DEFAULT_PATH)
    except Exception as exc:  # best effort: the next run records what this one could not
        print(f"[shadow-picks] Not recorded ({type(exc).__name__}); the next run tries again.")
        return 1
    print(f"[shadow-picks] {counts['reads']} reads recorded, {counts['picks']} picks.")
    return 0


def cmd_oddspapi_history(args) -> int:
    """Past prices from OddsPapi for the new markets (D158): list, then fetch; the key is never printed."""
    import os

    from dotenv import load_dotenv

    from . import oddspapi
    from .services import oddspapi_history as oh
    from .services.refresh_coordination import RefreshBusy

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    key = os.environ.get("ODDSPAPI_API_KEY")
    if not key:
        print("[oddspapi-history] ODDSPAPI_API_KEY is not set.")
        return 2
    catalogue = oh.load_catalogue()
    if not catalogue:
        print("[oddspapi-history] No cached /v4/markets answer; the run never pays for the market list unasked.")
        return 2
    try:
        fixtures = oh.our_fixtures(args.since, args.until or oh.NOW().date().isoformat())
    except RefreshBusy as exc:
        print(f"[oddspapi-history] {exc}")
        return 1
    conn = oh.open_store(args.out or oh.DEFAULT_PATH)
    try:
        out = oh.run(conn, oh.make_client(key, args.cap), fixtures, catalogue, cap=args.cap,
                     window_days=args.window_days, books=args.books, limit=args.limit, leagues=args.leagues)
    except (oddspapi.OddsPapiError, oddspapi.BudgetExceeded) as exc:  # their messages never hold the URL or key
        print(f"[oddspapi-history] stopped: {exc}. What was fetched is kept; a rerun carries on.")
        return 1
    finally:
        conn.close()
    print("[oddspapi-history] " + ", ".join(f"{k} {v}" for k, v in out.items()))
    return 0


def cmd_home_wins(args) -> int:
    from .services import home_wins
    from .services.refresh_coordination import RefreshBusy

    try:
        reel = home_wins.build(args.out or home_wins.DEFAULT_PATH)
    except RefreshBusy as exc:
        print(f"[home-wins] {exc} The home page keeps its last reel.")
        return 1
    if not reel.get("week"):
        print("[home-wins] No full week with graded picks since the lists went live: the reel is empty.")
        return 0
    start, end = (date.fromisoformat(reel["week"][key]) for key in ("from", "to"))
    days = f"{start.day} to {end.day} {end:%b}" if start.month == end.month else f"{start:%-d %b} to {end:%-d %b}"
    record = ", ".join(f"{row['list']} won {row['won']} of {row['picks']}" for row in reel["record"])
    print(f"[home-wins] {days}: {len(reel['wins'])} wins on the reel ({record}).")
    return 0


def cmd_bootstrap(args) -> int:
    from .storage import PayloadArchiver
    from .sync import ApiFootballClient, bootstrap_season

    client = ApiFootballClient()
    summary: List[dict] = []
    # Commit each competition-season slice independently.  A historical
    # backfill can take hours and thousands of provider calls; retaining
    # completed slices makes an interruption resumable instead of rolling the
    # whole import back in one giant transaction.  ``bootstrap_season`` itself
    # remains idempotent through its upserts and payload digests.
    for code in args.competition:
        for year in args.season:
            with session_scope() as session:
                archiver = PayloadArchiver(session) if args.archive else None
                res = bootstrap_season(
                    session,
                    client=client,
                    code=code,
                    year=year,
                    fetch_players=not args.no_players,
                    archiver=archiver,
                    finished_only=not args.include_unfinished,
                )
                summary.append({"competition": code, "season": year, **res})
    print(json.dumps(summary, indent=2, default=str))
    return 0


def cmd_refresh(args) -> int:
    from .storage import PayloadArchiver
    from .sync import ApiFootballClient, incremental_refresh

    client = ApiFootballClient()
    codes = args.competition or None
    years = args.season or None
    with session_scope() as session:
        archiver = PayloadArchiver(session) if args.archive else None
        res = incremental_refresh(
            session,
            client=client,
            codes=codes,
            years=years,
            lookback_days=args.lookback_days,
            fetch_players=not args.no_players,
            archiver=archiver,
            short_transactions=True,
            lookahead_days=args.lookahead_days,
        )
    print(json.dumps(res, indent=2, default=str))
    return 1 if res.get("error_count") else 0


def cmd_backfill_events(args) -> int:
    from .db import get_sessionmaker
    from .services.refresh_coordination import RefreshBusy
    from .sync import ApiFootballClient
    from .sync.events_backfill import backfill_events

    client = None if args.dry_run else ApiFootballClient()
    try:
        result = backfill_events(get_sessionmaker(), client, since=args.since, limit=args.limit, dry_run=args.dry_run)
    except (RefreshBusy, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1
    print(json.dumps(result, indent=2))
    return 1 if result["errors"] else 0


def cmd_remark_substitutes(args) -> int:
    from .db import get_sessionmaker
    from .services.refresh_coordination import RefreshBusy
    from .sync.substitutes import remark_substitutes

    try:
        result = remark_substitutes(get_sessionmaker(), since=args.since, dry_run=args.dry_run)
    except RefreshBusy as exc:
        logger.error("%s", exc)
        return 1
    print(json.dumps(result, indent=2))
    return 0


def cmd_sync_schedule(args) -> int:
    from .services.fixture_schedule import sync_fixture_schedule
    from .config import DEFAULT_MATCH_READ_WORKER_LEAGUES
    result = sync_fixture_schedule(codes=args.competition or DEFAULT_MATCH_READ_WORKER_LEAGUES,
                                  years=args.season, days_ahead=args.days_ahead,
                                  if_stale_hours=args.if_stale_hours)
    print(json.dumps(result, indent=2, default=str))
    return 1 if result["errors"] else 0


def cmd_refresh_season(args) -> int:
    """Run the single operator command that keeps both active data paths aligned.

    After ``cmd_refresh_season_outside_gate`` it runs only the database stages, and ``args.gated_stages_ok`` says
    whether those passed: a failed legacy step alone fails the run but need not keep the board closed (D140).
    """
    from .season_refresh import report_json, run_refresh_season

    split = getattr(args, "outside_report", None) is not None
    try:
        report = run_refresh_season(args, phase="inside" if split else "all")
    except ValueError as exc:
        logger.error("Invalid refresh-season request: %s", exc)
        return 2
    print(report_json(report))
    # From the database stages' own results, not the joined report's first failure (which names the legacy step
    # when both failed): any of them failing keeps the board closed.
    from .season_refresh import OUTSIDE_GATE
    args.gated_stages_ok = report.failed_stage is None or split and not any(
        stage.status == "failed" for stage in report.stages if stage.name not in OUTSIDE_GATE)
    return 0 if report.succeeded else 1


def cmd_refresh_season_outside_gate(args) -> None:
    """The stages that never touch the platform database, run before the gate is taken (D140)."""
    from .season_refresh import run_refresh_season

    args.outside_report = run_refresh_season(args, phase="outside")
    if args.outside_report.failed_stage:
        logger.error("refresh-season: %s failed; the database stages still run, and the run reports a failure",
                     args.outside_report.failed_stage)


def cmd_build_canonical_features(args) -> int:
    """Build live-compatible snapshots from canonical API-Football data."""
    from .sync.features_from_canonical import build_feature_snapshots_from_canonical

    as_of = date.fromisoformat(args.as_of) if args.as_of else None
    with session_scope() as session:
        result = build_feature_snapshots_from_canonical(
            session,
            codes=args.competition or None,
            seasons=args.season or None,
            as_of_date=as_of,
        )
    print(json.dumps(result, indent=2, default=str))
    return 0


def cmd_match_reads(args) -> int:
    """Generate reviewable fixture-level Match Reads, optionally persisting them.

    This is intentionally an operator/shadow command.  It has no Discord,
    website, webhook, or ``PublicationService`` side effect, including when
    ``--persist`` is supplied.
    """
    rag_root = Path(__file__).resolve().parents[1] / "rag_ingest"
    if str(rag_root) not in sys.path:
        sys.path.insert(0, str(rag_root))
    try:
        from rendering.match_read_dispatch import generate_match_reads_sync
    except ImportError:
        from Scripts.rag_ingest.rendering.match_read_dispatch import generate_match_reads_sync  # type: ignore[import]

    lineup_provider = None
    if args.stage == "confirmed_lineups":
        try:
            from lineup_context import get_confirmed_lineup_context_for_event
        except ImportError:
            from Scripts.rag_ingest.lineup_context import get_confirmed_lineup_context_for_event  # type: ignore[import]
        lineup_provider = get_confirmed_lineup_context_for_event

    summaries = []
    failed = False
    for league in args.league:
        run = generate_match_reads_sync(
            league,
            args.date,
            stage=args.stage,
            persist=args.persist,
            lineup_provider=lineup_provider,
        )
        failed = failed or bool(run.fixtures and not run.drafts)
        summaries.append(_match_read_run_summary(run))
    print(json.dumps({
        "mode": "persisted-shadow" if args.persist else "review-only",
        "runs": summaries,
    }, indent=2, default=str))
    return 1 if failed else 0


def cmd_publish_match_reads(args) -> int:
    """Promote already-reviewed, current Match Reads to the website.

    This command never fetches fixtures, evaluates a model, or posts to
    Discord.  It is the deliberate operator release step after a shadow run,
    and the service refuses stale or already-started cards.
    """
    from .services.match_read_release import MatchReadReleaseError, MatchReadReleaseService

    service = MatchReadReleaseService()
    reports = []
    try:
        for league in args.league:
            reports.append(service.release_matchday_to_website(
                league=league,
                target_date=args.date,
                max_age_minutes=args.max_age_minutes,
                dry_run=args.dry_run,
            ))
    except (MatchReadReleaseError, ValueError) as exc:
        logger.error("Could not publish Match Reads: %s", exc)
        return 2
    print(json.dumps({
        "mode": "website-release-dry-run" if args.dry_run else "website-release",
        "reports": reports,
    }, indent=2, default=str))
    return 0


def cmd_match_read_cycle(args) -> int:
    """Run one durable scheduled Match Read cycle.

    This command intentionally has no daemon loop. A local or cloud scheduler
    should invoke it every ten minutes; leases make an accidental overlap a
    harmless skipped run rather than duplicate public tracking exposure.
    """
    from contextlib import nullcontext
    from .config import load_match_read_worker_settings
    from .services.match_read_cycle import MatchReadCycleService
    from .services.worker_runtime import prevent_idle_sleep

    settings = load_match_read_worker_settings()
    if args.league:
        settings = replace(settings, leagues=tuple(args.league))
    service = MatchReadCycleService(settings=settings)
    with nullcontext() if args.dry_run else prevent_idle_sleep():
        report = service.run_once(
            mode=args.mode,
            now=args.now,
            dry_run=args.dry_run,
        )
    print(json.dumps(report.as_dict(), indent=2, default=str))
    if not args.dry_run:
        from .services import ops_alerts
        ops_alerts.match_read_cycle(report.as_dict())
    # A concurrent scheduled invocation is expected operational behaviour,
    # not a failed health check. Actual planner/dispatcher/release errors use
    # a non-zero exit so cron/PaaS can alert on them.
    return 1 if report.errors else 0


def cmd_settlement_recovery(args) -> int:
    from pathlib import Path
    from uuid import uuid4
    from datetime import datetime, timedelta, timezone
    from .services.historical_settlement import HistoricalSettlementRecovery, SavedProviderEvidence
    from .services.measurement_runtime import MeasurementRuntime, CONTROL, BudgetExceeded
    from .services.measurement_cycle import LEASE
    from .repositories.match_read_cycle import MatchReadCycleRepository
    from .services.refresh_coordination import data_access, RefreshBusy
    if not args.apply_plan:
        cutoff = args.cutoff
        if cutoff is None:
            cutoff = MeasurementRuntime().state(CONTROL).get("after_recommendation_id")
        if cutoff is None:
            raise ValueError("Specify --cutoff or activate prospective measurement first")
        recovery = HistoricalSettlementRecovery(evidence=SavedProviderEvidence(args.evidence_directory))
        plan = recovery.plan(cutoff=int(cutoff))
        args.plan_out.parent.mkdir(parents=True, exist_ok=True)
        with args.plan_out.open("x") as handle:
            json.dump(plan, handle, indent=2)
        print(json.dumps({k: v for k, v in plan.items() if k != "entries"}, indent=2))
        return 0
    plan = json.loads(args.apply_plan.read_text())
    recovery = HistoricalSettlementRecovery(evidence=SavedProviderEvidence(plan["evidence_directory"]))
    leases, owner = MatchReadCycleRepository(), uuid4().hex
    now = datetime.now(timezone.utc)
    try:
        with data_access():
            if not leases.acquire_lease(lease_key=LEASE, owner_id=owner, ttl_seconds=120, now=now):
                raise RefreshBusy("Measurement worker is active; retry recovery later")
            def guard():
                instant = datetime.now(timezone.utc)
                if instant >= now + timedelta(seconds=50) or not leases.owns_lease(lease_key=LEASE, owner_id=owner, now=instant):
                    raise BudgetExceeded("Recovery lease/deadline expired; resume with the same plan")
            try:
                report = recovery.apply(plan, guard=guard)
            finally:
                leases.release_lease(lease_key=LEASE, owner_id=owner)
        print(json.dumps(report, indent=2))
        return int(bool(report["counts"].get("conflict")))
    except RefreshBusy as exc:
        print(json.dumps({"status": "deferred", "reason": str(exc), "api_calls": 0, "writes": 0}))
        return 1


def cmd_measurement(args) -> int:
    from .services.measurement_runtime import MeasurementRuntime
    runtime = MeasurementRuntime()
    if args.command == "measurement-status":
        result = runtime.status()
    elif args.command == "measurement-enable":
        result = runtime.activate()
    elif args.command == "measurement-disable":
        runtime.deactivate()
        result = runtime.status()
    else:
        from .services.measurement_cycle import run_measurement_cycle
        kinds = ("settlement",) if args.settlement_only else ("closing",) if args.closing_only else ("closing", "settlement")
        result = run_measurement_cycle(dry_run=args.dry_run, kinds=kinds)
        if not args.dry_run:
            from .services import ops_alerts
            ops_alerts.measurement_cycle(result)
    print(json.dumps(result, indent=2, default=str))
    return int(bool(result.get("errors")) or result.get("status") == "error")


def _match_read_run_summary(run: Any) -> dict:
    fixtures = []
    for item in run.fixtures:
        draft = item.draft
        record = item.record or {}
        fixtures.append({
            "event_id": item.event_id,
            "fixture": item.fixture_label,
            "status": draft.status if draft is not None else None,
            "thesis": draft.thesis if draft is not None else None,
            "selections": _match_read_selection_summary(draft) if draft is not None else [],
            "alternative_candidate_count": len(
                (draft.game_script.get("alternative_candidates") or []) if draft is not None else []
            ),
            "persisted_match_read_id": record.get("id"),
            "persisted_created": record.get("created"),
            "error": item.error,
        })
    return {
        "league": run.league,
        "date": run.target_date.isoformat(),
        "stage": run.stage,
        "fixture_count": len(run.fixtures),
        "draft_count": len(run.drafts),
        "persisted_count": len(run.records),
        "performance": getattr(run, "performance", {}),
        "fixtures": fixtures,
        "notes": list(run.notes),
    }


def _match_read_selection_summary(draft: Any) -> list[dict]:
    rows = []
    for spec in draft.selections:
        result_index = int(spec["result_index"])
        result = draft.canonical_results[result_index]
        market = result.get("market") if isinstance(result, Mapping) else {}
        decision = result.get("decision") if isinstance(result, Mapping) else {}
        quote = decision.get("quote") if isinstance(decision, Mapping) else {}
        rows.append({
            "role": spec["role"],
            "market": (market or {}).get("group"),
            "pick": _match_read_pick_label(quote),
            "odds": (quote or {}).get("odds"),
            "bookmaker": (quote or {}).get("bookmaker"),
            "confidence": (decision or {}).get("confidence"),
            "value_edge": (decision or {}).get("value_edge"),
        })
    return rows


def _match_read_pick_label(quote: Any) -> Optional[str]:
    if not isinstance(quote, Mapping):
        return None
    side = str(quote.get("side") or "").strip()
    if not side:
        return None
    line = quote.get("line")
    if line is None:
        return side.title()
    try:
        return f"{side.title()} {float(line):g}"
    except (TypeError, ValueError):
        return side.title()


def _parse_iso_datetime(value: str) -> datetime:
    raw = str(value or "").strip()
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("timestamp must use ISO-8601 format.") from exc
    return parsed


def cmd_build_features(args) -> int:
    from .sync import build_feature_snapshots_from_files

    codes = args.competition or None
    years = args.season or None
    as_of = date.fromisoformat(args.as_of) if args.as_of else None
    with session_scope() as session:
        res = build_feature_snapshots_from_files(
            session,
            codes=codes,
            seasons=years,
            as_of_date=as_of,
            auto_fetch_teams=not args.no_fetch_teams,
        )
    print(json.dumps(res, indent=2, default=str))
    return 0


def cmd_migrate_users(args) -> int:
    from .compat import migrate_sqlite_users

    sqlite_path = Path(args.sqlite_path) if args.sqlite_path else None
    counts = migrate_sqlite_users(sqlite_path=sqlite_path, dry_run=args.dry_run)
    print(json.dumps(counts, indent=2))
    return 0


def cmd_migrate_predictions(args) -> int:
    from .compat import migrate_sqlite_predictions

    sqlite_path = Path(args.sqlite_path) if args.sqlite_path else None
    counts = migrate_sqlite_predictions(sqlite_path=sqlite_path, dry_run=args.dry_run)
    print(json.dumps(counts, indent=2))
    return 0


def cmd_migrate_parlays(args) -> int:
    from .compat import migrate_sqlite_parlay_sessions

    sqlite_path = Path(args.sqlite_path) if args.sqlite_path else None
    counts = migrate_sqlite_parlay_sessions(sqlite_path=sqlite_path, dry_run=args.dry_run)
    print(json.dumps(counts, indent=2))
    return 0


def cmd_migrate_live(args) -> int:
    from .compat import migrate_sqlite_live

    sqlite_path = Path(args.sqlite_path) if args.sqlite_path else None
    counts = migrate_sqlite_live(
        sqlite_path=sqlite_path,
        dry_run=args.dry_run,
        keep_rows_per_fixture=args.keep_rows_per_fixture,
    )
    print(json.dumps(counts, indent=2))
    return 0


def cmd_kb_refresh(args) -> int:
    from .kb import refresh_kb

    upserter = None
    if args.dry_run:
        upserter = lambda _docs: 0  # noqa: E731
    backend = None
    if getattr(args, "vector_backend", None) and not args.dry_run:
        from .vectors.factory import build_backend
        backend = build_backend(args.vector_backend)
    stats = refresh_kb(batch_size=args.batch_size, chroma_upserter=upserter, vector_backend=backend,
                       dry_run=args.dry_run)
    print(json.dumps(stats, indent=2))
    return 1 if stats.get("error_count") or (not args.dry_run and stats.get("pending_embed")) else 0


def cmd_kb_enqueue_all(args) -> int:
    from .kb import enqueue_all_entities

    codes = args.competition or None
    counts = enqueue_all_entities(competitions=codes)
    print(json.dumps(counts, indent=2))
    return 0


def cmd_kb_migrate_fixture_doc_ids(args) -> int:
    from .kb import migrate_fixture_document_ids

    stats = migrate_fixture_document_ids(
        competitions=args.competition or None,
        dry_run=args.dry_run,
    )
    print(json.dumps(stats, indent=2))
    return 0


def cmd_kb_status(args) -> int:
    from .repositories.kb import KBDocumentRepository

    repo = KBDocumentRepository()
    print(json.dumps({
        "queue": repo.queue_stats(),
        "docs": repo.count(),
        "pending_embed": len(repo.list_pending_embed()),
    }, indent=2))
    return 0


def cmd_health(args) -> int:
    from .observability import build_health_report

    report = build_health_report(include_data_quality=not args.quick)
    print(json.dumps(report.as_dict(), indent=2, default=str))
    if report.status == "error":
        return 2
    if report.status == "warn":
        return 1
    return 0


def cmd_registry(args) -> int:
    from .registry import load_registry

    registry = load_registry()
    rows = []
    for entry in registry.filter(label=args.label, competition_type=args.type, enabled_only=not args.all):
        rows.append({
            "code": entry.code,
            "name": entry.name,
            "country": entry.country,
            "type": entry.competition_type,
            "tier": entry.tier,
            "providers": list(entry.providers.keys()),
            "labels": list(entry.labels),
            "enabled": entry.enabled,
        })
    print(json.dumps({"version": registry.version, "count": len(rows), "entries": rows}, indent=2))
    return 0


def cmd_replay(args) -> int:
    from datetime import date as _date
    from .replay import ReplayScope, build_plan, ReplayExecutor

    scope = ReplayScope(
        fixture_api_ids=args.fixture or (),
        date_from=_date.fromisoformat(args.date_from) if args.date_from else None,
        date_to=_date.fromisoformat(args.date_to) if args.date_to else None,
        competition_codes=tuple(args.competition or ()),
        season_years=tuple(args.season or ()),
        kb_entities=tuple(
            tuple(item.split(":", 1)) if ":" in item else (item, "")
            for item in (args.kb_entity or ())
        ),
    )
    plan = build_plan(scope)
    print(json.dumps({"plan": plan.summary()}, indent=2))
    if args.plan_only:
        return 0

    if args.no_executor:
        return 0

    # No-op executor for operators running offline — prints the plan and
    # stops. A production build would pass a real API-Football client here.
    def _noop(api_id):
        return None

    executor = ReplayExecutor(
        fetch_fixture_row=_noop,
        kb_enqueuer=lambda etype, ekey, reason: 0,
    )
    result = executor.execute(plan)
    print(json.dumps(result.as_dict(), indent=2, default=str))
    return 0


def cmd_status(args) -> int:
    with session_scope() as session:
        watermarks = session.scalars(select(SyncWatermark)).all()
        recent = session.scalars(
            select(SyncRun).order_by(SyncRun.started_at.desc()).limit(20)
        ).all()
        out = {
            "database_url": SETTINGS.database_url,
            "platform_enabled": SETTINGS.platform_enabled,
            "raw_archive_backend": SETTINGS.raw_archive_backend,
            "raw_archive_root": str(SETTINGS.raw_archive_root),
            "watermarks": [{
                "scope": w.scope,
                "last_cursor": w.last_cursor,
                "last_successful_at": w.last_successful_at.isoformat() if w.last_successful_at else None,
            } for w in watermarks],
            "recent_runs": [{
                "id": r.id,
                "kind": r.run_kind,
                "scope": r.scope,
                "status": r.status,
                "started_at": r.started_at.isoformat() if r.started_at else None,
                "finished_at": r.finished_at.isoformat() if r.finished_at else None,
                "stats": r.stats,
            } for r in recent],
        }
    print(json.dumps(out, indent=2, default=str))
    return 0


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spixctl", description="Betting RAG data platform CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init-db", help="Apply Alembic migrations to the configured DATABASE_URL")
    _add_common_args(p)
    p.set_defaults(func=cmd_init_db)

    p = sub.add_parser("research-build", help="Atomically rebuild canonical research peer ranks")
    _add_common_args(p)
    p.add_argument("--season", type=int, help="Starting year; omit for all stored seasons")
    p.add_argument("--competition", help="Competition code; referee ranks still use all competitions")
    p.set_defaults(func=cmd_research_build)

    p = sub.add_parser("priced-history", help="Rebuild Priced like this's past-prices file (D156)")
    p.add_argument("--out", type=Path, help="Where to write it; default Index/priced_history.sqlite3")
    p.add_argument("--football-data-only", action="store_true",
                   help="Leave out this season's matches (no platform database read)")
    p.set_defaults(func=cmd_priced_history)

    p = sub.add_parser("price-table", help="Add the newest matches to the price table (phase 0, D156)")
    p.add_argument("--out", type=Path, help="Where to write it; default Index/price_table.sqlite3")
    p.add_argument("--archive", type=Path, help="The odds archive to read; default Index/odds_archive/odds.sqlite3")
    p.set_defaults(func=cmd_price_table)

    p = sub.add_parser("priced-markets", help="Rebuild the new markets' past-chances file (D158)")
    p.add_argument("--out", type=Path, help="Where to write it; default Index/priced_markets.sqlite3")
    p.set_defaults(func=cmd_priced_markets)

    p = sub.add_parser("market-results", help="Grade the price table's newest finished matches (phase 0, D156)")
    p.add_argument("--out", type=Path, help="The price table to grade; default Index/price_table.sqlite3")
    p.add_argument("--regrade-cards", action="store_true", help="Grade the stored card bets again, and only those")
    p.set_defaults(func=cmd_market_results)

    p = sub.add_parser("match-before-kickoff", help="Keep each kicked-off match as it stood (phase 0, D156)")
    p.add_argument("--out", type=Path, help="The price table's file; default Index/price_table.sqlite3")
    p.set_defaults(func=cmd_match_before_kickoff)

    p = sub.add_parser("mixed-parlays-day", help="Pick and record today's mixed parlays once (D171)")
    p.add_argument("--out", type=Path, help="The file to write; default Index/mixed_parlays.sqlite3")
    p.add_argument("--dry-run", action="store_true", help="Pick and count, write nothing")
    p.set_defaults(func=cmd_mixed_parlays_day)

    p = sub.add_parser("mixed-parlays-settle", help="Grade the recorded mixed parlays and note their later odds (D171)")
    p.add_argument("--out", type=Path, help="The file to settle; default Index/mixed_parlays.sqlite3")
    p.set_defaults(func=cmd_mixed_parlays_settle)

    p = sub.add_parser("shadow-picks", help="Record each candidate rule's picks, shown nowhere (phase 0, D156)")
    p.add_argument("--out", type=Path, help="Where to write it; default Index/shadow_picks.sqlite3")
    p.set_defaults(func=cmd_shadow_picks)

    p = sub.add_parser("oddspapi-history", help="Fetch OddsPapi's past prices for the new markets (D158)")
    p.add_argument("--since", default="2026-01-01", help="First kickoff date (OddsPapi keeps nothing earlier)")
    p.add_argument("--until", help="Last kickoff date; default today")
    p.add_argument("--cap", type=int, required=True, help="Billable requests allowed this calendar month")
    p.add_argument("--window-days", type=int, default=7, help="Days per OddsPapi fixture list")
    p.add_argument("--books", choices=("all", "four", "answering"), default="all",
                   help="All 8 bookmakers (4 requests a match), Pinnacle and 3 (2), or the 6 that answer (2)")
    p.add_argument("--leagues", nargs="+", help="Only these competition codes, e.g. EPL LaLiga; default all")
    p.add_argument("--limit", type=int, help="Fetch at most this many matches")
    p.add_argument("--out", type=Path, help="Where to write it; default Index/oddspapi_history.sqlite3")
    p.set_defaults(func=cmd_oddspapi_history)

    p = sub.add_parser("home-wins", help="Rebuild the home page's wins reel file (read only)")
    _add_common_args(p)
    p.add_argument("--out", type=Path, help="Where to write it; default Index/home_wins.json")
    p.set_defaults(func=cmd_home_wins)

    p = sub.add_parser("bet-tracker", help="Follow tracked bets live and queue their messages (D143)")
    p.add_argument("--once", action="store_true", help="One cycle, then exit")
    p.add_argument("--db", type=Path, help="Another tracker file (a dry run); runs whatever the switch")
    p.set_defaults(func=cmd_bet_tracker)

    p = sub.add_parser("fixtures-live", help="The Fixtures tab's live poller, shared with the bet tracker (D144)")
    p.add_argument("--once", action="store_true", help="One cycle, then exit")
    p.set_defaults(func=cmd_fixtures_live)

    p = sub.add_parser("bootstrap", help="Full backfill for one or more competition/season pairs")
    _add_common_args(p)
    p.add_argument("--competition", nargs="+", required=True, help="Competition codes, e.g. EPL LaLiga UCL")
    p.add_argument("--season", nargs="+", type=int, required=True, help="API-Football season years, e.g. 2024 2025")
    p.add_argument("--no-players", action="store_true", help="Skip /fixtures/players (faster bootstrap)")
    p.add_argument("--include-unfinished", action="store_true", help="Include non-FT fixtures in bootstrap")
    p.add_argument("--archive", action="store_true", default=True, help="Archive raw payloads (default: on)")
    p.add_argument("--no-archive", dest="archive", action="store_false")
    p.set_defaults(func=cmd_bootstrap)

    p = sub.add_parser("refresh", help="Incremental refresh driven by watermarks")
    _add_common_args(p)
    p.add_argument("--competition", nargs="*", help="Restrict to these codes (default: all)")
    p.add_argument("--season", nargs="*", type=int, help="Restrict to these season years (default: current)")
    p.add_argument("--lookback-days", type=int, default=7)
    p.add_argument("--lookahead-days", type=int, choices=range(4, 91), default=35)
    p.add_argument("--no-players", action="store_true")
    p.add_argument("--archive", action="store_true", default=True)
    p.add_argument("--no-archive", dest="archive", action="store_false")
    p.set_defaults(func=cmd_refresh)

    p = sub.add_parser("backfill-events", help="Fetch match events for finished fixtures since a date that have none")
    _add_common_args(p)
    p.add_argument("--since", type=date.fromisoformat, required=True, help="YYYY-MM-DD, kickoff date (UTC)")
    p.add_argument("--limit", type=int, help="At most this many requests")
    p.add_argument("--dry-run", action="store_true", help="Print how many requests it would make; make none")
    p.set_defaults(func=cmd_backfill_events)

    p = sub.add_parser("remark-substitutes", help="Mark who started from stored substitution events (D136)")
    _add_common_args(p)
    p.add_argument("--since", type=date.fromisoformat, required=True, help="YYYY-MM-DD, kickoff date (UTC)")
    p.add_argument("--dry-run", action="store_true", help="Count what would change; write nothing")
    p.set_defaults(func=cmd_remark_substitutes)

    p = sub.add_parser("sync-schedule", help="Refresh upcoming schedules only; no player data or embeddings")
    _add_common_args(p)
    p.add_argument("--competition", nargs="*", help="Default: all 13 public competitions")
    p.add_argument("--season", nargs="*", type=int)
    p.add_argument("--days-ahead", type=int, choices=range(4, 91), default=35)
    p.add_argument("--if-stale-hours", type=int, choices=range(25), default=0)
    p.set_defaults(func=cmd_sync_schedule)

    p = sub.add_parser(
        "refresh-season",
        help="Run the full weekly platform + legacy model refresh (fail-fast)",
    )
    _add_common_args(p)
    p.add_argument(
        "--competition", nargs="*",
        help="Competition codes (default: all public domestic leagues)",
    )
    p.add_argument(
        "--include-europe", action="store_true",
        help="Also refresh UCL, UEL, and UECL.",
    )
    p.add_argument(
        "--season", type=int,
        help="API-Football season year (default: current campaign)",
    )
    p.add_argument("--lookback-days", type=int, default=7)
    p.add_argument(
        "--skip-platform-sync", action="store_true",
        help="Recovery-only: do not run the canonical incremental API sync.",
    )
    p.add_argument(
        "--skip-platform-features", action="store_true",
        help="Recovery-only: do not import rebuilt feature snapshots into the platform DB.",
    )
    p.add_argument(
        "--skip-referees", action="store_true",
        help="Recovery-only: leave existing referee profiles in place.",
    )
    p.add_argument(
        "--embed", action="store_true",
        help="Opt in: also embed the season into Chroma (off by default since D81; nothing reads it).",
    )
    p.add_argument(
        "--skip-embedding", action="store_true",
        help="Compatibility flag: embedding is already off by default (D81); wins over --embed.",
    )
    p.add_argument(
        "--skip-training", action="store_true",
        help="Compatibility flag: refresh now preserves saved ML models; fitting is candidate-only.",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Print the exact staged plan without making API calls or changing files.",
    )
    p.add_argument(
        "--if-due", action="store_true",
        help="Scheduled hourly: run only when today's refresh has not run or the last one did not complete.",
    )
    p.set_defaults(func=cmd_refresh_season, outside_gate=cmd_refresh_season_outside_gate)

    p = sub.add_parser(
        "match-reads",
        help="Generate fixture-level Match Read drafts from one shared canonical slate",
    )
    _add_common_args(p)
    p.add_argument(
        "--league", nargs="+", required=True,
        help="League code(s), e.g. EPL LaLiga",
    )
    p.add_argument(
        "--date", type=date.fromisoformat, required=True,
        help="Fixture date in YYYY-MM-DD format",
    )
    p.add_argument(
        "--stage", choices=("pre_match", "confirmed_lineups"), default="pre_match",
        help=(
            "Version stream to write (default: pre_match). confirmed_lineups "
            "fetches API-Football XIs and persists only fixtures with two verified 11-player XIs."
        ),
    )
    p.add_argument(
        "--persist", action="store_true",
        help="Store immutable shadow Match Reads; never publish or deliver them",
    )
    p.set_defaults(func=cmd_match_reads)

    p = sub.add_parser(
        "publish-match-reads",
        help="Explicitly release current persisted Match Reads to the public website",
    )
    _add_common_args(p)
    p.add_argument(
        "--league", nargs="+", required=True,
        help="League code(s) to release, e.g. EPL LaLiga",
    )
    p.add_argument(
        "--date", type=date.fromisoformat, required=True,
        help="Fixture date in YYYY-MM-DD format",
    )
    p.add_argument(
        "--max-age-minutes", type=int, default=120,
        help="Maximum age of a Match Read evaluation eligible for release (default: 120)",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Show cards that would be released without writing deliveries or recommendations",
    )
    p.set_defaults(func=cmd_publish_match_reads)

    p = sub.add_parser(
        "match-read-cycle",
        help="Run one scheduler-safe Match Read refresh and optional website release",
    )
    _add_common_args(p)
    p.add_argument(
        "--once", action="store_true",
        help="Explicit scheduler marker; the command always performs one cycle and exits.",
    )
    p.add_argument(
        "--mode", choices=("shadow", "website"), default=None,
        help="shadow records only (default); website permits final-window website release.",
    )
    p.add_argument(
        "--league", nargs="+",
        help="Override configured worker leagues for this one cycle.",
    )
    p.add_argument(
        "--now", type=_parse_iso_datetime,
        help="Optional ISO-8601 clock override for a deterministic dry-run or test.",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Read schedule/observations and print the plan without any writes or provider calls.",
    )
    p.set_defaults(func=cmd_match_read_cycle)

    p = sub.add_parser("build-features", help="Import feature snapshots from Output/*_feature_engineering JSON files")
    _add_common_args(p)
    p.add_argument("--competition", nargs="*", help="Competition codes (default: all)")
    p.add_argument("--season", nargs="*", type=int, help="Season years (default: all found)")
    p.add_argument("--as-of", type=str, help="Override as_of_date (ISO, defaults to today)")
    p.add_argument(
        "--no-fetch-teams", action="store_true",
        help="Skip the one-time /teams?league=X&season=Y prefetch (offline mode); "
             "team snapshots will be skipped for unknown teams.",
    )
    p.set_defaults(func=cmd_build_features)

    p = sub.add_parser(
        "build-canonical-features",
        help="Build feature snapshots from canonical fixture/team/player stats",
    )
    _add_common_args(p)
    p.add_argument("--competition", nargs="*", help="Competition codes (default: all registered)")
    p.add_argument("--season", nargs="*", type=int, help="API-Football season years (default: all stored)")
    p.add_argument("--as-of", type=str, help="Override as_of_date (ISO, defaults to today)")
    p.set_defaults(func=cmd_build_canonical_features)

    p = sub.add_parser("migrate-users", help="Copy users/events/referrals from Index/predictions.db into Postgres")
    _add_common_args(p)
    p.add_argument("--sqlite-path", type=str, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_migrate_users)

    p = sub.add_parser("migrate-predictions", help="Copy predictions table from Index/predictions.db into Postgres")
    _add_common_args(p)
    p.add_argument("--sqlite-path", type=str, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_migrate_predictions)

    p = sub.add_parser("migrate-parlays", help="Copy parlay_sessions + trial_users + trial_parlays from Index/predictions.db")
    _add_common_args(p)
    p.add_argument("--sqlite-path", type=str, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_migrate_parlays)

    p = sub.add_parser("migrate-live", help="Copy Index/live.db contents into Postgres")
    _add_common_args(p)
    p.add_argument("--sqlite-path", type=str, default=None)
    p.add_argument("--keep-rows-per-fixture", type=int, default=None,
                   help="Cap high-volume snapshot tables at N rows per fixture")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_migrate_live)

    # KB sub-commands (also exposed as a single namespace for readability)
    p = sub.add_parser("kb-refresh", help="Drain kb_refresh_queue and delta-embed changed docs to Chroma")
    _add_common_args(p)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--dry-run", action="store_true", help="Skip the Chroma embed call; still updates kb_documents")
    p.add_argument("--vector-backend", choices=("chroma", "sqlite", "sqlite+chroma", "inmemory"),
                   help="Where documents are written (default: VECTOR_BACKEND env, else chroma)")
    p.set_defaults(func=cmd_kb_refresh)

    p = sub.add_parser("kb-enqueue-all", help="Enqueue every known team/player/fixture for KB refresh")
    _add_common_args(p)
    p.add_argument("--competition", nargs="*", help="Restrict to these codes (default: all)")
    p.set_defaults(func=cmd_kb_enqueue_all)

    p = sub.add_parser(
        "kb-migrate-fixture-doc-ids",
        help="Rekey legacy fixture KB documents by provider fixture id before refreshing",
    )
    _add_common_args(p)
    p.add_argument("--competition", nargs="*", help="Restrict to these codes (default: all)")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_kb_migrate_fixture_doc_ids)

    p = sub.add_parser("kb-status", help="Print KB queue + doc stats")
    _add_common_args(p)
    p.set_defaults(func=cmd_kb_status)

    p = sub.add_parser("status", help="Print watermarks and recent sync runs")
    _add_common_args(p)
    p.set_defaults(func=cmd_status)

    # V3 commands
    p = sub.add_parser("health", help="Structured platform health + data-quality report")
    _add_common_args(p)
    p.add_argument("--quick", action="store_true", help="Skip the data-quality scan (faster liveness probe)")
    p.set_defaults(func=cmd_health)

    p = sub.add_parser("registry", help="Dump the competition registry")
    _add_common_args(p)
    p.add_argument("--label", help="Filter to entries carrying this label (e.g. top5)")
    p.add_argument("--type", help="Filter to competition_type (domestic_league | continental_cup)")
    p.add_argument("--all", action="store_true", help="Include disabled entries")
    p.set_defaults(func=cmd_registry)

    p = sub.add_parser("replay", help="Plan / execute a replay over fixtures, date range, or KB entities")
    _add_common_args(p)
    p.add_argument("--fixture", nargs="*", type=int, help="Specific fixture api_football_ids")
    p.add_argument("--date-from", help="Inclusive ISO date (YYYY-MM-DD)")
    p.add_argument("--date-to", help="Inclusive ISO date (YYYY-MM-DD)")
    p.add_argument("--competition", nargs="*", help="Competition codes")
    p.add_argument("--season", nargs="*", type=int, help="Season years")
    p.add_argument("--kb-entity", nargs="*", help="e.g. team:EPL:42 or fixture:12345")
    p.add_argument("--plan-only", action="store_true", help="Just print the plan")
    p.add_argument("--no-executor", action="store_true", help="Skip calling the executor")
    p.set_defaults(func=cmd_replay)

    for name, help_text in (
        ("measurement-cycle", "One bounded prospective settlement/closing-price cycle"),
        ("measurement-status", "Inspect measurement runs, request budget and worker health"),
        ("measurement-enable", "Enable prospective measurement; preserve existing historical rows"),
        ("measurement-disable", "Pause automatic measurement without deleting history"),
    ):
        p = sub.add_parser(name, help=help_text)
        _add_common_args(p)
        if name == "measurement-cycle":
            p.add_argument("--once", action="store_true", required=True)
            p.add_argument("--dry-run", action="store_true", help="Offline plan: no provider calls or writes")
            group = p.add_mutually_exclusive_group()
            group.add_argument("--settlement-only", action="store_true")
            group.add_argument("--closing-only", action="store_true")
        p.set_defaults(func=cmd_measurement)

    p = sub.add_parser("settlement-recovery", help="Plan or apply explicit offline historical settlement recovery")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-out", type=Path, help="Create a new reviewable JSON plan; no writes to predictions")
    mode.add_argument("--apply-plan", type=Path, help="Apply only unchanged rows from an approved plan")
    p.add_argument("--cutoff", type=int, help="Maximum historical recommendation ID; defaults to activation cutoff")
    p.add_argument("--evidence-directory", type=Path, help="Checksum-verified diagnostic response directory")
    p.set_defaults(func=cmd_settlement_recovery)

    return parser


# The scheduled jobs and the live poller: on a machine Index/runner-host does not name, they stop before any work.
SCHEDULED = frozenset({"refresh-season", "match-read-cycle", "measurement-cycle", "sync-schedule", "fixtures-live",
                       "bet-tracker"})


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(getattr(args, "verbose", False))
    if args.command in SCHEDULED and not getattr(args, "dry_run", False):
        from .services import runner_guard
        if runner_guard.stop(args.command):  # D115: another machine runs the jobs
            return 0
    # All supported ingestion entry points share a gate with the scheduled
    # Match Read worker. The full refresh retains it across child commands.
    writes = {"refresh-season", "refresh", "sync-schedule", "bootstrap", "build-features",
              "build-canonical-features", "kb-refresh", "kb-enqueue-all"}
    if args.command == "refresh-season" and getattr(args, "if_due", False) and not getattr(args, "dry_run", False):
        from .services import refresh_retry
        due, reason = refresh_retry.check_due()
        logger.info("refresh-season --if-due: %s", reason if due else f"skipped, {reason}")
        if not due:
            from .services import ops_alerts
            ops_alerts.refresh_skipped(reason)
            return 0
    if args.command in writes and not getattr(args, "dry_run", False):
        from .services import ops_alerts
        from .services.refresh_coordination import data_access, RefreshBusy, season_refresh_lock
        from .services.worker_runtime import prevent_idle_sleep
        # The owner's chat hears when the full refresh starts and how it ended (ops_alerts).
        started = attempt = None
        ok = False
        outside_gate = getattr(args, "outside_gate", None)
        try:
            with ExitStack() as whole_run:
                if outside_gate is not None:
                    # D140: the stages that never touch the platform database (the legacy step, about 37 minutes on
                    # 1 Dec) run first, before the board's gate and its marker, so cards keep coming meanwhile. Their
                    # own lock keeps a second refresh-season out of both phases.
                    whole_run.enter_context(season_refresh_lock())
                    whole_run.enter_context(prevent_idle_sleep())
                    if getattr(args, "if_due", False):
                        from .services import refresh_retry
                        attempt = refresh_retry.attempts_today() or None
                    started = time.monotonic()
                    ops_alerts.refresh_started(attempt)
                    outside_gate(args)
                with data_access(writer=True, full_refresh=args.command == "refresh-season", wait_seconds=180), prevent_idle_sleep():
                    if args.command == "refresh-season" and started is None:
                        if getattr(args, "if_due", False):
                            from .services import refresh_retry
                            attempt = refresh_retry.attempts_today() or None
                        started = time.monotonic()
                        ops_alerts.refresh_started(attempt)
                    result = args.func(args)
                    if result and not getattr(args, "gated_stages_ok", False):
                        raise RefreshBusy(f"{args.command} exited with code {result}; check the refresh report before retrying.")
                    if args.command in {"refresh", "refresh-season"}:
                        # The prospective activation gate prevents historical
                        # backfill. Scheduled retries remain independent of Discord.
                        from .services.measurement_cycle import run_measurement_cycle
                        try:
                            measurement = run_measurement_cycle(kinds=("settlement",))
                            if measurement.get("errors"):
                                logger.warning("Result ingestion succeeded; measurement needs review: %s", measurement)
                        except Exception:
                            logger.exception("Result ingestion succeeded; measurement hook failed")
                    ok = not result  # a failed legacy step alone (D140) leaves the board open but still fails the run
                    return result
        except RefreshBusy as exc:
            logger.error("%s", exc)
            if started is None and args.command == "refresh-season" and getattr(args, "if_due", False):
                from .services import refresh_retry
                refresh_retry.withdraw_attempt()
            return 1
        finally:
            if started is not None:  # after the gate is released, so "done" means cards can resume
                seconds = time.monotonic() - started
                ops_alerts.refresh_finished(ok=ok, seconds=seconds, attempt=attempt)
                from .services import refresh_retry
                refresh_retry.record_run(seconds / 60, ok=ok)  # a late run's hold reads the likely run time (D109)
            if args.command == "sync-schedule":
                _mixed_parlays_after_sync()
                _pick_signals_after_sync()
    if args.command in {"match-reads", "publish-match-reads"} and not getattr(args, "dry_run", False):
        from .services.refresh_coordination import data_access, RefreshBusy
        try:
            with data_access():
                return args.func(args)
        except RefreshBusy as exc:
            logger.error("%s", exc)
            return 1
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
