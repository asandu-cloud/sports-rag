"""One fail-fast refresh workflow for the live pre-match model.

The project currently has two data paths that need to stay aligned:

* ``data_platform`` keeps the structured, auditable source of truth current;
* the established ``Output/`` -> normalized documents -> Chroma/model path is
  still what the Discord bot and prediction code read in production.

This module deliberately orchestrates the existing commands instead of
duplicating their logic.  That makes the weekly operator workflow one command
while preserving the proven legacy pipeline until the SQL-native prediction
path replaces it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

from Scripts.refresh_runtime import positive_seconds, run_bounded


ROOT = Path(__file__).resolve().parents[2]

# The established five use the legacy Output-based feature scripts.  The five
# additional domestic leagues use the canonical feature/KB bridge instead.
# Keeping the groups separate lets one normal refresh keep both active data
# paths current without pretending the newer leagues have legacy scripts.
DOMESTIC_COMPETITIONS: Tuple[str, ...] = (
    "EPL", "LaLiga", "SerieA", "Bundesliga", "Ligue1",
)
GENERIC_DOMESTIC_COMPETITIONS: Tuple[str, ...] = (
    "Championship", "SuperLig", "Eredivisie", "PrimeiraLiga", "BelgianProLeague",
)
EUROPEAN_COMPETITIONS: Tuple[str, ...] = ("UCL", "UEL", "UECL")
# A routine product refresh must include every domestic league exposed on the
# public website.  Otherwise a healthy Match Read worker would eventually use
# stale fixtures and profiles for the newer leagues.  European competitions
# remain opt-in because their calendars are seasonal and their feature path is
# still legacy-specific.
DEFAULT_DOMESTIC_COMPETITIONS: Tuple[str, ...] = (
    DOMESTIC_COMPETITIONS + GENERIC_DOMESTIC_COMPETITIONS
)
SUPPORTED_COMPETITIONS = frozenset(
    DEFAULT_DOMESTIC_COMPETITIONS + EUROPEAN_COMPETITIONS
)


@dataclass(frozen=True)
class RefreshStage:
    """A child command in the season refresh workflow."""

    name: str
    command: Tuple[str, ...]
    accepted_exit_codes: Tuple[int, ...] = (0,)
    description: str = ""


@dataclass
class StageResult:
    """Result of a single child command, safe to emit in an operator report."""

    name: str
    command: List[str]
    return_code: Optional[int]
    elapsed_seconds: float
    status: str  # completed | warning | failed | not_run
    accepted_exit_codes: List[int]
    description: str = ""
    error: Optional[str] = None


@dataclass
class SeasonRefreshReport:
    """Structured outcome for a run of the full weekly workflow."""

    season: int
    competitions: List[str]
    dry_run: bool
    started_at: str
    finished_at: Optional[str] = None
    succeeded: bool = False
    failed_stage: Optional[str] = None
    stages: List[StageResult] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    next_action: Optional[str] = None

    def as_dict(self) -> dict:
        payload = asdict(self)
        # A long-lived bot may have cached Chroma/model objects.  The workflow
        # never restarts it automatically because that would be unsafe in a
        # managed deployment; make the required operator action unambiguous.
        payload["restart_long_lived_workers"] = self.succeeded and not self.dry_run
        return payload


Runner = Callable[..., object]

# Stages that never touch the platform database run before refresh-season takes the board's gate, so the board and
# the Match Read worker keep working through them (D140). The legacy step writes Output/, the normalized files, the
# referee files (each swapped in whole) and the document store (one transaction per 1,000 documents).
OUTSIDE_GATE = frozenset({"legacy_model_refresh"})


def current_season_year(today: Optional[date] = None) -> int:
    """Return the API-Football season start year for the current campaign."""
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def resolve_competitions(
    requested: Optional[Iterable[str]], *, include_europe: bool = False,
) -> Tuple[str, ...]:
    """Return de-duplicated valid competition codes in a predictable order."""
    codes = list(requested or DEFAULT_DOMESTIC_COMPETITIONS)
    if include_europe:
        codes.extend(EUROPEAN_COMPETITIONS)

    result: List[str] = []
    for code in codes:
        if code not in result:
            result.append(code)
    unknown = [code for code in result if code not in SUPPORTED_COMPETITIONS]
    if unknown:
        valid = ", ".join(DEFAULT_DOMESTIC_COMPETITIONS + EUROPEAN_COMPETITIONS)
        raise ValueError(f"Unsupported competition code(s): {', '.join(unknown)}. Valid: {valid}")
    if not result:
        raise ValueError("At least one competition is required.")
    return tuple(result)


def build_refresh_plan(
    *,
    season: int,
    competitions: Iterable[str],
    lookback_days: int = 7,
    sync_platform: bool = True,
    build_referees: bool = True,
    embed: bool = False,
    retrain_ml: bool = False,
    build_platform_features: bool = True,
) -> List[RefreshStage]:
    """Build the ordered refresh plan without executing it.

    Every normal stage must finish before the next one begins.  In particular,
    feature snapshots are imported only after the legacy feature engineering
    output has been rebuilt, and health is checked only after both paths have
    had a chance to update.  The legacy step comes first: it downloads from the
    provider itself and never reads the platform database, so it runs before
    the board's gate is taken (``OUTSIDE_GATE``, D140).
    """
    if season < 2000 or season > 2100:
        raise ValueError(f"Invalid season year: {season}")
    if lookback_days < 1:
        raise ValueError("lookback_days must be at least 1")
    if retrain_ml:
        raise ValueError("ML training is now an isolated candidate operation; use Scripts/ops/prediction_candidate.py")

    codes = resolve_competitions(competitions)
    py = sys.executable
    codes_args = tuple(codes)
    legacy_codes = tuple(code for code in codes if code not in GENERIC_DOMESTIC_COMPETITIONS)
    generic_codes = tuple(code for code in codes if code in GENERIC_DOMESTIC_COMPETITIONS)
    plan: List[RefreshStage] = []

    if legacy_codes:
        legacy_command: List[str] = [
            py,
            str(ROOT / "Scripts" / "pull_season.py"),
            "--season", str(season),
            "--league", *legacy_codes,
            "--normalize",
            "--load-documents",
        ]
        if build_referees:
            legacy_command.append("--build-referees")
        plan.append(RefreshStage(
            name="legacy_model_refresh",
            description=(
                "Refresh Output data, rebuild features and domestic player profiles, normalize the "
                "current season and load it into the prediction document store (no embeddings). "
                "Saved ML models are preserved; candidate training is a separate operation."
            ),
            command=tuple(legacy_command),
        ))

    if sync_platform:
        plan.append(RefreshStage(
            name="platform_incremental_sync",
            description="Update canonical fixtures, results, and raw input archive.",
            command=(
                py, "-m", "Scripts.data_platform", "refresh",
                "--competition", *codes_args,
                "--season", str(season),
                "--lookback-days", str(lookback_days),
            ),
        ))

    if build_platform_features and legacy_codes:
        plan.append(RefreshStage(
            name="platform_feature_snapshots",
            description="Import the rebuilt feature snapshots into the canonical database.",
            command=(
                py, "-m", "Scripts.data_platform", "build-features",
                "--competition", *legacy_codes,
                "--season", str(season),
            ),
        ))

    if build_platform_features and generic_codes:
        plan.append(RefreshStage(
            name="canonical_feature_snapshots",
            description=(
                "Build new-league team/player feature snapshots directly from "
                "canonical API-Football fixture statistics."
            ),
            command=(
                py, "-m", "Scripts.data_platform", "build-canonical-features",
                "--competition", *generic_codes,
                "--season", str(season),
            ),
        ))
        plan.append(RefreshStage(
            name="canonical_kb_enqueue",
            description="Queue changed canonical team, player, and fixture documents.",
            command=(
                py, "-m", "Scripts.data_platform", "kb-enqueue-all",
                "--competition", *generic_codes,
            ),
        ))
        plan.append(RefreshStage(
            name="canonical_kb_refresh",
            description=("Write the queued new-league documents to the prediction document store"
                         + (" and, best effort, to Chroma." if embed else ".")),
            command=(py, "-m", "Scripts.data_platform", "kb-refresh",
                     "--vector-backend", "sqlite+chroma" if embed else "sqlite"),
        ))

    # Spix's picks phase 0 (D156): the price table gains every match that kicked off since the last run, from the odds
    # archive (its own file; platform.db untouched). A failure is a warning: the table keeps what it had.
    plan.append(RefreshStage(
        name="price_table_file",
        description="Best effort: add the newest matches to the price table.",
        command=(py, "-m", "Scripts.data_platform", "price-table"),
        accepted_exit_codes=(0, 1),
    ))
    # Then each finished match's options are graded (phase 0 task 3), reading the synced results inside the gate.
    plan.append(RefreshStage(
        name="market_results_file",
        description="Best effort: grade the price table's newest finished matches.",
        command=(py, "-m", "Scripts.data_platform", "market-results"),
        accepted_exit_codes=(0, 1),
    ))
    # And each kicked-off match as it stood before kickoff (task 4): the read shown at kickoff, line-ups, referee.
    plan.append(RefreshStage(
        name="match_before_kickoff_file",
        description="Best effort: keep each newly kicked-off match as it stood before kickoff.",
        command=(py, "-m", "Scripts.data_platform", "match-before-kickoff"),
        accepted_exit_codes=(0, 1),
    ))
    # Then what each candidate Most likely rule would have picked from those reads (task 5), shown nowhere.
    plan.append(RefreshStage(
        name="shadow_picks_file",
        description="Best effort: record each candidate rule's picks for the newest reads.",
        command=(py, "-m", "Scripts.data_platform", "shadow-picks"),
        accepted_exit_codes=(0, 1),
    ))

    if os.environ.get("SPIX_PICK_EVIDENCE", "").strip().lower() in ("on", "priced") \
            and os.environ.get("SPIX_NEW_MARKETS", "").strip().lower() == "on":
        # Priced like this for the new markets (D158): each graded past match's new-market chances, from the price
        # table and the OddsPapi backfill, in its own file. Only while the new markets are on: nothing reads the file
        # before. A failure is a warning: the website keeps yesterday's.
        plan.append(RefreshStage(
            name="priced_markets_file",
            description="Best effort: rebuild the new markets' past-chances file.",
            command=(py, "-m", "Scripts.data_platform", "priced-markets"),
            accepted_exit_codes=(0, 1),
        ))

    # The hidden mixed parlays (D171): their results and later odds, in their own file.
    plan.append(RefreshStage(
        name="mixed_parlays_file",
        description="Best effort: settle the recorded mixed parlays.",
        command=(py, "-m", "Scripts.data_platform", "mixed-parlays-settle"),
        accepted_exit_codes=(0, 1),
    ))

    # The Research Area's ranks and referee names for this season (D110, owner, 16 Nov), rebuilt whole from the
    # synced matches and swapped in one transaction. A failure is a warning: the pages keep the last build's ranks.
    plan.append(RefreshStage(
        name="research_ranks",
        description="Best effort: rebuild this season's research ranks and referee names.",
        command=(py, "-m", "Scripts.data_platform", "research-build", "--season", str(season)),
        accepted_exit_codes=(0, 1),
    ))

    if embed and legacy_codes:
        # Opt-in since D81 (owner, 9 Nov): nothing running reads Chroma, so the daily refresh
        # writes the SQLite document store only. Predictions read that store; Chroma served
        # semantic search (Whale chat, rag_cli_v2), which A7 retires. When asked for, an
        # OpenAI/Chroma failure is a warning, not a failed refresh (the 10-13 Oct outages).
        plan.append(RefreshStage(
            name="chroma_embed",
            description="Best effort: embed the normalized season into Chroma for semantic search.",
            command=(py, str(ROOT / "Scripts" / "rag_ingest" / "01_embed_and_upsert.py"),
                     "--all-leagues", "--season", str(season)),
            accepted_exit_codes=(0, 1),
        ))

    if os.environ.get("SPIX_STATS_STORE", "").strip().lower() == "on":
        # The Research Assistant's stats file (D94), rebuilt whole from the refreshed data and swapped in. A failure
        # is a warning: the website keeps answering from yesterday's file.
        plan.append(RefreshStage(
            name="stats_questions_file",
            description="Best effort: rebuild the Research Assistant's stats file.",
            command=(py, "-m", "Scripts.ops.stats_questions", "build"),
            accepted_exit_codes=(0, 1),
        ))

    if os.environ.get("SPIX_RECOMMENDATIONS", "").strip().lower() == "on":
        # The home page's wins reel (D99): last full week's wins as the board showed them at kickoff, from the
        # refreshed scores. Only while the board shows its lists. A failure is a warning: the page keeps yesterday's.
        plan.append(RefreshStage(
            name="home_wins_file",
            description="Best effort: rebuild the home page's wins reel.",
            command=(py, "-m", "Scripts.data_platform", "home-wins"),
            accepted_exit_codes=(0, 1),
        ))

    if os.environ.get("SPIX_PICK_EVIDENCE", "").strip().lower() in ("on", "priced"):
        # Priced like this's past-prices file (D156): this season's matches added from the refreshed data, so the
        # file is ready before the owner switches to "priced". It writes only its own file; a failure is a warning
        # and the website keeps yesterday's.
        plan.append(RefreshStage(
            name="priced_history_file",
            description="Best effort: rebuild Priced like this's past-prices file.",
            command=(py, "-m", "Scripts.data_platform", "priced-history"),
            accepted_exit_codes=(0, 1),
        ))

    # A health warning (exit 1) is significant and recorded, but an old
    # watermark outside the selected competition must not disguise a successful
    # refresh.  Exit 2 is a real health error and stops the run.
    plan.append(RefreshStage(
        name="platform_health",
        description="Run the fast post-refresh health check.",
        command=(py, "-m", "Scripts.data_platform", "health", "--quick"),
        accepted_exit_codes=(0, 1),
    ))
    return plan


def _run_command(command: Sequence[str], *, runner: Runner, timeout: float = 7200) -> object:
    """Run a child command from repository root (small seam for test fakes)."""
    kwargs = {}
    descriptor = os.environ.get("BETTING_REFRESH_LOCK_FD")
    if descriptor is not None:
        kwargs["pass_fds"] = (int(descriptor),)
    bounded_runner = run_bounded if runner is subprocess.run else runner
    return bounded_runner(list(command), cwd=str(ROOT), check=False, timeout=timeout, **kwargs)


def execute_refresh_plan(
    plan: Iterable[RefreshStage],
    *,
    season: int,
    competitions: Iterable[str],
    dry_run: bool = False,
    runner: Runner = subprocess.run,
    monotonic: Callable[[], float] = time.monotonic,
) -> SeasonRefreshReport:
    """Execute a plan in order, stopping immediately at the first failure."""
    report = SeasonRefreshReport(
        season=season,
        competitions=list(competitions),
        dry_run=dry_run,
        started_at=datetime.now(timezone.utc).isoformat(),
    )
    stages = list(plan)

    if dry_run:
        for stage in stages:
            report.stages.append(StageResult(
                name=stage.name,
                command=list(stage.command),
                return_code=None,
                elapsed_seconds=0.0,
                status="not_run",
                accepted_exit_codes=list(stage.accepted_exit_codes),
                description=stage.description,
            ))
        report.succeeded = True
        report.finished_at = datetime.now(timezone.utc).isoformat()
        report.next_action = "Review the plan, then rerun without --dry-run."
        return report

    for stage in stages:
        timeout = positive_seconds("REFRESH_STAGE_TIMEOUT_SECONDS", 7200)
        print(f"\n[refresh-season] RUN {stage.name} (deadline {timeout:g}s): {' '.join(stage.command)}", flush=True)
        started = monotonic()
        try:
            completed = _run_command(stage.command, runner=runner, timeout=timeout)
            return_code = getattr(completed, "returncode", None)
            if not isinstance(return_code, int):
                raise RuntimeError("child runner returned no integer return code")
        except Exception as exc:
            elapsed = round(monotonic() - started, 3)
            report.stages.append(StageResult(
                name=stage.name,
                command=list(stage.command),
                return_code=None,
                elapsed_seconds=elapsed,
                status="failed",
                accepted_exit_codes=list(stage.accepted_exit_codes),
                description=stage.description,
                error=str(exc),
            ))
            report.failed_stage = stage.name
            report.finished_at = datetime.now(timezone.utc).isoformat()
            report.next_action = "Fix the failed stage and rerun refresh-season; completed stages are idempotent."
            print(f"[refresh-season] FAIL {stage.name}: {exc}", flush=True)
            return report

        elapsed = round(monotonic() - started, 3)
        if return_code not in stage.accepted_exit_codes:
            report.stages.append(StageResult(
                name=stage.name,
                command=list(stage.command),
                return_code=return_code,
                elapsed_seconds=elapsed,
                status="failed",
                accepted_exit_codes=list(stage.accepted_exit_codes),
                description=stage.description,
                error=f"exit code {return_code}",
            ))
            report.failed_stage = stage.name
            report.finished_at = datetime.now(timezone.utc).isoformat()
            report.next_action = "Fix the failed stage and rerun refresh-season; completed stages are idempotent."
            print(f"[refresh-season] FAIL {stage.name}: exit code {return_code}", flush=True)
            return report

        status = "completed" if return_code == 0 else "warning"
        report.stages.append(StageResult(
            name=stage.name,
            command=list(stage.command),
            return_code=return_code,
            elapsed_seconds=elapsed,
            status=status,
            accepted_exit_codes=list(stage.accepted_exit_codes),
            description=stage.description,
        ))
        if status == "warning":
            report.warnings.append(
                f"{stage.name} completed with accepted warning exit code {return_code}."
            )
            print(f"[refresh-season] WARN {stage.name} ({elapsed:.1f}s)", flush=True)
        else:
            print(f"[refresh-season] OK {stage.name} ({elapsed:.1f}s)", flush=True)

    report.succeeded = True
    report.finished_at = datetime.now(timezone.utc).isoformat()
    report.next_action = (
        "Restart long-lived Discord/web workers so cached Chroma and model artefacts reload, "
        "then inspect the health report and a live /market response."
    )
    return report


def _joined(outside: SeasonRefreshReport, inside: SeasonRefreshReport) -> SeasonRefreshReport:
    """One report for a run split around the board's gate, in the order the stages ran."""
    return replace(inside, started_at=outside.started_at, stages=outside.stages + inside.stages,
                   warnings=outside.warnings + inside.warnings, succeeded=outside.succeeded and inside.succeeded,
                   failed_stage=outside.failed_stage or inside.failed_stage,
                   next_action=outside.next_action if outside.failed_stage else inside.next_action)


def run_refresh_season(args, *, runner: Runner = subprocess.run, phase: str = "all") -> SeasonRefreshReport:
    """Translate CLI arguments into the concrete plan and run it.

    ``phase`` splits the plan around the board's gate (D140): "outside" runs only ``OUTSIDE_GATE``, "inside" the
    rest, joined with ``args.outside_report`` when the outside phase ran; "all" runs the whole plan in order.
    """
    season = args.season if args.season is not None else current_season_year()
    competitions = resolve_competitions(
        args.competition,
        include_europe=getattr(args, "include_europe", False),
    )
    plan = build_refresh_plan(
        season=season,
        competitions=competitions,
        lookback_days=args.lookback_days,
        sync_platform=not args.skip_platform_sync,
        build_referees=not args.skip_referees,
        embed=bool(getattr(args, "embed", False)) and not getattr(args, "skip_embedding", False),
        retrain_ml=False,  # --skip-training remains a backwards-compatible no-op.
        build_platform_features=not args.skip_platform_features,
    )
    if phase == "outside":
        plan = [stage for stage in plan if stage.name in OUTSIDE_GATE]
    elif phase == "inside":
        plan = [stage for stage in plan if stage.name not in OUTSIDE_GATE]
    report = execute_refresh_plan(
        plan,
        season=season,
        competitions=competitions,
        dry_run=args.dry_run,
        runner=runner,
    )
    outside = getattr(args, "outside_report", None)
    return _joined(outside, report) if phase == "inside" and outside is not None else report


def report_json(report: SeasonRefreshReport) -> str:
    """Render a stable, human-readable report without serialising secrets."""
    return json.dumps(report.as_dict(), indent=2, sort_keys=True)
