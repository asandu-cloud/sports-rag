"""Tests for the one-command weekly refresh orchestration."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace


def test_current_season_year_uses_july_rollover():
    from data_platform.season_refresh import current_season_year

    assert current_season_year(date(2026, 6, 30)) == 2025
    assert current_season_year(date(2026, 7, 1)) == 2026


def test_default_plan_refreshes_every_public_domestic_league_in_both_active_paths():
    from data_platform.season_refresh import (
        DEFAULT_DOMESTIC_COMPETITIONS,
        DOMESTIC_COMPETITIONS,
        GENERIC_DOMESTIC_COMPETITIONS,
        build_refresh_plan,
        resolve_competitions,
    )

    codes = resolve_competitions(None)
    assert codes == DEFAULT_DOMESTIC_COMPETITIONS

    plan = build_refresh_plan(season=2026, competitions=codes)
    assert [stage.name for stage in plan] == [
        "legacy_model_refresh",  # first, before the board's gate (D140)
        "platform_incremental_sync",
        "platform_feature_snapshots",
        "canonical_feature_snapshots",
        "canonical_kb_enqueue",
        "canonical_kb_refresh",
        "price_table_file",
        "market_results_file",
        "match_before_kickoff_file",
        "shadow_picks_file",
        "mixed_parlays_file",
        "research_ranks",
        "platform_health",
    ]

    platform_sync = plan[1].command
    assert ("--competition", *DEFAULT_DOMESTIC_COMPETITIONS) == platform_sync[
        platform_sync.index("--competition"):platform_sync.index("--season")
    ]
    assert platform_sync[platform_sync.index("--season") + 1] == "2026"

    legacy = plan[0].command
    legacy_leagues = legacy[legacy.index("--league") + 1:legacy.index("--normalize")]
    assert legacy_leagues == DOMESTIC_COMPETITIONS
    assert "--normalize" in legacy
    # Rework A2a: predictions read the SQLite document store; embedding is a separate, non-fatal stage.
    assert "--load-documents" in legacy and "--embed" not in legacy
    # D81: nothing reads Chroma, so the daily refresh writes the SQLite store only.
    kb_refresh = plan[5].command
    assert kb_refresh[kb_refresh.index("--vector-backend") + 1] == "sqlite"
    assert "--retrain-ml" not in legacy
    assert "--build-referees" in legacy

    canonical = plan[3].command
    assert "build-canonical-features" in canonical
    assert all(code in canonical for code in GENERIC_DOMESTIC_COMPETITIONS)
    assert plan[-1].accepted_exit_codes == (0, 1)


def test_refresh_cannot_retrain_active_models():
    import pytest
    from data_platform.season_refresh import build_refresh_plan

    with pytest.raises(ValueError, match="isolated candidate"):
        build_refresh_plan(season=2026, competitions=("EPL",), retrain_ml=True)


def test_new_league_plan_uses_canonical_features_not_legacy_output_scripts():
    from data_platform.season_refresh import build_refresh_plan, resolve_competitions

    codes = resolve_competitions(["Eredivisie", "PrimeiraLiga"])
    plan = build_refresh_plan(season=2026, competitions=codes)

    assert [stage.name for stage in plan] == [
        "platform_incremental_sync",
        "canonical_feature_snapshots",
        "canonical_kb_enqueue",
        "canonical_kb_refresh",
        "price_table_file",
        "market_results_file",
        "match_before_kickoff_file",
        "shadow_picks_file",
        "mixed_parlays_file",
        "research_ranks",
        "platform_health",
    ]
    assert all(stage.name != "legacy_model_refresh" for stage in plan)
    canonical = plan[1].command
    assert "build-canonical-features" in canonical
    assert "Eredivisie" in canonical and "PrimeiraLiga" in canonical


def test_execute_allows_health_warning_after_successful_refresh():
    from data_platform.season_refresh import RefreshStage, execute_refresh_plan

    calls = []

    def fake_runner(command, **_kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=1 if command[-1] == "health" else 0)

    ticks = iter(range(20))
    plan = [
        RefreshStage("sync", ("sync",)),
        RefreshStage("legacy", ("legacy",)),
        RefreshStage("health", ("health",), accepted_exit_codes=(0, 1)),
    ]
    report = execute_refresh_plan(
        plan,
        season=2026,
        competitions=("EPL",),
        runner=fake_runner,
        monotonic=lambda: next(ticks),
    )

    assert report.succeeded is True
    assert report.failed_stage is None
    assert calls == [["sync"], ["legacy"], ["health"]]
    assert report.stages[-1].status == "warning"
    assert report.warnings
    assert report.as_dict()["restart_long_lived_workers"] is True


def test_execute_stops_before_later_stages_after_failure():
    from data_platform.season_refresh import RefreshStage, execute_refresh_plan

    calls = []

    def fake_runner(command, **_kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=9 if command[0] == "broken" else 0)

    ticks = iter(range(20))
    report = execute_refresh_plan(
        [
            RefreshStage("first", ("first",)),
            RefreshStage("broken", ("broken",)),
            RefreshStage("must_not_run", ("must_not_run",)),
        ],
        season=2026,
        competitions=("EPL",),
        runner=fake_runner,
        monotonic=lambda: next(ticks),
    )

    assert report.succeeded is False
    assert report.failed_stage == "broken"
    assert calls == [["first"], ["broken"]]
    assert len(report.stages) == 2
    assert report.stages[-1].status == "failed"


def test_dry_run_never_invokes_a_child_process():
    from data_platform.season_refresh import RefreshStage, execute_refresh_plan

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("dry run must not invoke a child command")

    report = execute_refresh_plan(
        [RefreshStage("one", ("one",))],
        season=2026,
        competitions=("EPL",),
        dry_run=True,
        runner=fail_if_called,
    )

    assert report.succeeded is True
    assert report.stages[0].status == "not_run"
    assert report.as_dict()["restart_long_lived_workers"] is False


def test_timeout_fails_stage_without_running_any_later_stage(monkeypatch):
    import subprocess
    from data_platform.season_refresh import RefreshStage, execute_refresh_plan
    monkeypatch.setenv("REFRESH_STAGE_TIMEOUT_SECONDS", "15")
    calls = []
    def timeout_runner(command, **kwargs):
        calls.append(command)
        assert kwargs["timeout"] == 15
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])
    report = execute_refresh_plan(
        [RefreshStage("download", ("download",)), RefreshStage("publish", ("publish",))],
        season=2026, competitions=["EPL"], runner=timeout_runner,
    )
    assert not report.succeeded and report.failed_stage == "download"
    assert len(calls) == 1
    assert report.stages[0].status == "failed"


def test_without_embedding_the_store_is_still_written_and_chroma_is_skipped():
    from data_platform.season_refresh import build_refresh_plan, resolve_competitions

    plan = build_refresh_plan(season=2026, competitions=resolve_competitions(None), embed=False)
    names = [stage.name for stage in plan]
    assert "chroma_embed" not in names and "canonical_kb_refresh" in names
    kb_refresh = next(stage for stage in plan if stage.name == "canonical_kb_refresh").command
    assert kb_refresh[kb_refresh.index("--vector-backend") + 1] == "sqlite"
    assert "--load-documents" in next(stage for stage in plan if stage.name == "legacy_model_refresh").command


def test_embedding_into_chroma_is_opt_in_and_comes_back_whole():
    from data_platform.season_refresh import build_refresh_plan, resolve_competitions

    plan = build_refresh_plan(season=2026, competitions=resolve_competitions(None), embed=True)
    names = [stage.name for stage in plan]
    assert names[-2:] == ["chroma_embed", "platform_health"]
    kb_refresh = next(stage for stage in plan if stage.name == "canonical_kb_refresh").command
    assert kb_refresh[kb_refresh.index("--vector-backend") + 1] == "sqlite+chroma"
    embed = plan[-2]
    assert "01_embed_and_upsert.py" in embed.command[1] and "--all-leagues" in embed.command
    assert embed.command[embed.command.index("--season") + 1] == "2026"
    assert embed.accepted_exit_codes == (0, 1)


def test_the_research_assistants_stats_file_is_rebuilt_at_the_end_only_while_its_switch_is_on(monkeypatch):
    from data_platform.season_refresh import build_refresh_plan, resolve_competitions

    names = [stage.name for stage in build_refresh_plan(season=2026, competitions=resolve_competitions(None))]
    assert "stats_questions_file" not in names
    monkeypatch.setenv("SPIX_STATS_STORE", "on")
    plan = build_refresh_plan(season=2026, competitions=resolve_competitions(None), embed=True)
    assert [stage.name for stage in plan][-3:] == ["chroma_embed", "stats_questions_file", "platform_health"]
    stage = plan[-2]
    assert stage.command[1:] == ("-m", "Scripts.ops.stats_questions", "build")
    assert stage.accepted_exit_codes == (0, 1)  # best effort: yesterday's file stays if the build fails


def test_the_home_pages_wins_file_is_rebuilt_at_the_end_while_the_board_shows_its_lists(monkeypatch):
    from data_platform.season_refresh import build_refresh_plan, resolve_competitions

    monkeypatch.delenv("SPIX_RECOMMENDATIONS", raising=False)
    names = [stage.name for stage in build_refresh_plan(season=2026, competitions=resolve_competitions(None))]
    assert "home_wins_file" not in names  # no Most likely or Value lists on the board, no wins to show
    monkeypatch.setenv("SPIX_RECOMMENDATIONS", "on")
    monkeypatch.setenv("SPIX_STATS_STORE", "on")
    plan = build_refresh_plan(season=2026, competitions=resolve_competitions(None))
    assert [stage.name for stage in plan][-3:] == ["stats_questions_file", "home_wins_file", "platform_health"]
    stage = plan[-2]
    assert stage.command[1:] == ("-m", "Scripts.data_platform", "home-wins")
    assert stage.accepted_exit_codes == (0, 1)  # best effort: the home page keeps yesterday's reel


def test_refresh_plan_rebuilds_this_seasons_research_ranks_best_effort(monkeypatch):
    from data_platform.season_refresh import build_refresh_plan, resolve_competitions

    monkeypatch.setenv("SPIX_RECOMMENDATIONS", "on")
    monkeypatch.setenv("SPIX_STATS_STORE", "on")
    plan = build_refresh_plan(season=2026, competitions=resolve_competitions(None))
    names = [stage.name for stage in plan]
    # After the synced data and its documents, before the files and the health check (D110, owner, 16 Nov)
    assert names.index("research_ranks") > names.index("canonical_kb_refresh")
    assert names[-4:] == ["research_ranks", "stats_questions_file", "home_wins_file", "platform_health"]
    stage = plan[-4]
    assert stage.command[1:] == ("-m", "Scripts.data_platform", "research-build", "--season", "2026")
    assert stage.accepted_exit_codes == (0, 1)  # best effort: the Research Area keeps its last ranks
    embedded = [stage.name for stage in build_refresh_plan(season=2026, competitions=resolve_competitions(None),
                                                           embed=True)]
    assert embedded[-5:-3] == ["research_ranks", "chroma_embed"]


def _dry_run_stages(*flags):
    from data_platform.cli import build_parser
    from data_platform.season_refresh import run_refresh_season

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("dry run must not invoke a child command")

    args = build_parser().parse_args(["refresh-season", "--season", "2026", "--dry-run", *flags])
    report = run_refresh_season(args, runner=fail_if_called)
    return {stage.name: stage.command for stage in report.stages}


def test_refresh_season_skips_chroma_unless_embed_is_asked_for():
    stages = _dry_run_stages()
    assert "chroma_embed" not in stages
    kb_refresh = stages["canonical_kb_refresh"]
    assert kb_refresh[kb_refresh.index("--vector-backend") + 1] == "sqlite"

    stages = _dry_run_stages("--embed")
    assert "chroma_embed" in stages
    kb_refresh = stages["canonical_kb_refresh"]
    assert kb_refresh[kb_refresh.index("--vector-backend") + 1] == "sqlite+chroma"


def test_old_skip_embedding_flag_is_still_accepted_and_still_skips():
    stages = _dry_run_stages("--skip-embedding")
    assert "chroma_embed" not in stages
    stages = _dry_run_stages("--embed", "--skip-embedding")
    assert "chroma_embed" not in stages


def test_the_priced_history_file_is_rebuilt_while_pick_evidence_is_on(monkeypatch):
    from data_platform.season_refresh import build_refresh_plan, resolve_competitions

    names = [stage.name for stage in build_refresh_plan(season=2026, competitions=resolve_competitions(None))]
    assert "priced_history_file" not in names
    for mode in ("on", "priced"):
        monkeypatch.setenv("SPIX_PICK_EVIDENCE", mode)
        plan = build_refresh_plan(season=2026, competitions=resolve_competitions(None))
        assert [stage.name for stage in plan][-2:] == ["priced_history_file", "platform_health"]
        stage = plan[-2]
        assert stage.command[1:] == ("-m", "Scripts.data_platform", "priced-history")
        assert stage.accepted_exit_codes == (0, 1)  # best effort: the website keeps yesterday's file


def test_the_price_table_gains_the_newest_matches_before_the_research_ranks():
    from data_platform.season_refresh import build_refresh_plan, resolve_competitions

    plan = build_refresh_plan(season=2026, competitions=resolve_competitions(None))
    names = [stage.name for stage in plan]
    assert names.index("price_table_file") < names.index("research_ranks")  # phase 0 (D156), after the sync
    stage = plan[names.index("price_table_file")]
    assert stage.command[1:] == ("-m", "Scripts.data_platform", "price-table")
    assert stage.accepted_exit_codes == (0, 1)  # best effort: the table keeps what it had


def test_the_market_results_are_graded_after_the_price_table():
    from data_platform.season_refresh import build_refresh_plan, resolve_competitions

    plan = build_refresh_plan(season=2026, competitions=resolve_competitions(None))
    names = [stage.name for stage in plan]
    assert names.index("market_results_file") == names.index("price_table_file") + 1  # phase 0 task 3 (D156)
    stage = plan[names.index("market_results_file")]
    assert stage.command[1:] == ("-m", "Scripts.data_platform", "market-results")
    assert stage.accepted_exit_codes == (0, 1)


def test_each_match_before_kickoff_is_kept_after_the_market_results():
    from data_platform.season_refresh import build_refresh_plan, resolve_competitions

    plan = build_refresh_plan(season=2026, competitions=resolve_competitions(None))
    names = [stage.name for stage in plan]
    assert names.index("match_before_kickoff_file") == names.index("market_results_file") + 1  # task 4 (D156)
    stage = plan[names.index("match_before_kickoff_file")]
    assert stage.command[1:] == ("-m", "Scripts.data_platform", "match-before-kickoff")
    assert stage.accepted_exit_codes == (0, 1)


def test_the_shadow_picks_follow_the_matches_before_kickoff():
    from data_platform.season_refresh import build_refresh_plan, resolve_competitions

    plan = build_refresh_plan(season=2026, competitions=resolve_competitions(None))
    names = [stage.name for stage in plan]
    assert names.index("shadow_picks_file") == names.index("match_before_kickoff_file") + 1  # task 5 (D156)
    stage = plan[names.index("shadow_picks_file")]
    assert stage.command[1:] == ("-m", "Scripts.data_platform", "shadow-picks")
    assert stage.accepted_exit_codes == (0, 1)


def test_step_order_after_market_results(monkeypatch):
    """D158: the new markets' past-chances file is built after the results are graded, while pick evidence is on."""
    from data_platform.season_refresh import build_refresh_plan, resolve_competitions

    monkeypatch.setenv("SPIX_PICK_EVIDENCE", "on")
    monkeypatch.setenv("SPIX_NEW_MARKETS", "on")
    names = [stage.name for stage in build_refresh_plan(season=2026, competitions=resolve_competitions(None))]
    assert names.index("priced_markets_file") == names.index("shadow_picks_file") + 1
    assert names.index("market_results_file") < names.index("priced_markets_file") < names.index("platform_health")
    monkeypatch.setenv("SPIX_PICK_EVIDENCE", "off")
    off = [stage.name for stage in build_refresh_plan(season=2026, competitions=resolve_competitions(None))]
    assert "priced_markets_file" not in off


def test_step_is_best_effort(monkeypatch):
    from data_platform import cli
    from data_platform.season_refresh import build_refresh_plan, resolve_competitions
    from data_platform.services import priced_markets_store

    monkeypatch.setenv("SPIX_PICK_EVIDENCE", "priced")
    monkeypatch.setenv("SPIX_NEW_MARKETS", "on")
    plan = build_refresh_plan(season=2026, competitions=resolve_competitions(None))
    stage = next(stage for stage in plan if stage.name == "priced_markets_file")
    assert stage.command[1:] == ("-m", "Scripts.data_platform", "priced-markets")
    assert stage.accepted_exit_codes == (0, 1)

    def broken(*args, **kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(priced_markets_store, "build", broken)
    assert cli.main(["priced-markets"]) == 1  # a warning: the website keeps yesterday's file


def test_step_waits_for_the_new_markets_switch(monkeypatch):
    """Nothing reads the past-chances file until the new markets are on, so the refresh leaves it out until then."""
    from data_platform.season_refresh import build_refresh_plan, resolve_competitions

    monkeypatch.setenv("SPIX_PICK_EVIDENCE", "priced")
    for value in ("off", ""):
        monkeypatch.setenv("SPIX_NEW_MARKETS", value)
        names = [stage.name for stage in build_refresh_plan(season=2026, competitions=resolve_competitions(None))]
        assert "priced_markets_file" not in names and "priced_history_file" in names


def test_the_mixed_parlays_settle_after_the_results(monkeypatch):
    from data_platform.season_refresh import build_refresh_plan, resolve_competitions

    plan = build_refresh_plan(season=2026, competitions=resolve_competitions(None))
    names = [stage.name for stage in plan]
    assert names.index("market_results_file") < names.index("mixed_parlays_file") < names.index("platform_health")  # D171
    stage = plan[names.index("mixed_parlays_file")]
    assert stage.command[1:] == ("-m", "Scripts.data_platform", "mixed-parlays-settle")
    assert stage.accepted_exit_codes == (0, 1)
