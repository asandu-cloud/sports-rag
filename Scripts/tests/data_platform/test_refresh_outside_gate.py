"""D140: the legacy step runs before refresh-season takes the board's gate; the database stages keep it."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest


def _main_with(monkeypatch, args):
    from data_platform import cli
    monkeypatch.setattr(cli, "build_parser", lambda: SimpleNamespace(parse_args=lambda _: args))
    return cli.main([])


def _marker():
    from data_platform.services.refresh_coordination import _paths
    return _paths()[1]


def test_the_legacy_step_runs_first_with_the_board_open(settings, engine, monkeypatch):
    seen = []

    def outside(args):
        seen.append(("outside", "BETTING_REFRESH_LOCK_FD" in os.environ, _marker().exists()))

    def inside(args):
        seen.append(("inside", "BETTING_REFRESH_LOCK_FD" in os.environ, _marker().exists()))
        args.gated_stages_ok = True
        return 0

    args = SimpleNamespace(command="refresh-season", dry_run=False, verbose=False, outside_gate=outside, func=inside)
    assert _main_with(monkeypatch, args) == 0
    assert seen == [("outside", False, False), ("inside", True, True)]
    assert not _marker().exists()


def test_a_failed_legacy_step_fails_the_run_but_leaves_the_board_open(settings, engine, monkeypatch):
    from data_platform.services.refresh_coordination import data_access

    def inside(args):
        args.gated_stages_ok = True  # the database stages all passed; only the legacy step failed
        return 1

    args = SimpleNamespace(command="refresh-season", dry_run=False, verbose=False,
                           outside_gate=lambda _: None, func=inside)
    assert _main_with(monkeypatch, args) == 1
    assert not _marker().exists()
    with data_access():
        pass


def test_a_failed_database_stage_still_keeps_the_board_closed(settings, engine, monkeypatch):
    from data_platform.services.refresh_coordination import data_access, RefreshBusy
    args = SimpleNamespace(command="refresh-season", dry_run=False, verbose=False,
                           outside_gate=lambda _: None, func=lambda _: 1)
    assert _main_with(monkeypatch, args) == 1
    assert _marker().exists()
    with pytest.raises(RefreshBusy):
        with data_access():
            pass


def test_a_second_refresh_season_stops_at_once_while_one_runs(settings, engine, monkeypatch):
    from data_platform.services.refresh_coordination import season_refresh_lock
    called = []
    args = SimpleNamespace(command="refresh-season", dry_run=False, verbose=False,
                           outside_gate=called.append, func=called.append)
    with season_refresh_lock():
        assert _main_with(monkeypatch, args) == 1
    assert called == []
    with season_refresh_lock():
        pass


def _stage_args(*flags):
    from data_platform.cli import build_parser
    return build_parser().parse_args(["refresh-season", "--season", "2026", *flags])


def _runner(fail=()):
    ran = []

    def run(command, **_):
        name = "legacy_model_refresh" if "pull_season.py" in " ".join(command) else command[3]
        ran.append(name)
        return SimpleNamespace(returncode=7 if name in fail else 0)
    return run, ran


def test_the_two_phases_split_the_plan_and_the_report_holds_both(monkeypatch):
    from data_platform.season_refresh import run_refresh_season
    args = _stage_args()
    run, ran = _runner()
    outside = run_refresh_season(args, runner=run, phase="outside")
    assert ran == ["legacy_model_refresh"] and outside.succeeded
    args.outside_report = outside
    ran.clear()
    report = run_refresh_season(args, runner=run, phase="inside")
    assert "legacy_model_refresh" not in ran and ran[0] == "refresh"
    assert [s.name for s in report.stages][:2] == ["legacy_model_refresh", "platform_incremental_sync"]
    assert report.succeeded and report.started_at == outside.started_at


def test_a_failed_legacy_step_still_lets_the_database_stages_run_and_fails_the_report(monkeypatch):
    from data_platform import cli
    from data_platform import season_refresh
    args = _stage_args()
    run, ran = _runner(fail={"legacy_model_refresh"})
    monkeypatch.setattr(season_refresh, "_run_command", lambda command, runner, timeout: run(command))
    cli.cmd_refresh_season_outside_gate(args)
    assert cli.cmd_refresh_season(args) == 1
    assert args.gated_stages_ok is True
    assert ran[0] == "legacy_model_refresh" and "health" in ran
    run, ran = _runner(fail={"health"})
    monkeypatch.setattr(season_refresh, "_run_command", lambda command, runner, timeout: run(command))
    args = _stage_args()
    cli.cmd_refresh_season_outside_gate(args)
    assert cli.cmd_refresh_season(args) == 1 and args.gated_stages_ok is False


def test_without_the_split_the_whole_plan_runs_legacy_first(monkeypatch):
    from data_platform.season_refresh import run_refresh_season
    run, ran = _runner()
    report = run_refresh_season(_stage_args(), runner=run)
    assert ran[0] == "legacy_model_refresh" and report.succeeded


def test_referee_files_are_swapped_in_whole(tmp_path, monkeypatch):
    from rag_ingest import referee_data
    swaps = []
    real = os.replace
    monkeypatch.setattr(referee_data.os, "replace", lambda a, b: (swaps.append((str(a), str(b))), real(a, b)))
    profile = referee_data.RefereeProfile(name="A Ref", country="", leagues=["EPL"], total_matches=3,
                                          avg_cards_per_match=4.0, avg_fouls_per_match=20.0,
                                          avg_yellows_per_match=4.0, avg_reds_per_match=0.0,
                                          strictness_ratio=1.0, cards_per_foul=0.2, last_updated="2026-12-01")
    target = tmp_path / "referee_profiles.json"
    referee_data.save_profiles({"A Ref": profile}, path=target)
    monkeypatch.setattr(referee_data, "FIXTURE_REFEREE_DETAIL_PATH", tmp_path / "detail.json")
    referee_data._save_fixture_referee_detail([{"fixture_id": 1, "referee_name": "A Ref"}], {"A Ref": profile})
    assert [b for _, b in swaps] == [str(target), str(tmp_path / "detail.json")]
    assert json.loads(target.read_text())["A Ref"]["total_matches"] == 3
    assert json.loads((tmp_path / "detail.json").read_text())[0]["sample_size"] == 3
    assert sorted(p.name for p in tmp_path.iterdir()) == ["detail.json", "referee_profiles.json"]


def test_a_failed_legacy_step_and_a_failed_database_stage_keep_the_board_closed(settings, engine, monkeypatch):
    """The joined report names the legacy step first; the database stage's failure must still keep the marker."""
    from data_platform import cli
    from data_platform import season_refresh
    from data_platform.services.refresh_coordination import data_access, RefreshBusy
    run, ran = _runner(fail={"legacy_model_refresh", "refresh"})
    monkeypatch.setattr(season_refresh, "_run_command", lambda command, runner, timeout: run(command))
    args = _stage_args()
    args.dry_run, args.verbose, args.if_due = False, False, False
    assert _main_with(monkeypatch, args) == 1
    assert args.gated_stages_ok is False
    assert _marker().exists()
    with pytest.raises(RefreshBusy):
        with data_access():
            pass
