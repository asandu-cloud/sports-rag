"""One runner at a time (tracker D115, server-move task 2): ``Index/runner-host`` names the one machine whose scheduled
jobs may run. On any other machine each job exits at once, before an API call, a write or an alert."""
import pytest

from Scripts.data_platform import cli
from Scripts.data_platform.services import runner_guard


def test_a_missing_marker_lets_the_job_run(tmp_path):
    assert runner_guard.allowed(path=tmp_path / "runner-host", host="Andreis-MacBook-Pro.local")


def test_the_marker_names_this_host_by_its_short_name_in_any_case(tmp_path):
    marker = tmp_path / "runner-host"
    marker.write_text("spix-1\n")
    assert runner_guard.allowed(path=marker, host="spix-1")
    assert runner_guard.allowed(path=marker, host="SPIX-1.tail1234.ts.net")
    assert not runner_guard.allowed(path=marker, host="Andreis-MacBook-Pro.local")
    marker.write_text("  Andreis-MacBook-Pro.local  \n")
    assert runner_guard.allowed(path=marker, host="andreis-macbook-pro")


def test_an_empty_or_unreadable_marker_stops_the_job(tmp_path):
    marker = tmp_path / "runner-host"
    marker.write_text("\n")
    assert not runner_guard.allowed(path=marker, host="spix-1")  # one runner matters more than one missed tick
    marker.unlink()
    marker.mkdir()
    assert not runner_guard.allowed(path=marker, host="spix-1")


def test_the_status_command_says_whether_this_machine_runs_the_jobs(tmp_path, monkeypatch, capsys):
    marker = tmp_path / "runner-host"
    monkeypatch.setenv("SPIX_RUNNER_HOST_FILE", str(marker))
    monkeypatch.setattr(runner_guard, "this_host", lambda: "spix-1")
    assert runner_guard.main([]) == 0 and "runs the scheduled jobs" in capsys.readouterr().out
    marker.write_text("other-host\n")
    assert runner_guard.main([]) == 1 and "other-host" in capsys.readouterr().out


def refuse(*_args, **_kwargs):
    raise AssertionError("reached work on a machine that is not the runner")


def ops_main(module, argv, *patches):
    def run(monkeypatch):
        from importlib import import_module
        target = import_module(f"Scripts.ops.{module}")
        for name in patches:
            monkeypatch.setattr(target, name, refuse)
        import dotenv
        monkeypatch.setattr(dotenv, "load_dotenv", refuse)
        return target.main(argv)
    return run


def cli_main(argv, command):
    def run(monkeypatch):
        monkeypatch.setattr(cli, command, refuse)
        from Scripts.data_platform.services import ops_alerts, refresh_retry
        monkeypatch.setattr(refresh_retry, "check_due", refuse)
        monkeypatch.setattr(ops_alerts, "refresh_skipped", refuse)
        monkeypatch.setattr(ops_alerts, "refresh_started", refuse)
        return cli.main(argv)
    return run


SCHEDULED = {  # every launchd job of plan section 2 and the poller (D144), as the units run them
    "refresh-season": cli_main(["refresh-season", "--include-europe", "--if-due"], "cmd_refresh_season"),
    "match-read-cycle": cli_main(["match-read-cycle", "--once", "--mode", "website"], "cmd_match_read_cycle"),
    "measurement-cycle": cli_main(["measurement-cycle", "--once"], "cmd_measurement"),
    "sync-schedule": cli_main(["sync-schedule", "--days-ahead", "35", "--if-stale-hours", "6"], "cmd_sync_schedule"),
    "fixtures-live": cli_main(["fixtures-live"], "cmd_fixtures_live"),
    "bet-tracker": cli_main(["bet-tracker"], "cmd_bet_tracker"),
    "odds_archive": ops_main("odds_archive", ["--execute", "--near-kickoff-hours", "3"], "run", "config"),
    "true_close": ops_main("true_close", []),
    "bookmaker_coverage": ops_main("bookmaker_coverage", [], "run"),
    "scorecard": ops_main("scorecard", ["--notify"], "read_rows"),
}


@pytest.mark.parametrize("job", sorted(SCHEDULED))
def test_every_scheduled_entry_point_stops_on_another_machine_before_any_work(job, tmp_path, monkeypatch, capsys):
    marker = tmp_path / "runner-host"
    marker.write_text("spix-server\n")
    monkeypatch.setenv("SPIX_RUNNER_HOST_FILE", str(marker))
    monkeypatch.setattr(runner_guard, "this_host", lambda: "andreis-macbook-pro")
    assert SCHEDULED[job](monkeypatch) == 0
    out = capsys.readouterr()
    assert "not the runner: andreis-macbook-pro" in out.out + out.err


def test_the_scheduled_job_still_runs_on_the_runner(tmp_path, monkeypatch):
    marker = tmp_path / "runner-host"
    marker.write_text("spix-server\n")
    monkeypatch.setenv("SPIX_RUNNER_HOST_FILE", str(marker))
    monkeypatch.setattr(runner_guard, "this_host", lambda: "spix-server")
    ran = []
    monkeypatch.setattr(cli, "cmd_fixtures_live", lambda args: ran.append(args.command) or 0)
    assert cli.main(["fixtures-live"]) == 0 and ran == ["fixtures-live"]


def test_a_mac_goes_by_its_stable_local_name_not_its_network_address(monkeypatch):
    monkeypatch.setattr(runner_guard.sys, "platform", "darwin")
    monkeypatch.setattr(runner_guard.socket, "gethostname", lambda: "192.168.1.23")
    monkeypatch.setattr(runner_guard.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "Andreis-MacBook-Pro\n"}))
    assert runner_guard.this_host() == "andreis-macbook-pro"
    monkeypatch.setattr(runner_guard.sys, "platform", "linux")
    monkeypatch.setattr(runner_guard.socket, "gethostname", lambda: "vps-1a2b3c.vps.ovh.net")
    assert runner_guard.this_host() == "vps-1a2b3c"
