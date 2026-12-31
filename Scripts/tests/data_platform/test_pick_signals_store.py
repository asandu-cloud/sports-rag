"""The signals behind Spix's picks (D181): the coming matches', written after each schedule sync, kept with each read."""
import json
import sqlite3
from contextlib import nullcontext
from datetime import timedelta

import pytest

from data_platform import new_markets
from data_platform import reasoned_picks as rp
from data_platform.services import mixed_parlays_store, pick_signals_store as store
from Scripts.tests.data_platform.test_mixed_parlays_store import NINE, played  # noqa: F401


@pytest.fixture
def built(played, tmp_path):  # noqa: F811
    path = tmp_path / "signals.sqlite3"
    build = lambda now=NINE, **kw: store.build(path, now=now, **{"session_factory": played, "gate": nullcontext, **kw})  # noqa: E731
    build.path = path
    return build


def test_the_coming_five_days_are_written(built):
    assert built() == {"status": "built", "matches": 3}  # 501 and 502 today, 503 tomorrow Bucharest time
    kept = store.read("501", built.path, now=NINE)
    assert kept["signals"]["home"]["facts"]["days"] == 7 and kept["referee"] and kept["built_at"] == NINE.isoformat()
    assert store.read("400", built.path, now=NINE) is None  # finished


def test_the_parlays_day_reads_todays_matches_as_before(played):  # noqa: F811
    with played() as session:
        today = mixed_parlays_store.day_inputs(session, now=NINE)[1]
        coming = mixed_parlays_store.day_inputs(session, now=NINE, days=5)[1]
    assert [f.fixture_id for f in today] == [501, 502] and [f.fixture_id for f in coming] == [501, 502, 503]


def test_a_read_restores_what_json_changed(built):
    built()
    kept = json.loads(json.dumps(store.read("501", built.path, now=NINE)))
    told = rp.signals_of([{"context": {"pick_signals": kept}}])
    assert told is not None and set(told["signals"]["home"]["facts"]["finishing"]) == {15, 5}


def test_a_new_build_replaces_the_old(built):
    built()
    assert built(NINE + timedelta(days=1))["matches"] == 0  # all three have kicked off
    assert store.read("501", built.path, now=NINE + timedelta(days=1)) is None


def test_old_signals_are_not_used(built):
    built()
    assert store.read("503", built.path, now=NINE + timedelta(hours=23)) is not None
    assert store.read("503", built.path, now=NINE + timedelta(hours=25)) is None


@pytest.mark.parametrize("event_id", ["abc", "", None])
def test_an_unknown_match_or_file_is_none(built, event_id, tmp_path):
    assert store.read("501", tmp_path / "none.sqlite3", now=NINE) is None
    built()
    assert store.read(event_id, built.path, now=NINE) is None


def test_a_damaged_file_is_none(tmp_path):
    path = tmp_path / "bad.sqlite3"
    path.write_text("not a database, and long enough to be read as one" * 20)
    assert store.read("501", path, now=NINE) is None


def test_a_busy_database_keeps_the_last_file(built):
    from data_platform.services.refresh_coordination import RefreshBusy

    def busy():
        raise RefreshBusy("x")
    built()
    assert built(gate=busy) == {"status": "busy", "matches": 0}
    assert store.read("501", built.path, now=NINE) is not None


def test_the_read_keeps_its_matchs_signals(monkeypatch):
    from core import market_service

    rows = [{"bookmaker": "Pinnacle", "bet_id": 12, "selection": "Home/Draw", "line": None, "price": 1.30}]
    event = {"id": "501", "home_team": "A", "away_team": "B", "commence_time": "2026-12-26T15:00:00Z", "extra_markets": rows}
    monkeypatch.setenv(new_markets.SWITCH, "on")
    asked = []
    monkeypatch.setattr(store, "read", lambda event_id: asked.append(event_id) or {"strictness": 0.3})
    assert market_service._priced_markets_result(event, "EPL").context["pick_signals"] == {"strictness": 0.3} and asked == ["501"]
    monkeypatch.setattr(store, "read", lambda event_id: None)
    assert "pick_signals" not in market_service._priced_markets_result(event, "EPL").context
    monkeypatch.setattr(store, "read", lambda event_id: (_ for _ in ()).throw(sqlite3.OperationalError("x")))
    assert "pick_signals" not in market_service._priced_markets_result(event, "EPL").context


def test_the_schedule_job_survives_a_signals_failure(monkeypatch, settings):
    from data_platform import cli
    from data_platform.services import runner_guard

    ran = []
    monkeypatch.setattr(runner_guard, "stop", lambda command: False)
    monkeypatch.setattr(cli, "cmd_sync_schedule", lambda args: 0)
    monkeypatch.setattr(mixed_parlays_store, "run_day", lambda *a, **k: ran.append("parlays"))
    monkeypatch.setattr(store, "build", lambda *a, **k: ran.append("signals") or (_ for _ in ()).throw(ValueError("no")))
    assert cli.main(["sync-schedule", "--days-ahead", "7"]) == 0 and ran == ["parlays", "signals"]
