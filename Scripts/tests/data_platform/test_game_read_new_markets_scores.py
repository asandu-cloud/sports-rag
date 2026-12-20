"""New-markets bench, task 4: scoring and the report (D158, plan 2026-12-18-new-markets-bench). Each model's log loss
against the market's own on the same bets, its interval over resampled weeks, the verdict, the Most likely hit rate and
the value return; 2026 is scored once per model version."""
from __future__ import annotations

import json
from datetime import date, timedelta

import pytest

from Scripts.data_platform.game_read import new_markets_scores as ns
from Scripts.data_platform.game_read.new_markets_data import Bet
from Scripts.ops import game_read_bench

PATHS = ("--price-table", "pt.sqlite3", "--oddspapi", "papi.sqlite3")


def bets(n=400, market="h1_goals", start=date(2026, 1, 3)):
    out = []
    for i in range(n):
        day = (start + timedelta(days=i // 4)).isoformat()
        won = i % 3 != 0  # over comes in 2 of 3 times; the market says 0.62
        out.append(Bet(i, day, "EPL", market, "over", 0.5, 0.62, 1.55, "won" if won else "lost"))
        out.append(Bet(i, day, "EPL", market, "under", 0.5, 0.38, 2.45, "lost" if won else "won"))
    return out


def test_same_matches_for_model_and_market():
    found = bets()
    sharp = lambda b: (0.66 if b.side == "over" else 0.34) if b.match_id % 2 == 0 else None  # noqa: E731
    scored = ns.score(found, sharp)["h1_goals"]
    assert scored["bets"] == len([b for b in found if b.match_id % 2 == 0])
    market_on_same = ns.log_loss([b for b in found if b.match_id % 2 == 0], lambda b: b.chance)
    model_on_same = ns.log_loss([b for b in found if b.match_id % 2 == 0], sharp)
    assert scored["log_loss"]["estimate"] == pytest.approx(100 * (model_on_same - market_on_same) / market_on_same)
    assert scored["log_loss"]["low"] < scored["log_loss"]["high"]


def test_zero_line_scores_zero():
    found = ns.score(bets(), lambda b: b.chance)
    assert ns.zero_line(found)["passed"]
    assert found["h1_goals"]["log_loss"]["estimate"] == 0 and found["h1_goals"]["verdict"] == "no better"
    off = ns.score(bets(), lambda b: b.chance + (0.01 if b.side == "over" else -0.01))
    assert not ns.zero_line(off)["passed"]


def test_small_market_has_no_verdict():
    small = ns.score(bets(n=100), lambda b: 0.66 if b.side == "over" else 0.34)["h1_goals"]
    assert small["bets"] == 200 and small["verdict"] is None  # under MIN_VALUE_PICKS: the count, no verdict
    large = ns.score(bets(n=600), lambda b: 0.66 if b.side == "over" else 0.34)["h1_goals"]
    assert large["verdict"] == "beats the market"  # 2 in 3 came in, the model said 0.66, the market 0.62
    assert large["most_likely"]["picks"] == 600 and large["most_likely"]["hit"] == pytest.approx(400 / 600)
    assert large["value"]["bets"] == 600  # 0.66 x 1.55 >= 1.02 on every over


def test_locked_year_runs_once_per_version(tmp_path, monkeypatch):
    ledger = tmp_path / "locked-runs.jsonl"
    ledger.write_text(json.dumps({"block": ns.BLOCK, "models": ["market", "half-split.v1"]}) + "\n")
    assert ns.already_run(ledger, ["market", "half-split.v1", "team-counts.v1"]) == ["half-split.v1"]
    monkeypatch.setattr(game_read_bench, "LEDGER", ledger)
    monkeypatch.setattr(game_read_bench, "_bench_code_changes", lambda: "")
    assert game_read_bench.main(["new-markets", "--models", "half-split", *PATHS, "--out", str(tmp_path / "x")]) == 2  # unnamed
    assert game_read_bench.main(["new-markets", "--models", "half-split", "--confirm-locked", *PATHS,
                                 "--out", str(tmp_path / "x")]) == 2  # already run
    assert not (tmp_path / "x").exists()


def test_run_reads_the_files_it_is_given(tmp_path, monkeypatch):
    """The live price table and backfill sit on the server: the run takes copies' paths, never a stale default."""
    from Scripts.data_platform.game_read import new_markets_data

    class Stop(Exception):
        pass

    seen = {}

    def bets(rows, **kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(game_read_bench, "LEDGER", tmp_path / "locked-runs.jsonl")
    monkeypatch.setattr(game_read_bench, "_bench_code_changes", lambda: "")
    monkeypatch.setattr(new_markets_data, "load", lambda: [])
    monkeypatch.setattr(new_markets_data, "bets", bets)
    with pytest.raises(Stop):
        game_read_bench.main(["new-markets", "--confirm-locked", "--price-table", str(tmp_path / "pt.sqlite3"),
                              "--oddspapi", str(tmp_path / "papi.sqlite3"), "--out", str(tmp_path / "x")])
    assert seen == {"price_table_path": tmp_path / "pt.sqlite3", "oddspapi_path": tmp_path / "papi.sqlite3"}
