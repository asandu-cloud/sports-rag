"""New markets (D158, plan 2026-12-17-new-markets task 3): with ``SPIX_NEW_MARKETS`` on, a read keeps the event's
``extra_markets`` as one priced-only result. It has no projection, is never selected, and leaves the card and the
statistical cache as they were."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag_ingest"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import market_service  # noqa: E402
from core.market_result import DecisionStatus  # noqa: E402
from tests.test_market_service import _event  # noqa: E402

ROWS = [{"bookmaker": "Pinnacle", "bet_id": 12, "selection": "Home/Draw", "line": None, "price": 1.30},
        {"bookmaker": "Pinnacle", "bet_id": 6, "selection": "Over", "line": 1.5, "price": 3.00}]
REASON = "Priced from the bookmakers only; Spix has no projection for these markets (D158)."


@pytest.fixture(autouse=True)
def models():
    audit = {"temporal_status": "fixture_rows_strictly_before_target_date",
             "current_season_matches": 12, "effective_sample_size": 12}

    def scores(*args, **kwargs):
        from prob_models import dixon_coles_scoreline_matrix
        matrix = dixon_coles_scoreline_matrix(1.6, 1.6)
        return {(h, a): p for h, row in enumerate(matrix) for a, p in enumerate(row)}, 1.6, 1.6

    with mock.patch.object(market_service, "get_prediction_profile_context", return_value=({"goals_for_pm": 1.6}, audit)), \
            mock.patch.object(market_service, "projected_correct_score_probs", side_effect=scores), \
            mock.patch.object(market_service, "projected_total_goals", return_value=(3.2, 3.0, 3.4)):
        yield


def results(monkeypatch, switch, rows=ROWS):
    monkeypatch.setenv("SPIX_NEW_MARKETS", switch)
    event = _event()
    if rows is not None:
        event["extra_markets"] = rows
    return market_service.evaluate_event(event, "EPL", ("goals",), generated_at="2026-12-20T12:00:00Z",
                                         input_snapshot_id="recorded:fixture-123")


def test_off_adds_nothing(monkeypatch):
    off = results(monkeypatch, "off")
    assert [r.market.key for r in off] == ["totals"] and off[0].projection.value == 3.2
    assert off[0].decision.status == DecisionStatus.RECOMMENDED
    assert [r.market.key for r in results(monkeypatch, "on", rows=None)] == ["totals"]
    assert [r.market.key for r in results(monkeypatch, "on", rows=[])] == ["totals"]


def test_on_adds_one_priced_only_result(monkeypatch):
    goals, priced = results(monkeypatch, "on")
    assert goals.market.key == "totals"
    assert (priced.market.key, priced.market.group, priced.market.unit) == ("priced_markets", "priced_markets", "price")
    assert priced.projection.value is None and priced.projection.unit == "price"
    assert priced.decision.status == DecisionStatus.UNAVAILABLE and priced.decision.reason == REASON
    assert priced.context["priced_rows"] == ROWS
    assert priced.context["engine_switches"]["SPIX_NEW_MARKETS"] == "on"
    assert priced.provenance.input_snapshot_id == "recorded:fixture-123"
    assert priced.provenance.generated_at == goals.provenance.generated_at
    assert priced.fixture == goals.fixture
    priced.to_dict()  # stored with the read


def test_priced_result_is_never_selected(monkeypatch):
    from data_platform.services.match_read_compiler import compile_match_read

    off = compile_match_read(results(monkeypatch, "off"))
    on = compile_match_read(results(monkeypatch, "on"))
    assert on.selections == off.selections and on.status == off.status
    assert len(on.canonical_results) == 2


def test_card_builds_with_priced_result(monkeypatch):
    from data_platform.services.match_read_cards import build_match_read_card

    monkeypatch.setenv("SPIX_RECOMMENDATIONS", "on")
    canonical = [r.to_dict() for r in results(monkeypatch, "on")]
    read = {"id": 1, "fixture": canonical[0]["fixture"], "stage": "pre_match", "version": 1, "status": "no_bet",
            "thesis": "No bet.", "selections": [], "packages": [], "game_script": {},
            "data": {"canonical_results": canonical}, "provenance": {"evaluated_at": "2026-12-20T12:00:00Z"}}
    card = build_match_read_card(read)
    assert card["fixture"]["event_id"] == "fixture-123"


def test_statistical_cache_not_cleared(monkeypatch):
    with mock.patch.object(market_service, "invalidate_statistical_cache") as invalidate:
        found = results(monkeypatch, "on")
    assert len(found) == 2 and not invalidate.called


def test_the_read_keeps_its_matchs_signals_and_never_fails_for_them(monkeypatch):
    """D181: the signals behind Spix's picks go with the prices, by the match's API-Football id."""
    from data_platform.services import pick_signals_store as store

    asked = []
    context = lambda: results(monkeypatch, "on")[1].context  # noqa: E731
    monkeypatch.setattr(store, "read", lambda event_id: asked.append(event_id) or {"strictness": 0.3})
    assert context()["pick_signals"] == {"strictness": 0.3} and asked == [_event()["id"]]
    monkeypatch.setattr(store, "read", lambda event_id: None)
    assert "pick_signals" not in context()
    monkeypatch.setattr(store, "read", lambda event_id: 1 / 0)
    assert "pick_signals" not in context()
