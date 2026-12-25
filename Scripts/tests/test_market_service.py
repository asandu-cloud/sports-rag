from __future__ import annotations

import sys
import os
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag_ingest"))

from core.market_result import DecisionStatus
from core import market_service


def _event() -> dict:
    return {
        "id": "fixture-123",
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "commence_time": "2026-05-01T15:00:00Z",
        "bookmakers": [
            {
                "title": "Book",
                "markets": [
                    {
                        "key": "totals",
                        "outcomes": [
                            {"name": "Over", "point": 2.5, "price": 2.05},
                            {"name": "Under", "point": 2.5, "price": 1.80},
                        ],
                    },
                    {
                        "key": "btts",
                        "outcomes": [
                            {"name": "Yes", "price": 1.95},
                            {"name": "No", "price": 1.95},
                        ],
                    },
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": "Arsenal", "price": 2.10},
                            {"name": "Draw", "price": 3.60},
                            {"name": "Chelsea", "price": 3.80},
                        ],
                    },
                    {
                        "key": "spreads",
                        "outcomes": [
                            {"name": "Arsenal", "point": -0.5, "price": 2.05},
                            {"name": "Chelsea", "point": 0.5, "price": 1.85},
                        ],
                    },
                ],
            }
        ],
    }


class MarketServiceTests(unittest.TestCase):
    def setUp(self):
        audit = {"temporal_status": "fixture_rows_strictly_before_target_date",
                 "current_season_matches": 12, "effective_sample_size": 12}
        quality = mock.patch.object(market_service, "get_prediction_profile_context", return_value=({"goals_for_pm": 1.6}, audit))
        quality.start()
        self.addCleanup(quality.stop)
        def score_snapshot(*args, **kwargs):
            from prob_models import dixon_coles_scoreline_matrix
            total = market_service.projected_total_goals(*args, **kwargs)[0]
            if total is None:
                return None, None, None
            matrix = dixon_coles_scoreline_matrix(total / 2, total / 2)
            return {(h, a): p for h, row in enumerate(matrix) for a, p in enumerate(row)}, total / 2, total / 2
        scores = mock.patch.object(market_service, "projected_correct_score_probs", side_effect=score_snapshot)
        scores.start()
        self.addCleanup(scores.stop)

    def test_goals_total_returns_a_reproducible_structured_recommendation(self):
        with mock.patch.object(market_service, "projected_total_goals", return_value=(3.2, 3.0, 3.4)):
            result = market_service.evaluate_market(
                _event(), "EPL", "goals",
                input_snapshot_id="recorded:fixture-123",
                generated_at="2026-08-21T12:00:00Z",
            )

        self.assertEqual(result.fixture.event_id, "fixture-123")
        self.assertEqual(result.market.key, "totals")
        self.assertEqual(result.market.group, "goals")
        self.assertEqual(result.projection.value, 3.2)
        self.assertEqual(result.decision.status, DecisionStatus.RECOMMENDED)
        self.assertEqual(result.decision.quote.side, "over")
        self.assertEqual(result.decision.quote.line, 2.5)
        self.assertEqual(result.provenance.input_snapshot_id, "recorded:fixture-123")
        self.assertEqual(result.provenance.generated_at, "2026-08-21T12:00:00Z")

    def test_model_version_defaults_to_the_deployed_system_version(self):
        with mock.patch.object(market_service, "projected_total_goals", return_value=(3.2, 3.0, 3.4)):
            default = market_service.evaluate_market(_event(), "EPL", "goals")
            explicit = market_service.evaluate_market(_event(), "EPL", "goals", model_version="ml-goals.v3")

        system = market_service.prediction_system_manifest()["version"]
        self.assertEqual(default.provenance.model_version, system)
        self.assertEqual(default.provenance.system_version, system)
        self.assertEqual(explicit.provenance.model_version, "ml-goals.v3")

    def test_result_records_the_engine_switches_in_effect(self):
        env = {"SPIX_COUNT_DISPERSION": "Fixed", "DOCUMENT_STORE": "postgres"}
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(market_service, "projected_total_goals", return_value=(3.2, 3.0, 3.4)):
            result = market_service.evaluate_market(_event(), "EPL", "goals")

        self.assertEqual(result.context["engine_switches"], {
            "version": "engine-switches.v1", "DOCUMENT_STORE": "chroma", "SPIX_COUNT_DISPERSION": "fixed",
            "SPIX_DEVIG_METHOD": "proportional", "SPIX_MARKET_ANCHOR": "off", "SPIX_SELECTION_POLICY": "legacy",
            "SPIX_BOOKMAKER_SET": "all", "SPIX_CONFIDENCE_LABELS": "edge", "SPIX_CARDS_REFERENCE": "off",
            "SPIX_BEST_BETS": "likeliest", "SPIX_NEW_MARKETS": "off",
            "SPIX_MOST_LIKELY_PRICED": "off", "ignored": {"DOCUMENT_STORE": "postgres"}})

    def test_the_engine_labels_a_result_as_it_is_built(self):
        with mock.patch.dict(os.environ, {"SPIX_CONFIDENCE_LABELS": "evidence"}), \
                mock.patch.object(market_service, "projected_total_goals", return_value=(3.2, 3.0, 3.4)):
            result = market_service.evaluate_market(_event(), "EPL", "goals")
        self.assertEqual(result.decision.status, DecisionStatus.RECOMMENDED)
        self.assertEqual(result.decision.confidence, "low")  # no price confirmation yet: the age is unknown
        self.assertEqual(result.context["confidence_evidence"]["label"], "low")
        self.assertEqual(result.context["confidence_evidence"]["book_count"], 1)
        with mock.patch.object(market_service, "projected_total_goals", return_value=(3.2, 3.0, 3.4)):
            edge = market_service.evaluate_market(_event(), "EPL", "goals")
        self.assertNotIn("confidence_evidence", edge.context)  # the switch off: today's label

    def test_missing_profile_data_is_unavailable_without_running_selection(self):
        with mock.patch.object(market_service, "projected_total_corners", return_value=(None, None, None)):
            result = market_service.evaluate_market(
                _event(), "EPL", "corners", generated_at="2026-08-21T12:00:00Z"
            )

        self.assertEqual(result.decision.status, DecisionStatus.UNAVAILABLE)
        self.assertIn("Insufficient profile data", result.decision.reason)
        self.assertIsNone(result.decision.quote)

    def test_result_carries_auditable_input_quality(self):
        home_audit = {
            "team": "Arsenal",
            "temporal_status": "fixture_rows_strictly_before_target_date",
            "current_season_matches": 1,
            "prior_weight": 0.8889,
        }
        away_audit = {
            "team": "Chelsea",
            "temporal_status": "fixture_rows_strictly_before_target_date",
            "current_season_matches": 1,
            "prior_weight": 0.8889,
        }
        with mock.patch.object(market_service, "projected_total_goals", return_value=(3.2, 3.0, 3.4)), \
             mock.patch.object(
                 market_service,
                 "get_prediction_profile_context",
                 side_effect=[({}, home_audit), ({}, away_audit)],
             ):
            result = market_service.evaluate_market(
                _event(), "EPL", "goals", generated_at="2026-08-21T12:00:00Z"
            )

        quality = result.context["data_quality"]
        self.assertEqual(quality["schema_version"], "prediction-input-quality.v1")
        self.assertEqual(quality["profiles"]["home"], home_audit)
        self.assertEqual(quality["profiles"]["away"], away_audit)
        self.assertEqual(quality["odds"]["bookmaker_count"], 1)
        self.assertGreater(quality["odds"]["priced_option_count"], 0)
        self.assertEqual(quality["odds"]["freshness"], "unknown")

    def test_one_current_match_suppresses_an_otherwise_qualified_total(self):
        audit = {
            "temporal_status": "fixture_rows_strictly_before_target_date",
            "current_season_matches": 1,
            "effective_sample_size": 9.0,
        }
        with mock.patch.object(market_service, "projected_total_goals", return_value=(4.0, 3.8, 4.1)), \
             mock.patch.object(market_service, "get_prediction_profile_context", side_effect=[({}, audit), ({}, audit)]), \
             mock.patch.object(market_service, "get_blended_variance", return_value=4.0):
            result = market_service.evaluate_market(
                _event(), "EPL", "goals", generated_at="2026-08-21T12:00:00Z"
            )

        self.assertEqual(result.decision.status, DecisionStatus.NO_BET)
        self.assertIn("Data-quality guardrail", result.decision.reason)
        guardrail = result.context["data_quality"]["recommendation_guardrail"]
        self.assertEqual(guardrail["status"], "suppressed")
        self.assertGreater(result.projection.variance, result.projection.value)

    def test_early_ucl_uses_qualified_domestic_profiles_without_ucl_suppression(self):
        domestic_anchored_audit = {
            "schema_version": "prediction-profile-context.v1",
            "competition_type": "european",
            "competition": "UCL",
            "profile_mode": "domestic_only_early_europe",
            "source_leagues": ["Bundesliga"],
            "weights": {"domestic": 1.0, "european": 0.0},
            "temporal_status": "fixture_rows_strictly_before_target_date",
            "current_season_matches": 3,
            "effective_sample_size": 11.0,
            "competition_current_season_matches": 0,
            "competition_effective_sample_size": 8.0,
        }
        with mock.patch.object(market_service, "projected_total_goals", return_value=(4.0, 3.8, 4.1)), \
             mock.patch.object(
                 market_service,
                 "get_prediction_profile_context",
                 side_effect=[({"goals_for_pm": 2.0}, domestic_anchored_audit)] * 2,
             ), \
             mock.patch.object(market_service, "get_blended_variance", return_value=4.0):
            result = market_service.evaluate_market(
                _event(), "UCL", "goals", generated_at="2026-09-08T17:00:00Z"
            )

        self.assertEqual(result.decision.status, DecisionStatus.RECOMMENDED)
        self.assertEqual(result.decision.confidence, "low")
        guardrail = result.context["data_quality"]["recommendation_guardrail"]
        self.assertTrue(guardrail["eligible"])
        self.assertIn("Early European competition sample", " ".join(guardrail["reasons"]))

    def test_shadow_mode_withholds_a_canonical_recommendation_at_the_service_boundary(self):
        with mock.patch.object(market_service, "projected_total_goals", return_value=(3.2, 3.0, 3.4)), \
             mock.patch.object(market_service, "_total_variance", return_value=(None, {"source": "test"})), \
             mock.patch.object(market_service, "_apply_quality_guardrails", side_effect=lambda decision, *_args, **_kwargs: decision), \
             mock.patch.dict(os.environ, {"PREDICTION_RELEASE_MODE": "shadow"}, clear=False):
            result = market_service.evaluate_market(
                _event(), "EPL", "goals", generated_at="2026-08-21T12:00:00Z"
            )

        self.assertEqual(result.decision.status, DecisionStatus.NO_BET)
        self.assertIn("Shadow mode", result.decision.reason)
        self.assertEqual(result.context["release_policy"]["mode"], "shadow")
        self.assertEqual(result.context["release_candidate"]["status"], "recommended")

    def test_btts_uses_the_shared_selector_and_keeps_goal_split_as_evidence(self):
        with mock.patch.object(market_service, "projected_btts_prob", return_value=(0.64, 1.8, 1.4, 1.7, 1.3)):
            result = market_service.evaluate_market(
                _event(), "EPL", "btts", generated_at="2026-08-21T12:00:00Z"
            )

        self.assertEqual(result.market.key, "btts")
        self.assertEqual(result.projection.value, 0.64)
        self.assertEqual(result.decision.status, DecisionStatus.RECOMMENDED)
        self.assertEqual(result.decision.quote.side, "yes")
        self.assertEqual(result.evidence[0].code, "btts_goal_split")
        self.assertEqual(result.evidence[0].values["home_goals"], 1.8)

    def test_moneyline_without_prices_is_unavailable_not_a_no_bet(self):
        no_price_event = _event()
        no_price_event["bookmakers"] = []
        with mock.patch.object(market_service, "projected_moneyline_probs", return_value=(0.55, 0.24, 0.21, 1.8, 1.0)):
            result = market_service.evaluate_market(
                no_price_event, "EPL", "moneyline", generated_at="2026-08-21T12:00:00Z"
            )

        self.assertEqual(result.decision.status, DecisionStatus.UNAVAILABLE)
        self.assertIn("No market prices", result.decision.reason)

    def test_event_evaluation_preserves_requested_market_order(self):
        with mock.patch.object(market_service, "projected_total_goals", return_value=(3.2, 3.0, 3.4)), \
             mock.patch.object(market_service, "projected_btts_prob", return_value=(0.64, 1.8, 1.4, 1.7, 1.3)):
            results = market_service.evaluate_event(
                _event(), "EPL", markets=("btts", "goals"), generated_at="2026-08-21T12:00:00Z"
            )

        self.assertEqual([result.market.key for result in results], ["btts", "totals"])

    def test_unknown_market_is_rejected_before_data_access(self):
        with self.assertRaisesRegex(ValueError, "Unsupported canonical market"):
            market_service.evaluate_market(_event(), "EPL", "correct_score")


if __name__ == "__main__":
    unittest.main()
