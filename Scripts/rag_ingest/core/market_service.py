"""Canonical pre-match market evaluation service.

The service assembles core projections, normalized odds, and shared line
selection into ``MarketResult`` objects.  It is intentionally presentation-free
and supplies the canonical website and Discord prediction paths.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional
from .projection_cache import statistic, statistical_reuse, invalidate as invalidate_statistical_cache
from . import engine_switches, market_goal_model
from .system_identity import prediction_system_manifest

try:
    from core.prediction_metrics import timed, timed_call
    from core.team_resolution import profile_cache_boundary
    from core.line_selection import (
        choose_best_moneyline_side,
        confidence_from_edge,
        market_anchor_scope,
        market_anchor_record,
        select_best_btts_recommendation,
        select_best_spread_recommendation,
        select_best_total_recommendation,
    )
    from core.market_result import (
        Decision,
        DecisionStatus,
        EvidenceItem,
        FixtureRef,
        MarketRef,
        MarketResult,
        Projection,
        Provenance,
        decision_from_selector,
    )
    from core.odds_extraction import (
        extract_btts_odds,
        extract_moneyline_odds,
        extract_spread_line_options,
        extract_total_line_options,
    )
    from core.projections import (
        projected_btts_prob,
        projected_correct_score_probs,
        projected_goal_difference,
        projected_moneyline_probs,
        projected_total_cards,
        projected_total_corners,
        projected_total_goals,
        projected_total_sot,
    )
    from core.team_resolution import get_blended_variance, get_prediction_profile_context
    from core.prediction_guardrails import (
        assess_market_quality,
        cap_confidence,
        resolve_total_variance,
    )
    from core.release_control import apply_release_policy
except ImportError:
    from .prediction_metrics import timed, timed_call
    from .team_resolution import profile_cache_boundary
    from .line_selection import (  # type: ignore[no-redef]
        choose_best_moneyline_side,
        confidence_from_edge,
        market_anchor_scope,
        market_anchor_record,
        select_best_btts_recommendation,
        select_best_spread_recommendation,
        select_best_total_recommendation,
    )
    from .market_result import (  # type: ignore[no-redef]
        Decision,
        DecisionStatus,
        EvidenceItem,
        FixtureRef,
        MarketRef,
        MarketResult,
        Projection,
        Provenance,
        decision_from_selector,
    )
    from .odds_extraction import (  # type: ignore[no-redef]
        extract_btts_odds,
        extract_moneyline_odds,
        extract_spread_line_options,
        extract_total_line_options,
    )
    from .projections import (  # type: ignore[no-redef]
        projected_btts_prob,
        projected_correct_score_probs,
        projected_goal_difference,
        projected_moneyline_probs,
        projected_total_cards,
        projected_total_corners,
        projected_total_goals,
        projected_total_sot,
    )
    from .team_resolution import get_blended_variance, get_prediction_profile_context  # type: ignore[no-redef]
    from .prediction_guardrails import (  # type: ignore[no-redef]
        assess_market_quality,
        cap_confidence,
        resolve_total_variance,
    )
    from .release_control import apply_release_policy  # type: ignore[no-redef]


# European-profile policy revisions are recorded in the profile-context audit
# carried by each result. Keep this established pipeline identifier stable so
# historical domestic regression baselines remain directly comparable.
CANONICAL_PIPELINE_VERSION = "core-market-service.v1"
SUPPORTED_MARKETS = ("goals", "corners", "cards", "sot", "btts", "moneyline", "spreads")
_TOTAL_MARKETS = {"goals", "corners", "cards", "sot"}
_TOTAL_VARIANCE_KEYS = {
    "goals": "goals_var",
    "corners": "corners_for_var",
    "cards": "cards_var",
    "sot": "sot_for_var",
}


def _event_text(event: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        value = event.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _fixture_ref(event: Mapping[str, Any], league: str) -> FixtureRef:
    home = _event_text(event, "home_team", "home")
    away = _event_text(event, "away_team", "away")
    kickoff = _event_text(event, "commence_time", "fixture_date", "kickoff") or None
    event_id = _event_text(event, "id", "event_id", "fixture_id")
    if not event_id:
        event_id = hashlib.sha256(
            f"{league}|{home}|{away}|{kickoff or ''}".encode("utf-8")
        ).hexdigest()[:24]
    return FixtureRef(event_id=event_id, league=league, home_team=home, away_team=away, kickoff=kickoff)


def _snapshot_id(event: Mapping[str, Any], league: str, fixture_date: Optional[str]) -> str:
    try:
        encoded = json.dumps(
            {"league": league, "fixture_date": fixture_date, "event": dict(event)},
            sort_keys=True,
            default=str,
            separators=(",", ":"),
        )
    except (TypeError, ValueError):
        encoded = f"{league}|{fixture_date or ''}|{event!r}"
    return f"event:{hashlib.sha256(encoded.encode('utf-8')).hexdigest()[:24]}"


def _generated_at(value: Optional[str]) -> str:
    if value:
        return value
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _priced_option_count(event: Mapping[str, Any]) -> int:
    """Count available raw prices without assuming a single odds provider shape."""
    count = 0
    for bookmaker in event.get("bookmakers") or []:
        if not isinstance(bookmaker, Mapping):
            continue
        for market in bookmaker.get("markets") or []:
            if not isinstance(market, Mapping):
                continue
            for outcome in market.get("outcomes") or []:
                if not isinstance(outcome, Mapping):
                    continue
                try:
                    if float(outcome.get("price", outcome.get("odds"))) > 1.0:
                        count += 1
                except (TypeError, ValueError):
                    continue
    return count


def _event_timestamp(event: Mapping[str, Any]) -> Optional[str]:
    for key in ("odds_updated_at", "updated_at", "last_update", "timestamp"):
        value = event.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _lineup_quality(lineup_ctx: Any) -> Dict[str, Any]:
    source = str(getattr(lineup_ctx, "source", "") or "unavailable")
    return {
        "source": source,
        "state": "confirmed" if source == "lineups" else "expected_or_unavailable",
    }


@timed("input_quality")
def _input_quality(
    *,
    fixture: FixtureRef,
    event: Mapping[str, Any],
    fixture_date: Optional[str],
    lineup_ctx: Any,
) -> Dict[str, Any]:
    """Build audit evidence only; selector gates consume it in the next phase.

    The report deliberately records unknown freshness rather than inventing a
    quality score.  It travels in ``MarketResult.context`` so every delivery
    surface, snapshot, and later tracker has the same input facts.
    """
    profiles = statistic("profile_quality", _profile_quality, fixture, fixture_date)
    if profiles.get("status") != "available":
        invalidate_statistical_cache()

    bookmaker_count = sum(
        1 for bookmaker in (event.get("bookmakers") or []) if isinstance(bookmaker, Mapping)
    )
    odds_snapshot_at = _event_timestamp(event)
    return {
        "schema_version": "prediction-input-quality.v1",
        "fixture_date": fixture_date,
        "profiles": profiles,
        "odds": {
            "bookmaker_count": bookmaker_count,
            "priced_option_count": _priced_option_count(event),
            "snapshot_at": odds_snapshot_at,
            "freshness": "timestamped" if odds_snapshot_at else "unknown",
        },
        "lineup": _lineup_quality(lineup_ctx),
    }


def _profile_quality(fixture, fixture_date):
    try:
        home_effective, home_profile = get_prediction_profile_context(
            fixture.home_team, fixture.league, target_date=fixture_date,
        )
        away_effective, away_profile = get_prediction_profile_context(
            fixture.away_team, fixture.league, target_date=fixture_date,
        )
        profile_status = "available" if home_effective and away_effective else "unavailable"
    except Exception as exc:  # Audit collection must never block a projection.
        home_profile = {"team": fixture.home_team, "status": "unavailable"}
        away_profile = {"team": fixture.away_team, "status": "unavailable"}
        profile_status = f"unavailable:{type(exc).__name__}"

    return {
        "status": profile_status, "home": home_profile, "away": away_profile,
    }


def _with_confidence(decision: Decision, stat_group: str) -> Decision:
    if not decision.is_recommended:
        return decision
    confidence = confidence_from_edge(
        abs(decision.value_edge or 0.0),
        stat_group=stat_group,
        model_prob=decision.model_probability,
        value_edge_pct=decision.value_edge,
    )
    return replace(decision, confidence=confidence)


def _total_variance(
    home: str,
    away: str,
    league: str,
    market: str,
    projection_total: Optional[float],
    fixture_date: Optional[str],
) -> tuple[Optional[float], Dict[str, Any]]:
    stat_key = _TOTAL_VARIANCE_KEYS[market]
    try:
        home_variance = get_blended_variance(home, league, stat_key, fixture_date=fixture_date)
        away_variance = get_blended_variance(away, league, stat_key, fixture_date=fixture_date)
    except Exception as exc:
        home_variance = None
        away_variance = None
        variance, details = resolve_total_variance(market, projection_total, None, None)
        details["lookup_error"] = type(exc).__name__
        return variance, details
    return resolve_total_variance(market, projection_total, home_variance, away_variance)


def _apply_quality_guardrails(
    decision: Decision,
    result_context: Dict[str, Any],
    market: str,
    *,
    variance_source: Optional[str] = None,
    referee_source: Optional[str] = None,
    market_priced: bool = False,
) -> Decision:
    quality = result_context.get("data_quality")
    if not isinstance(quality, dict):
        quality = {"profiles": {"status": "unavailable"}}
        result_context["data_quality"] = quality
    assessment = assess_market_quality(
        quality,
        market,
        variance_source=variance_source,
        referee_source=referee_source,
        market_priced=market_priced,
    )
    quality["recommendation_guardrail"] = assessment
    if not decision.is_recommended:
        return decision
    if not assessment["eligible"]:
        reason = "Data-quality guardrail: " + " ".join(assessment["reasons"])
        return replace(
            decision,
            status=DecisionStatus.NO_BET,
            confidence="low",
            reason=reason,
        )
    return replace(decision, confidence=cap_confidence(
        decision.confidence, assessment.get("confidence_cap"),
    ))


def _unavailable(reason: str) -> Decision:
    return Decision(status=DecisionStatus.UNAVAILABLE, reason=reason)


def _components_evidence(season: Optional[float], recent: Optional[float]) -> List[EvidenceItem]:
    values: Dict[str, float] = {}
    if season is not None:
        values["season"] = season
    if recent is not None:
        values["recent"] = recent
    return [EvidenceItem("projection_components", values)] if values else []


def _build_result(
    *,
    fixture: FixtureRef,
    market: MarketRef,
    projection: Projection,
    decision: Decision,
    provenance: Provenance,
    evidence: Iterable[EvidenceItem] = (),
    context: Optional[Mapping[str, Any]] = None,
) -> MarketResult:
    try:
        from data_platform.confidence_labels import apply_label
        from data_platform.services.decision_audit import complete_market_audit
    except ImportError:
        from Scripts.data_platform.confidence_labels import apply_label
        from Scripts.data_platform.services.decision_audit import complete_market_audit
    # Supported selectors above are full-game pre-match markets. Retain their
    # period explicitly; never retroactively assign it to old stored quotes.
    if decision.quote is not None and decision.quote.period is None:
        decision = replace(decision, quote=replace(decision.quote, period="regulation_time"))
    # A5.3 (D44): under SPIX_CONFIDENCE_LABELS=evidence the label comes from the evidence, with the price age
    # unknown until the Match Read worker confirms the price; otherwise the result is returned as built.
    return apply_label(MarketResult(
        fixture=fixture,
        market=market,
        projection=projection,
        decision=decision,
        provenance=provenance,
        evidence=tuple(evidence),
        context=complete_market_audit(context, decision, provenance),
    ))


def _quote_decision(selector, requested):
    if requested is None:
        return decision_from_selector(selector)
    def matches(option):
        side = str(option.get("team") or option.get("side") or "").lower()
        requested_side = str(requested["outcome"]).lower()
        return (requested_side in {side, str(option.get("side") or "").lower()}
                and option.get("market_key") == requested["market_key"]
                and option.get("bookmaker") == requested["bookmaker"]
                and option.get("point") == requested.get("point")
                and option.get("odds", option.get("best_odds")) == requested["odds"])
    rows = selector.get("all_lines", selector.get("all_sides", []))
    row = next((row for row in rows if matches(row)), None)
    if row is None:
        return _unavailable("Exact requested quote is unavailable or incompatible.")
    return decision_from_selector({
        "best_value": row,
        "bet_recommendation": row if row.get("_eligible") else None,
        "no_bet_reason": "Requested quote does not clear canonical recommendation thresholds.",
    })


def _market_goal_model(event: Mapping[str, Any], home: str, away: str) -> Optional[Dict[str, Any]]:
    """The market's goal model (M1) from this read's prices, for A3.7 stage 4 (D29)."""
    payload = dict(event)
    return market_goal_model.solve(extract_moneyline_odds(payload), extract_total_line_options(payload, "goals"),
                                   extract_spread_line_options(payload), home, away)


GOAL_MODEL_SCOPES = ("goals", "full")       # stage 4: every goal market from M1 (D29); full adds corners (D35)
ANCHORED_SCOPES = ("strict", "goals", "full")


def _goal_model_record(fit: Optional[Dict[str, Any]], record: Optional[Dict[str, Any]] = None,
                       scope: str = "goals") -> Dict[str, Any]:
    base = dict(record or market_anchor_record(scope))
    base["scope"] = scope
    base["goal_model"] = fit
    if fit is None:
        base["goal_model_status"] = "unidentified: the prices cannot identify both teams, Spix's probabilities kept"
    else:
        base["goal_figures"] = market_goal_model.figures(fit)  # the numbers the surfaces publish beside the pick
    return base


def _provenance(event, league, source_date, *, input_snapshot_id=None, generated_at=None, model_version=None,
                sources=("core.projections", "core.line_selection", "core.odds_extraction")) -> Provenance:
    system_version = prediction_system_manifest()["version"]
    return Provenance(
        pipeline_version=CANONICAL_PIPELINE_VERSION,
        input_snapshot_id=input_snapshot_id or _snapshot_id(event, league, source_date),
        generated_at=_generated_at(generated_at),
        # Without a separately versioned model, the deployed code fingerprint
        # identifies what produced the result (fills match_reads.model_version).
        model_version=model_version or system_version,
        as_of=source_date,
        sources=sources,
        system_version=system_version,
    )


PRICED_ONLY_REASON = "Priced from the bookmakers only; Spix has no projection for these markets (D158)."


def _priced_markets_result(event, league, *, fixture_date=None, input_snapshot_id=None, generated_at=None,
                           model_version=None, **_contexts) -> Optional[MarketResult]:
    """The new markets' prices kept with the read as one result (D158): no projection, never a pick. None while
    ``SPIX_NEW_MARKETS`` is off or the event carries no rows. The match's signals for Spix's picks go with them (D181)."""
    try:
        from data_platform import new_markets
        from data_platform.services import pick_signals_store
    except ImportError:
        from Scripts.data_platform import new_markets
        from Scripts.data_platform.services import pick_signals_store
    rows = event.get("extra_markets")
    if not new_markets.enabled() or not rows:
        return None
    fixture = _fixture_ref(event, league)
    source_date = fixture_date or fixture.kickoff
    try:
        signals = pick_signals_store.read(fixture.event_id)
    except Exception:  # a read never fails for its picks' reasons
        signals = None
    return _build_result(
        fixture=fixture,
        market=MarketRef(key="priced_markets", group="priced_markets", unit="price"),
        projection=Projection(value=None, unit="price"),
        decision=Decision(status=DecisionStatus.UNAVAILABLE, reason=PRICED_ONLY_REASON),
        provenance=_provenance(event, league, source_date, input_snapshot_id=input_snapshot_id,
                               generated_at=generated_at, model_version=model_version,
                               sources=("odds_provider.extra_markets",)),
        context={"engine_switches": engine_switches.snapshot(), "priced_rows": deepcopy(list(rows)),
                 **({"pick_signals": signals} if signals else {})},
    )


def _evaluate_market(
    event: Mapping[str, Any],
    league: str,
    market_name: str,
    *,
    fixture_date: Optional[str] = None,
    league_ctx: Any = None,
    knockout_ctx: Any = None,
    lineup_ctx: Any = None,
    ref_mod: Any = None,
    input_snapshot_id: Optional[str] = None,
    generated_at: Optional[str] = None,
    model_version: Optional[str] = None,
    context: Optional[Mapping[str, Any]] = None,
    _shared_quality: Optional[Dict[str, Any]] = None,
    _requested_quote: Optional[Dict[str, Any]] = None,
) -> MarketResult:
    """Evaluate one supported pre-match market for an already-fetched event.

    ``event`` is the normalized odds-provider payload.  Callers that have
    canonical storage should supply their own ``input_snapshot_id``; the local
    hash is a deterministic compatibility fallback during the migration.
    """

    market_name = str(market_name or "").lower().strip()
    if market_name not in SUPPORTED_MARKETS:
        raise ValueError(f"Unsupported canonical market: {market_name!r}")

    fixture = _fixture_ref(event, league)
    source_date = fixture_date or fixture.kickoff
    provenance = _provenance(event, league, source_date, input_snapshot_id=input_snapshot_id,
                             generated_at=generated_at, model_version=model_version)
    try:
        from data_platform.services.decision_audit import run_selector
    except ImportError:
        from Scripts.data_platform.services.decision_audit import run_selector
    result_context = {"fixture_date": source_date} if source_date else {}
    result_context.update(dict(context or {}))
    result_context["market_contract_version"] = "canonical-market-contract.v1"
    result_context["prediction_system"] = deepcopy(prediction_system_manifest())
    result_context["engine_switches"] = engine_switches.snapshot()
    result_context["probability_engine"] = {
        "version": "probability-engine.v2",
        "calibration": "unfitted",
        "confidence_basis": "heuristic_thresholds_with_quality_caps",
        "goal_distribution": "dixon_coles.v2",
        "goal_tail_tolerance": 1e-10,
        "rho": -0.10,
    }
    # The audit record controls public-pick eligibility, so it must be derived
    # from canonical inputs rather than overridden by presentation context.
    result_context["data_quality"] = (
        deepcopy(_shared_quality) if _shared_quality is not None else _input_quality(
            fixture=fixture, event=event, fixture_date=source_date, lineup_ctx=lineup_ctx,
        )
    )
    home, away = fixture.home_team, fixture.away_team

    if market_name in _TOTAL_MARKETS:
        referee_source = None
        if market_name == "goals":
            value, season, recent = statistic("goals", projected_total_goals,
                home, away, league, knockout_ctx=knockout_ctx,
                league_ctx=league_ctx, fixture_date=source_date,
            )
        elif market_name == "corners":
            value, season, recent = statistic("corners", projected_total_corners,
                home, away, league, knockout_ctx=knockout_ctx,
                league_ctx=league_ctx, fixture_date=source_date,
            )
        elif market_name == "cards":
            value, season, recent, referee_source = statistic("cards", _card_statistics,
                home, away, league, knockout_ctx=knockout_ctx, ref_mod=ref_mod,
                lineup_ctx=lineup_ctx, league_ctx=league_ctx, fixture_date=source_date,
            )
            if referee_source is not None:
                result_context["referee_source"] = referee_source
        else:
            value, season, recent = statistic("sot", projected_total_sot,
                home, away, league, knockout_ctx=knockout_ctx,
                league_ctx=league_ctx, fixture_date=source_date,
            )

        combined_variance, variance_details = statistic(f"variance.{market_name}", _total_variance,
            home, away, league, market_name, value, source_date,
        )
        count_probabilities = None
        if market_name == "goals" and value is not None:
            scores, home_mean, away_mean = projected_correct_score_probs(
                home, away, league, league_ctx=league_ctx,
                fixture_date=source_date, knockout_ctx=knockout_ctx,
            )
            if scores:
                count_probabilities = {}
                for (h, a), probability in scores.items():
                    count_probabilities[h + a] = count_probabilities.get(h + a, 0.0) + probability
                value = home_mean + away_mean
                combined_variance = sum((total - value) ** 2 * probability
                                        for total, probability in count_probabilities.items())
                # Preserve the existing conservative confidence cap until fitting.
                variance_details = {**variance_details, "count_distribution": "dixon_coles.v2",
                                    "legacy_variance_source": variance_details.get("source"),
                                    "source": "shared_goal_score_distribution",
                                    "variance": combined_variance,
                                    "distribution_variance_source": "shared_goal_score_distribution"}
            else:
                # Do not silently price goals from a different distribution.
                value = None
        data_quality = result_context.get("data_quality")
        if isinstance(data_quality, dict):
            data_quality["variance"] = variance_details
        projection = Projection(
            value=value, unit=market_name,
            season_component=season, recent_component=recent,
            variance=combined_variance,
            components={"variance_source": variance_details.get("distribution_variance_source", variance_details.get("source")),
                        "distribution_version": "dixon_coles.v2" if market_name == "goals" else "count_totals.v1"},
        )
        decision = _unavailable("Insufficient profile data to project this market.")
        reference_priced = False
        if value is not None:
            scope = market_anchor_scope()
            cards_reference = market_name == "cards" and engine_switches.value("SPIX_CARDS_REFERENCE") == "pinnacle"
            goal_model = market_name == "goals" and scope in GOAL_MODEL_SCOPES
            anchor_kwargs: Dict[str, Any] = {}
            if market_name == "goals" and scope in ANCHORED_SCOPES:
                anchor_kwargs["anchor_points"] = (2.5,)
            if market_name == "corners" and scope == "full":
                anchor_kwargs["anchor_points"] = "all"  # each corner line at its own market consensus (D35)
            if cards_reference:  # A5.4 (D58, D61): each cards line at Pinnacle's own fair price
                anchor_kwargs.update(anchor_points="all", anchor_books=("Pinnacle",))
            fit = _market_goal_model(event, home, away) if goal_model else None
            if fit is not None:
                anchor_kwargs["market_count_probabilities"] = market_goal_model.total_probabilities(fit)
            selector_result = run_selector(result_context, select_best_total_recommendation, 
                extract_total_line_options(dict(event), market_name), value, combined_variance,
                count_probabilities=count_probabilities, **anchor_kwargs,
            )
            if goal_model:
                result_context["market_anchor"] = _goal_model_record(fit, selector_result.get("market_anchor"), scope)
            elif selector_result.get("market_anchor"):
                result_context["market_anchor"] = {**selector_result["market_anchor"], "scope": scope}
                if cards_reference:
                    result_context["market_anchor"]["reference"] = "pinnacle"
            pick = selector_result.get("bet_recommendation") or {}
            reference_priced = cards_reference and pick.get("_probability_source") == "market_consensus"
            decision = _with_confidence(_quote_decision(selector_result, _requested_quote), market_name)
        decision = _apply_quality_guardrails(
            decision,
            result_context,
            market_name,
            variance_source=variance_details.get("legacy_variance_source", variance_details.get("source")),
            referee_source=referee_source,
            market_priced=reference_priced,
        )
        decision = apply_release_policy(decision, result_context)
        return _build_result(
            fixture=fixture,
            market=MarketRef(key="totals", group=market_name, unit=market_name),
            projection=projection,
            decision=decision,
            provenance=provenance,
            evidence=_components_evidence(season, recent),
            context=result_context,
        )

    if market_name == "btts":
        p_yes, home_goals, away_goals, _, _ = statistic("btts", projected_btts_prob,
            home, away, league, league_ctx=league_ctx, fixture_date=source_date, knockout_ctx=knockout_ctx,
        )
        projection = Projection(
            value=p_yes, unit="probability",
            components={"yes_probability": p_yes, "home_goals": home_goals, "away_goals": away_goals},
        )
        decision = _unavailable("Insufficient profile data to project BTTS.")
        if p_yes is not None:
            scope = market_anchor_scope()
            fit = _market_goal_model(event, home, away) if scope in GOAL_MODEL_SCOPES else None
            if fit is not None:
                selector_result = run_selector(result_context, select_best_btts_recommendation, extract_btts_odds(dict(event)),
                                               market_goal_model.btts_probability(fit), spix_p_yes=p_yes)
            else:
                selector_result = run_selector(result_context, select_best_btts_recommendation, extract_btts_odds(dict(event)), p_yes)
            if scope in GOAL_MODEL_SCOPES:
                result_context["market_anchor"] = _goal_model_record(fit, scope=scope)
            decision = _with_confidence(_quote_decision(selector_result, _requested_quote), "goals")
            if decision.quote is not None:
                decision = replace(decision, quote=replace(
                    decision.quote, side=decision.quote.side.lower()
                ))
        decision = _apply_quality_guardrails(decision, result_context, "btts")
        decision = apply_release_policy(decision, result_context)
        return _build_result(
            fixture=fixture,
            market=MarketRef(key="btts", group="btts", unit="probability"),
            projection=projection,
            decision=decision,
            provenance=provenance,
            evidence=(EvidenceItem("btts_goal_split", {"home_goals": home_goals, "away_goals": away_goals}),),
            context=result_context,
        )

    if market_name == "moneyline":
        p_home, p_draw, p_away, home_goals, away_goals = statistic("moneyline", projected_moneyline_probs,
            home, away, league, league_ctx=league_ctx, fixture_date=source_date, knockout_ctx=knockout_ctx,
        )
        projection = Projection(
            value=p_home, unit="probability",
            components={
                "home_probability": p_home,
                "draw_probability": p_draw,
                "away_probability": p_away,
                "home_goals": home_goals,
                "away_goals": away_goals,
            },
        )
        decision = _unavailable("Insufficient profile data to project moneyline.")
        if None not in (p_home, p_draw, p_away):
            options = extract_moneyline_odds(dict(event))
            if not options:
                decision = _unavailable("No market prices are available for this moneyline fixture.")
            else:
                anchored = market_anchor_scope() in ANCHORED_SCOPES
                selector_result = run_selector(result_context, choose_best_moneyline_side, p_home, p_draw, p_away, options, home, away,
                                               **({"anchor": True} if anchored else {}))
                if selector_result.get("market_anchor"):
                    result_context["market_anchor"] = {**selector_result["market_anchor"], "scope": market_anchor_scope()}
                decision = _with_confidence(_quote_decision(selector_result, _requested_quote), "goals")
        decision = _apply_quality_guardrails(decision, result_context, "moneyline")
        decision = apply_release_policy(decision, result_context)
        return _build_result(
            fixture=fixture,
            market=MarketRef(key="moneyline", group="moneyline", unit="probability"),
            projection=projection,
            decision=decision,
            provenance=provenance,
            evidence=(EvidenceItem("moneyline_probabilities", projection.components),),
            context=result_context,
        )

    projected_diff, season_diff, recent_diff = statistic("spreads", projected_goal_difference,
        home, away, league, league_ctx=league_ctx, fixture_date=source_date, knockout_ctx=knockout_ctx,
    )
    projection = Projection(
        value=projected_diff, unit="goals",
        season_component=season_diff, recent_component=recent_diff,
    )
    decision = _unavailable("Insufficient profile data to project the goal difference.")
    if projected_diff is not None:
        scope = market_anchor_scope()
        fit = _market_goal_model(event, home, away) if scope in GOAL_MODEL_SCOPES else None
        market_kwargs = ({"market_score_probs": market_goal_model.score_probabilities(fit),
                          "market_diff": fit["home"] - fit["away"]} if fit is not None else {})
        selector_result = run_selector(result_context, select_best_spread_recommendation, 
            extract_spread_line_options(dict(event)), projected_diff, home,
            away_team=away, league=league, fixture_date=source_date,
            league_ctx=league_ctx, knockout_ctx=knockout_ctx, **market_kwargs,
        )
        if scope in GOAL_MODEL_SCOPES:
            result_context["market_anchor"] = _goal_model_record(fit, scope=scope)
        decision = _with_confidence(_quote_decision(selector_result, _requested_quote), "goals")
    decision = _apply_quality_guardrails(decision, result_context, "spreads")
    decision = apply_release_policy(decision, result_context)
    return _build_result(
        fixture=fixture,
        market=MarketRef(key="spreads", group="spreads", unit="goals"),
        projection=projection,
        decision=decision,
        provenance=provenance,
        evidence=_components_evidence(season_diff, recent_diff),
        context=result_context,
    )


@profile_cache_boundary
def evaluate_market(
    event: Mapping[str, Any], league: str, market_name: str, *,
    fixture_date: Optional[str] = None, league_ctx: Any = None, knockout_ctx: Any = None,
    lineup_ctx: Any = None, ref_mod: Any = None, input_snapshot_id: Optional[str] = None,
    generated_at: Optional[str] = None, model_version: Optional[str] = None,
    context: Optional[Mapping[str, Any]] = None,
) -> MarketResult:
    """Evaluate one market, deriving quality evidence from its own inputs."""
    return timed_call(f"market.{market_name}", _evaluate_market, event, league, market_name,
                      fixture_date=fixture_date, league_ctx=league_ctx, knockout_ctx=knockout_ctx,
                      lineup_ctx=lineup_ctx, ref_mod=ref_mod, input_snapshot_id=input_snapshot_id,
                      generated_at=generated_at, model_version=model_version, context=context)


def _card_statistics(*args, **kwargs):
    value, season, recent, referee = projected_total_cards(*args, **kwargs)
    source = str(getattr(referee, "source", "unavailable")) if referee is not None else None
    return value, season, recent, source


@profile_cache_boundary
def evaluate_event(
    event: Mapping[str, Any],
    league: str,
    markets: Iterable[str] = SUPPORTED_MARKETS,
    **kwargs: Any,
) -> List[MarketResult]:
    """Evaluate requested canonical markets for one event in stable input order."""

    market_names = tuple(str(name or "").lower().strip() for name in markets)
    for name in market_names:
        if name not in SUPPORTED_MARKETS:
            raise ValueError(f"Unsupported canonical market: {name!r}")
    if not market_names:
        return []
    reuse = kwargs.pop("reuse_statistics", False)
    # Statistical functions consume fixture identity/date and model contexts,
    # never prices. Keep all caller contexts in the key, excluding only fresh
    # output provenance. Odds quality and every selector are always rebuilt.
    identity = (_fixture_ref(event, league), market_names,
                {key: value for key, value in kwargs.items() if key not in {"generated_at", "input_snapshot_id"}})
    with statistical_reuse(identity, enabled=reuse):
        results = _evaluate_event_uncached(event, league, market_names, **kwargs)
        if any(result.projection.value is None for result in results):
            invalidate_statistical_cache()
    # After the cache check: the priced-only result has no projection by design and must not clear the cache.
    priced = _priced_markets_result(event, league, **kwargs)
    return results + [priced] if priced is not None else results


def _evaluate_event_uncached(event, league, market_names, **kwargs):
    fixture = _fixture_ref(event, league)
    quality = _input_quality(
        fixture=fixture, event=event,
        fixture_date=kwargs.get("fixture_date") or fixture.kickoff,
        lineup_ctx=kwargs.get("lineup_ctx"),
    )
    # Each market gets an independent copy: variance and release guardrails
    # mutate their market's audit and must never contaminate another result.
    return [timed_call(f"market.{name}", _evaluate_market, event, league, name,
                       _shared_quality=quality, **kwargs) for name in market_names]


@profile_cache_boundary
def evaluate_market_quote(event, league, market_name, quote, **contexts):
    """Assess an existing quote using canonical probabilities and all release gates.

    Keep its opposing quotes for vig removal. Never synthesize a missing slate.
    """
    filtered = deepcopy(dict(event))
    filtered["bookmakers"] = [
        {**book, "markets": [market for market in book.get("markets", [])
                              if market.get("key") == quote["market_key"]]}
        for book in event.get("bookmakers", []) if book.get("title") == quote["bookmaker"]
    ]
    return _evaluate_market(filtered, league, market_name, _requested_quote=quote, **contexts)
