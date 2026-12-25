"""Shared, read-only card shape for website and Discord Match Reads.

The database record is intentionally rich and archival.  Delivery surfaces
need a small common view of it so neither is tempted to parse legacy text or
re-run a model independently.  This module does not decide access, layout,
release timing, or whether alternatives are shown; those remain product-layer
choices.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence


MATCH_READ_CARD_SCHEMA_VERSION = "match-read-card.v2"


class MatchReadCardError(ValueError):
    """Raised when an incomplete persisted Match Read is adapted for a card."""


def build_match_read_card(read: Mapping[str, Any], *, priced_check=None) -> Dict[str, Any]:
    """Project one persisted Match Read into the common delivery contract.

    The result intentionally preserves the fact that individual selections
    are not a same-game package.  ``packages`` only carries a real quote from
    the persisted record; it never derives a combined price/probability.
    ``priced_check(card fixture)`` gives Most likely its Priced like this check
    on a read that recorded ``SPIX_MOST_LIKELY_PRICED=on`` (D162).
    """
    source = dict(read or {})
    fixture = _mapping(source.get("fixture"), "fixture")
    script = _mapping_or_empty(source.get("game_script"))
    status = _required_text(source.get("status"), "status")
    timing = _mapping_or_empty(script.get("publication_timing"))
    selections = source.get("selections")
    if not isinstance(selections, Sequence) or isinstance(selections, (str, bytes)):
        raise MatchReadCardError("selections must be a sequence.")
    packages = source.get("packages")
    if not isinstance(packages, Sequence) or isinstance(packages, (str, bytes)):
        raise MatchReadCardError("packages must be a sequence.")

    card_fixture = {
        "event_id": _required_text(fixture.get("event_id"), "fixture.event_id"),
        "league": _required_text(fixture.get("league"), "fixture.league"),
        "home_team": _required_text(fixture.get("home_team"), "fixture.home_team"),
        "away_team": _required_text(fixture.get("away_team"), "fixture.away_team"),
        "kickoff": fixture.get("kickoff"),
    }
    return {
        "schema_version": MATCH_READ_CARD_SCHEMA_VERSION,
        "id": _required_int(source.get("id"), "id"),
        "fixture": card_fixture,
        "stage": _required_text(source.get("stage"), "stage"),
        "version": _required_int(source.get("version"), "version"),
        "status": status,
        "thesis": _required_text(source.get("thesis"), "thesis"),
        # The briefing is authored and persisted before delivery.  Neither
        # website nor Discord should call a model or infer this copy at view
        # time.  Older records remain readable with an empty briefing.
        "briefing": _briefing_card(script.get("briefing")),
        # The model's own figures, read from the persisted canonical results,
        # so surfaces can chart them without parsing the briefing prose.
        "metrics": _metrics_card(_mapping_or_empty(source.get("data")).get("canonical_results")),
        # The market's fair price per main line and Spix's own take (D36): what each bet is worth, no bookmaker named.
        "fair_prices": _fair_prices_card(_mapping_or_empty(source.get("data")).get("canonical_results")),
        # What Spix would take in each market, Most likely and Value (D52, D53); only behind the display switch.
        "recommendations": _recommendations_card(source, selections, card_fixture, priced_check),
        "visuals": _visuals_card(script.get("visuals")),
        "timing": {
            "is_preliminary": _optional_text(timing.get("state")) == "preliminary",
        },
        "game_script": {
            "tags": _string_list(script.get("tags")),
            "selection_relationship": _optional_text(script.get("selection_relationship")),
            # This is data for a product layer to opt into; it is not an
            # instruction to show each candidate as an official tracked bet.
            "alternative_candidates": _mapping_list(script.get("alternative_candidates")),
        },
        "selections": [_selection_card(item) for item in selections],
        "packages": [_package_card(item) for item in packages],
        "provenance": _mapping_or_empty(source.get("provenance")),
        "created_at": source.get("created_at"),
    }


def _selection_card(value: Any) -> Dict[str, Any]:
    selection = _mapping(value, "selection")
    data = _mapping_or_empty(selection.get("data"))
    decision = _mapping_or_empty(data.get("decision"))
    evidence = data.get("evidence")
    from .decision_communication import build_decision_explanation, stored_probability_source
    explanation = build_decision_explanation(data) if decision.get("quote") and decision.get("status") == "recommended" else None
    return {
        "recommendation_id": explanation["recommendation_id"] if explanation else None,
        "explanation": explanation,
        "position": _required_int(selection.get("position"), "selection.position"),
        "role": _required_text(selection.get("role"), "selection.role"),
        "market": _mapping(selection.get("market"), "selection.market"),
        "pick": _required_text(selection.get("pick"), "selection.pick"),
        "odds": _number(selection.get("quote_odds")),
        "bookmaker": _optional_text(selection.get("bookmaker")),
        "model_probability": _number(selection.get("model_probability")),
        "probability_source": stored_probability_source(data),  # "market" under the market anchor
        "probability_basis": _optional_text(decision.get("probability_basis")),
        "probability_version": _optional_text(decision.get("probability_version")),
        "settlement_profile": decision.get("settlement_profile"),
        "value_edge": _number(selection.get("value_edge")),
        "confidence": _optional_text(decision.get("confidence")),
        "published_recommendation_id": selection.get("published_recommendation_id"),
        "evidence": _mapping_list(evidence),
    }


def _package_card(value: Any) -> Dict[str, Any]:
    package = _mapping(value, "package")
    return {
        "position": _required_int(package.get("position"), "package.position"),
        "kind": _required_text(package.get("kind"), "package.kind"),
        "status": _required_text(package.get("status"), "package.status"),
        "label": _required_text(package.get("label"), "package.label"),
        "rationale": _optional_text(package.get("rationale")),
        "quoted_odds": _number(package.get("quoted_odds")),
        "bookmaker": _optional_text(package.get("bookmaker")),
        # The persistence contract intentionally leaves these null until a
        # correlation-aware model exists; do not add derived values here.
        "joint_model_probability": None,
        "expected_value": None,
        "selection_positions": list(package.get("selection_positions") or []),
    }


def _mapping(value: Any, field: str) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise MatchReadCardError(f"{field} must be an object.")
    return dict(value)


def _mapping_or_empty(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _mapping_list(value: Any) -> list[Dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [str(item) for item in value if str(item).strip()]


def _briefing_card(value: Any) -> Dict[str, Any]:
    briefing = _mapping_or_empty(value)
    bullets = _string_list(briefing.get("bullets"))[:3]
    return {
        "summary": _optional_text(briefing.get("summary")),
        "bullets": bullets,
        "source": _optional_text(briefing.get("source")),
        "model": _optional_text(briefing.get("model")),
    }


def _metrics_card(canonical_results: Any) -> Dict[str, Any]:
    """Project the fixture figures a card can display; absent stays null."""
    from .match_read_metrics import match_metrics

    results = canonical_results if isinstance(canonical_results, Sequence) and not isinstance(canonical_results, (str, bytes)) else []
    metrics = match_metrics([item for item in results if isinstance(item, Mapping)])
    goals = _mapping_or_empty(metrics.get("goals"))
    team_goals = _mapping_or_empty(metrics.get("team_goals"))
    result = _mapping_or_empty(metrics.get("result_probabilities"))
    probabilities = {key: _number(result.get(key)) for key in ("home", "draw", "away")}
    return {
        "projected_total_goals": _number(goals.get("projected")),
        "team_goals": {
            "home": _number(team_goals.get("home")),
            "away": _number(team_goals.get("away")),
        },
        # A partial home/draw/away split cannot be drawn honestly, so it is
        # delivered only when all three probabilities exist.
        "result_probabilities": probabilities if all(value is not None for value in probabilities.values()) else None,
    }


def _fair_prices_card(canonical_results: Any) -> Dict[str, Any]:
    from ..fair_prices import fair_card

    results = canonical_results if isinstance(canonical_results, Sequence) and not isinstance(canonical_results, (str, bytes)) else []
    return fair_card([item for item in results if isinstance(item, Mapping)])


def _recommendations_card(source: Mapping[str, Any], selections: Sequence[Any], fixture: Mapping[str, Any] | None = None,
                          priced_check=None) -> Dict[str, Any] | None:
    from .. import recommendations

    if not recommendations.enabled():
        return None
    results = _mapping_or_empty(source.get("data")).get("canonical_results")
    results = results if isinstance(results, Sequence) and not isinstance(results, (str, bytes)) else []
    keep = priced_check(dict(fixture or {})) if priced_check and recommendations.priced(results) else None
    return recommendations.block(results, selections=[item for item in selections if isinstance(item, Mapping)],
                                 metrics=_metrics_card(results),
                                 prices_as_of=_mapping_or_empty(source.get("provenance")).get("evaluated_at"),
                                 keep=keep)


def _visuals_card(value: Any) -> Dict[str, str | None]:
    visuals = _mapping_or_empty(value)
    return {
        "home_team_logo": _safe_image_url(visuals.get("home_team_logo")),
        "away_team_logo": _safe_image_url(visuals.get("away_team_logo")),
        "league_logo": _safe_image_url(visuals.get("league_logo")),
    }


def _safe_image_url(value: Any) -> str | None:
    url = _optional_text(value)
    return url if url and url.lower().startswith(("https://", "http://")) else None


def _required_text(value: Any, field: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise MatchReadCardError(f"{field} is required.")
    return text


def _optional_text(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _required_int(value: Any, field: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise MatchReadCardError(f"{field} must be an integer.") from exc


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
