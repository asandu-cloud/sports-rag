"""
FastAPI backend server — imports from refactored core/ modules.

Serves structured JSON predictions to the frontend.
Run: python api.py   (starts uvicorn on 0.0.0.0:8000)
"""

from __future__ import annotations

import sys
import os
import time
import logging
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Path setup -- add rag_ingest to sys.path so we can import the engine
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_RAG_INGEST = os.path.join(_PROJECT_ROOT, "Scripts", "rag_ingest")
if _RAG_INGEST not in sys.path:
    sys.path.insert(0, _RAG_INGEST)

from Scripts.ops.staging_guard import enforce as _staging_guard

_staging_guard()  # D149: a staging site that isn't sealed off from production stops here; production is untouched

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Engine imports — from refactored core/ modules (no monolith dependency)
# ---------------------------------------------------------------------------
from core.weights import DEFAULT_MARKETS, LEAGUE_TO_ODDS_SPORT
from core.events import fetch_events, fetch_events_multi, filter_events_by_exact_date
from core.team_resolution import get_team_profile_meta
from core.projections import (
    projected_total_goals, projected_total_corners, projected_total_cards,
    projected_total_sot, projected_btts_prob, projected_moneyline_probs,
    projected_correct_score_probs, projected_goal_difference,
)
from core.odds_extraction import (
    extract_total_line_options, extract_btts_odds, extract_moneyline_odds,
    extract_spread_line_options, market_group_from_key,
)
from core.line_selection import (
    choose_best_total_line, choose_best_spread_line, choose_best_btts_side,
    choose_best_moneyline_side, confidence_from_edge,
    _best_model_only_line, _best_model_only_spread,
)
from core.market_result import probability_source, published_projection, published_result_probabilities
from core.market_service import SUPPORTED_MARKETS, evaluate_event
from Scripts.data_platform.services.communication_release import communication_release_manifest
from core.parlay import build_candidates, kb_leg_quality, CandidateLeg, enrich_events_for_groups

from prob_models import over_prob, implied_prob, value_edge

try:
    from player_projections import projected_player_stat, recommend_player_prop
    _HAS_PLAYER_PROJECTIONS = True
except ImportError:
    _HAS_PLAYER_PROJECTIONS = False

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("web_api")

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Betting RAG API",
    description="Football betting prediction API powered by the RAG scoring engine",
    version="1.0.0",
)

_ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

# Responses are gzipped when the browser asks (D127): a Saturday's boards are about 1.4 MB of JSON and pack to an
# eighth of that. Under 1 KB is sent as it is, and the live event stream is never packed, so no event is held back.
app.add_middleware(GZipMiddleware, minimum_size=1024)

# The preview password (D147) sits outside everything else, so nothing answers before it. Off unless
# SPIX_PREVIEW_PASSWORD is set; it also adds the security headers to every answer.
try:
    from .preview_gate import PreviewGate
except ImportError:
    from preview_gate import PreviewGate
app.add_middleware(PreviewGate)

# ---------------------------------------------------------------------------
# Mount auth, webhooks, and checkout routers
# ---------------------------------------------------------------------------
try:
    try:
        from .auth import router as auth_router
        from .stripe_webhooks import webhook_router, checkout_router
        from .users import init_db as init_user_db
    except ImportError:
        # ``python api.py`` remains supported for the legacy local workflow.
        from auth import router as auth_router
        from stripe_webhooks import webhook_router, checkout_router
        from users import init_db as init_user_db
    app.include_router(auth_router)
    app.include_router(webhook_router)
    app.include_router(checkout_router)
    # Initialize user tables on startup
    init_user_db()
    log.info("Auth, webhooks, and checkout routers mounted")
except ImportError as exc:
    log.warning("Subscription system not available (missing module): %s", exc)
except Exception as exc:
    log.warning("Subscription system failed to initialize: %s", exc)

# ---------------------------------------------------------------------------
# V2: mount the live-match router so /api/live/* is served by this process
# alongside /api/fixtures, /api/parlay, etc. The same router is re-exported
# from Scripts/live/live_api.py so a standalone live process still works.
# ---------------------------------------------------------------------------
try:
    import sys as _sys
    from pathlib import Path as _Path
    _scripts_dir = _Path(__file__).resolve().parents[1]
    if str(_scripts_dir) not in _sys.path:
        _sys.path.insert(0, str(_scripts_dir))
    from web_app.routers.live import router as live_router
    app.include_router(live_router)
    log.info("Live router mounted at /api/live/*")
except Exception as _live_exc:
    log.warning("Live router not mounted: %s", _live_exc)

# V3: platform health endpoint
try:
    from web_app.routers.health import router as health_router
    app.include_router(health_router)
    log.info("Health router mounted at /api/health/*")
except Exception as _health_exc:
    log.warning("Health router not mounted: %s", _health_exc)

# Persisted fixture-level Match Reads are intentionally served separately from
# the legacy live-calculation routes below.  A page request only reads the
# immutable platform cards; it never evaluates a market, publishes a pick, or
# creates a new Match Read.
try:
    from web_app.routers.match_reads import router as match_reads_router
    app.include_router(match_reads_router)
    log.info("Match Read router mounted at /api/match-reads/*")
except Exception as _match_reads_exc:
    log.warning("Match Read router not mounted: %s", _match_reads_exc)

try:
    from web_app.routers.research import router as research_router
    app.include_router(research_router)
    log.info("Research router mounted at /api/research/*")
except Exception as _research_exc:
    log.warning("Research router not mounted: %s", _research_exc)

# The Research Assistant (D94) answers only while SPIX_STATS_QUESTIONS is on; off, its status says so and the rest is
# a 404. It reads the stats file and its own question log, never platform.db.
try:
    from web_app.routers.research_assistant import router as research_assistant_router
    app.include_router(research_assistant_router)
    log.info("Research Assistant router mounted at /api/research-assistant/*")
except Exception as _research_assistant_exc:
    log.warning("Research Assistant router not mounted: %s", _research_assistant_exc)

# The bet tracker (D143) answers only while SPIX_BET_TRACKER is on; off, every route is a 404. It keeps bets in its own
# file and reads the stored schedule only inside read_gate().
try:
    from web_app.routers.bets import router as bets_router
    app.include_router(bets_router)
    log.info("Bet tracker router mounted at /api/bets/*")
except Exception as _bets_exc:
    log.warning("Bet tracker router not mounted: %s", _bets_exc)

# Linking Telegram to an account for the SpixTracker bot (D143 phase 3) answers only while SPIX_TELEGRAM_BOT is on.
try:
    from web_app.routers.telegram import router as telegram_router
    app.include_router(telegram_router)
    log.info("Telegram link router mounted at /api/telegram/*")
except Exception as _telegram_exc:
    log.warning("Telegram link router not mounted: %s", _telegram_exc)

# The Fixtures tab (D144) always answers (D153; SPIX_FIXTURES_TAB pauses only the live job). It reads the stored
# schedule inside read_gate(), the odds archive read-only, and the live poller's own file.
try:
    from web_app.routers.fixtures_tab import router as fixtures_tab_router
    app.include_router(fixtures_tab_router)
    log.info("Fixtures tab router mounted at /api/fixtures-tab/*")
except Exception as _fixtures_tab_exc:
    log.warning("Fixtures tab router not mounted: %s", _fixtures_tab_exc)

# The mixed parlays (D171) read their own file and the odds archive read-only, and names inside read_gate().
try:
    from web_app.routers.parlays import router as parlays_router
    app.include_router(parlays_router)
    log.info("Parlays router mounted at /api/parlays")
except Exception as _parlays_exc:
    log.warning("Parlays router not mounted: %s", _parlays_exc)

# The home page's wins reel (D99) reads only the file the daily refresh writes, never platform.db.
try:
    from web_app.routers.home import router as home_router
    app.include_router(home_router)
    log.info("Home router mounted at /api/home/*")
except Exception as _home_exc:
    log.warning("Home router not mounted: %s", _home_exc)

# The public track-record endpoints use the immutable publication cohort by
# default.  Mount them in the main website process rather than leaving the
# standalone module disconnected from the product API.
try:
    try:
        from .track_record_api import router as track_record_router
    except ImportError:
        from track_record_api import router as track_record_router
    app.include_router(track_record_router)
    log.info("Official track-record router mounted at /api/track-record")
except Exception as _track_record_exc:
    log.warning("Track-record router not mounted: %s", _track_record_exc)

# ---------------------------------------------------------------------------
# Simple TTL cache for fixture fetches (5 min)
# ---------------------------------------------------------------------------
_CACHE_TTL = 300  # seconds
_events_cache: Dict[Tuple[str, str], Tuple[float, List[Dict], List[str]]] = {}


def _cached_fetch_events(league: str, target_date: date) -> Tuple[List[Dict], List[str]]:
    """Fetch a league's events for one date with a 5-minute TTL cache."""
    now = time.time()
    cache_key = (league, target_date.isoformat())
    cached = _events_cache.get(cache_key)
    if cached and (now - cached[0]) < _CACHE_TTL:
        return cached[1], cached[2]
    events, notes = fetch_events(league, set(DEFAULT_MARKETS), target_date=target_date)
    # Enrich with corners, cards, sot, btts markets
    events, enrich_notes = enrich_events_for_groups(
        events, league, {"corners", "cards", "sot", "btts"}
    )
    notes.extend(enrich_notes)
    _events_cache[cache_key] = (now, events, notes)
    return events, notes


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class TotalsPrediction(BaseModel):
    projected_total: Optional[float] = None
    projection_source: Optional[str] = None  # "market" for M1's expected goals (stage 4), else "model"
    recommended_side: Optional[str] = None
    recommended_line: Optional[float] = None
    model_prob: Optional[float] = None
    probability_source: Optional[str] = None  # "market" when the decision priced on the market's numbers
    odds: Optional[float] = None
    bookmaker: Optional[str] = None
    value_edge: Optional[float] = None
    confidence: Optional[str] = None
    status: Optional[str] = None
    reason: Optional[str] = None


class BttsPrediction(BaseModel):
    probability: Optional[float] = None
    probability_source: Optional[str] = None  # "market" for M1's BTTS yes (stage 4), else "model"
    recommended_side: Optional[str] = None
    odds: Optional[float] = None
    bookmaker: Optional[str] = None
    value_edge: Optional[float] = None
    confidence: Optional[str] = None
    status: Optional[str] = None
    reason: Optional[str] = None


class MoneylinePrediction(BaseModel):
    home_prob: Optional[float] = None
    draw_prob: Optional[float] = None
    away_prob: Optional[float] = None
    probability_source: Optional[str] = None  # "market" under the market anchor (stage 3), else "model"
    recommended: Optional[str] = None
    odds: Optional[float] = None
    bookmaker: Optional[str] = None
    value_edge: Optional[float] = None
    confidence: Optional[str] = None
    status: Optional[str] = None
    reason: Optional[str] = None


class SpreadPrediction(BaseModel):
    projected_diff: Optional[float] = None
    projection_source: Optional[str] = None  # "market" for M1's goal difference (stage 4), else "model"
    recommended_team: Optional[str] = None
    recommended_line: Optional[float] = None
    model_prob: Optional[float] = None
    probability_source: Optional[str] = None  # "market" when the decision priced on the market's numbers
    odds: Optional[float] = None
    bookmaker: Optional[str] = None
    value_edge: Optional[float] = None
    confidence: Optional[str] = None
    status: Optional[str] = None
    reason: Optional[str] = None


class BestBet(BaseModel):
    market: Optional[str] = None
    pick: Optional[str] = None
    odds: Optional[float] = None
    confidence: Optional[str] = None
    edge: Optional[float] = None
    reason: Optional[str] = None


class FixturePrediction(BaseModel):
    event_id: str
    home_team: str
    away_team: str
    kickoff: Optional[str] = None
    goals: Optional[TotalsPrediction] = None
    corners: Optional[TotalsPrediction] = None
    cards: Optional[TotalsPrediction] = None
    sot: Optional[TotalsPrediction] = None
    btts: Optional[BttsPrediction] = None
    moneyline: Optional[MoneylinePrediction] = None
    spreads: Optional[SpreadPrediction] = None
    best_bet: Optional[BestBet] = None
    # Additive raw contract for new clients; legacy fields above remain stable.
    market_results: List[Dict[str, Any]] = []


class FixturesResponse(BaseModel):
    league: str
    date: str
    fixtures: List[FixturePrediction]
    notes: List[str] = []


class BestBetEntry(BaseModel):
    league: str
    event_id: str
    home_team: str
    away_team: str
    kickoff: Optional[str] = None
    market: str
    pick: str
    odds: Optional[float] = None
    model_prob: Optional[float] = None
    value_edge: Optional[float] = None
    confidence: str
    reason: str


class BestBetsResponse(BaseModel):
    date: str
    picks: List[BestBetEntry]


class ParlayLeg(BaseModel):
    event_id: str
    market: str
    side: str
    line: Optional[float] = None
    odds: float


class ParlayRequest(BaseModel):
    legs: List[ParlayLeg]


class ParlayLegAnalysis(BaseModel):
    market: str
    pick: str
    confidence: Optional[str] = None
    edge: Optional[float] = None
    model_prob: Optional[float] = None


class ParlayResponse(BaseModel):
    combined_odds: float
    quality_score: float
    quality_label: str
    legs_analysis: List[ParlayLegAnalysis]
    warnings: List[str] = []


class LeagueInfo(BaseModel):
    code: str
    name: str
    odds_sport_key: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_LEAGUE_NAMES = {
    "EPL": "English Premier League",
    "LaLiga": "La Liga",
    "SerieA": "Serie A",
    "Bundesliga": "Bundesliga",
    "Ligue1": "Ligue 1",
    "Championship": "Championship",
    "SuperLig": "Süper Lig",
    "Eredivisie": "Eredivisie",
    "PrimeiraLiga": "Primeira Liga",
    "BelgianProLeague": "Jupiler Pro League",
    "UCL": "UEFA Champions League",
    "UEL": "UEFA Europa League",
    "UECL": "UEFA Europa Conference League",
}

# The legacy endpoint remains a public, capped top-five surface.  New
# domestic competitions become visible through reviewed Match Reads only,
# rather than being silently inserted into a cross-league shortlist while
# they are still in shadow validation.
LEGACY_PUBLIC_DOMESTIC_LEAGUES = ("EPL", "LaLiga", "SerieA", "Bundesliga", "Ligue1")


def _safe(val: Any) -> Optional[float]:
    """Round a float to 4 decimal places, or return None."""
    if val is None:
        return None
    try:
        return round(float(val), 4)
    except (TypeError, ValueError):
        return None


def _build_totals_prediction(
    home: str, away: str, league: str, event: Dict, stat_group: str
) -> Optional[TotalsPrediction]:
    """Build a TotalsPrediction for a given stat group (goals, corners, cards, sot)."""
    try:
        if stat_group == "goals":
            result = projected_total_goals(home, away, league)
            blended, season, recent = result
        elif stat_group == "corners":
            result = projected_total_corners(home, away, league)
            blended, season, recent = result
        elif stat_group == "cards":
            result = projected_total_cards(home, away, league)
            blended, season, recent = result[:3]  # 4th is ref_mod
        elif stat_group == "sot":
            result = projected_total_sot(home, away, league)
            blended, season, recent = result
        else:
            return None

        if blended is None:
            return TotalsPrediction(projected_total=None)

        # Extract line options from event odds
        options = extract_total_line_options(event, stat_group)
        best = choose_best_total_line(options, blended) if options else None

        if best:
            model_prob = _safe(best.get("_model_prob"))
            val_edge = _safe(best.get("_value_edge"))
            edge_abs = abs(val_edge) if val_edge is not None else abs(blended - (best.get("point") or blended))
            conf = confidence_from_edge(
                edge_abs,
                stat_group=stat_group,
                model_prob=model_prob,
                value_edge_pct=val_edge,
            )
            return TotalsPrediction(
                projected_total=_safe(blended),
                recommended_side=best.get("side", "").capitalize(),
                recommended_line=_safe(best.get("point")),
                model_prob=model_prob,
                odds=_safe(best.get("odds")),
                bookmaker=best.get("bookmaker"),
                value_edge=val_edge,
                confidence=conf,
            )
        else:
            # Model-only fallback
            side, line, prob = _best_model_only_line(blended)
            edge_abs = abs(blended - line)
            conf = confidence_from_edge(
                edge_abs,
                stat_group=stat_group,
                model_prob=prob,
                value_edge_pct=None,
            )
            return TotalsPrediction(
                projected_total=_safe(blended),
                recommended_side=side,
                recommended_line=line,
                model_prob=_safe(prob),
                odds=None,
                bookmaker=None,
                value_edge=None,
                confidence=conf,
            )
    except Exception as exc:
        log.warning("Totals prediction failed for %s vs %s (%s): %s", home, away, stat_group, exc)
        return None


def _build_btts_prediction(
    home: str, away: str, league: str, event: Dict
) -> Optional[BttsPrediction]:
    """Build a BttsPrediction for a fixture."""
    try:
        result = projected_btts_prob(home, away, league)
        p_btts, h_proj, a_proj, h_season, a_season = result
        if p_btts is None:
            return BttsPrediction()

        options = extract_btts_odds(event)
        best = choose_best_btts_side(options, p_btts) if options else None

        if best:
            val_edge = _safe(best.get("_value_edge"))
            model_prob = _safe(best.get("_model_prob"))
            edge_abs = abs(val_edge) if val_edge is not None else 0.0
            conf = confidence_from_edge(
                edge_abs,
                stat_group="btts",
                model_prob=model_prob,
                value_edge_pct=val_edge,
            )
            return BttsPrediction(
                probability=_safe(p_btts),
                recommended_side=str(best.get("side", "")).capitalize(),
                odds=_safe(best.get("odds")),
                bookmaker=best.get("bookmaker"),
                value_edge=val_edge,
                confidence=conf,
            )
        else:
            side = "Yes" if p_btts >= 0.5 else "No"
            conf = confidence_from_edge(
                abs(p_btts - 0.5),
                stat_group="btts",
                model_prob=p_btts if side == "Yes" else 1.0 - p_btts,
                value_edge_pct=None,
            )
            return BttsPrediction(
                probability=_safe(p_btts),
                recommended_side=side,
                odds=None,
                bookmaker=None,
                value_edge=None,
                confidence=conf,
            )
    except Exception as exc:
        log.warning("BTTS prediction failed for %s vs %s: %s", home, away, exc)
        return None


def _build_moneyline_prediction(
    home: str, away: str, league: str, event: Dict
) -> Optional[MoneylinePrediction]:
    """Build a MoneylinePrediction for a fixture."""
    try:
        result = projected_moneyline_probs(home, away, league)
        p_home, p_draw, p_away, h_proj, a_proj = result
        if p_home is None:
            return MoneylinePrediction()

        market_odds = extract_moneyline_odds(event)
        ml_result = choose_best_moneyline_side(p_home, p_draw, p_away, market_odds, home, away)

        rec = ml_result.get("recommended", {})
        val_edge = _safe(rec.get("value_edge"))
        model_prob = _safe(rec.get("model_prob"))
        edge_abs = abs(val_edge) if val_edge is not None else 0.0
        conf = confidence_from_edge(
            edge_abs,
            stat_group="moneyline",
            model_prob=model_prob,
            value_edge_pct=val_edge,
        )

        return MoneylinePrediction(
            home_prob=_safe(p_home),
            draw_prob=_safe(p_draw),
            away_prob=_safe(p_away),
            recommended=rec.get("team"),
            odds=_safe(rec.get("best_odds")),
            bookmaker=rec.get("bookmaker"),
            value_edge=val_edge,
            confidence=conf,
        )
    except Exception as exc:
        log.warning("Moneyline prediction failed for %s vs %s: %s", home, away, exc)
        return None


def _build_spread_prediction(
    home: str, away: str, league: str, event: Dict
) -> Optional[SpreadPrediction]:
    """Build a SpreadPrediction for a fixture."""
    try:
        result = projected_goal_difference(home, away, league)
        blended_diff, season_diff, recent_diff = result
        if blended_diff is None:
            return SpreadPrediction()

        options = extract_spread_line_options(event)
        best = (
            choose_best_spread_line(options, blended_diff, home, away_team=away, league=league)
            if options else None
        )

        if best:
            model_prob = _safe(best.get("_model_prob"))
            val_edge = _safe(best.get("_value_edge"))
            edge_abs = abs(val_edge) if val_edge is not None else abs(blended_diff)
            conf = confidence_from_edge(
                edge_abs,
                stat_group="spreads",
                model_prob=model_prob,
                value_edge_pct=val_edge,
            )
            return SpreadPrediction(
                projected_diff=_safe(blended_diff),
                recommended_team=best.get("team"),
                recommended_line=_safe(best.get("point")),
                model_prob=model_prob,
                odds=_safe(best.get("odds")),
                bookmaker=best.get("bookmaker"),
                value_edge=val_edge,
                confidence=conf,
            )
        else:
            # Model-only fallback
            team, hc, prob = _best_model_only_spread(blended_diff, home, away)
            conf = confidence_from_edge(
                abs(blended_diff),
                stat_group="spreads",
                model_prob=prob,
                value_edge_pct=None,
            )
            return SpreadPrediction(
                projected_diff=_safe(blended_diff),
                recommended_team=team,
                recommended_line=float(hc) if hc else None,
                model_prob=_safe(prob),
                odds=None,
                bookmaker=None,
                value_edge=None,
                confidence=conf,
            )
    except Exception as exc:
        log.warning("Spread prediction failed for %s vs %s: %s", home, away, exc)
        return None


def _select_best_bet(prediction: FixturePrediction) -> Optional[BestBet]:
    """Pick the single best market from a fixture's predictions by confidence + edge."""
    candidates: List[Tuple[str, str, Optional[float], Optional[str], Optional[float], str]] = []
    # (market, pick_label, odds, confidence, edge, reason)

    if prediction.goals and prediction.goals.projected_total is not None:
        g = prediction.goals
        pick = f"{g.recommended_side or 'Over'} {g.recommended_line or '?'} Goals"
        reason = f"Projected {g.projected_total} total goals."
        if g.value_edge is not None:
            reason += f" {abs(g.value_edge)*100:.1f}% edge."
        candidates.append(("goals", pick, g.odds, g.confidence, g.value_edge, reason))

    if prediction.corners and prediction.corners.projected_total is not None:
        c = prediction.corners
        pick = f"{c.recommended_side or 'Over'} {c.recommended_line or '?'} Corners"
        reason = f"Projected {c.projected_total} total corners."
        if c.value_edge is not None:
            reason += f" {abs(c.value_edge)*100:.1f}% edge."
        candidates.append(("corners", pick, c.odds, c.confidence, c.value_edge, reason))

    if prediction.cards and prediction.cards.projected_total is not None:
        k = prediction.cards
        pick = f"{k.recommended_side or 'Over'} {k.recommended_line or '?'} Cards"
        reason = f"Projected {k.projected_total} total cards."
        if k.value_edge is not None:
            reason += f" {abs(k.value_edge)*100:.1f}% edge."
        candidates.append(("cards", pick, k.odds, k.confidence, k.value_edge, reason))

    if prediction.sot and prediction.sot.projected_total is not None:
        s = prediction.sot
        pick = f"{s.recommended_side or 'Over'} {s.recommended_line or '?'} SOT"
        reason = f"Projected {s.projected_total} total shots on target."
        if s.value_edge is not None:
            reason += f" {abs(s.value_edge)*100:.1f}% edge."
        candidates.append(("sot", pick, s.odds, s.confidence, s.value_edge, reason))

    if prediction.btts and prediction.btts.probability is not None:
        b = prediction.btts
        pick = f"BTTS {b.recommended_side or 'Yes'}"
        reason = f"BTTS probability {b.probability*100:.0f}%."
        if b.value_edge is not None:
            reason += f" {abs(b.value_edge)*100:.1f}% edge."
        candidates.append(("btts", pick, b.odds, b.confidence, b.value_edge, reason))

    if prediction.moneyline and prediction.moneyline.home_prob is not None:
        m = prediction.moneyline
        pick = f"{m.recommended or 'Home'} Win"
        reason = f"Home {m.home_prob*100:.0f}% / Draw {(m.draw_prob or 0)*100:.0f}% / Away {(m.away_prob or 0)*100:.0f}%."
        if m.value_edge is not None:
            reason += f" {abs(m.value_edge)*100:.1f}% edge."
        candidates.append(("moneyline", pick, m.odds, m.confidence, m.value_edge, reason))

    if prediction.spreads and prediction.spreads.projected_diff is not None:
        sp = prediction.spreads
        pick = f"{sp.recommended_team or '?'} {sp.recommended_line or '?'}"
        reason = f"Projected goal diff {sp.projected_diff:+.2f}."
        if sp.value_edge is not None:
            reason += f" {abs(sp.value_edge)*100:.1f}% edge."
        candidates.append(("spreads", pick, sp.odds, sp.confidence, sp.value_edge, reason))

    if not candidates:
        return None

    # Rank: high > medium > low, then by edge descending
    conf_rank = {"high": 3, "medium": 2, "low": 1, None: 0}
    candidates.sort(key=lambda x: (
        conf_rank.get(x[3], 0),
        abs(x[4]) if x[4] is not None else 0,
    ), reverse=True)

    best = candidates[0]
    return BestBet(
        market=best[0],
        pick=best[1],
        odds=best[2],
        confidence=best[3],
        edge=_safe(best[4]),
        reason=best[5],
    )


def _decision_fields(result) -> Dict[str, Any]:
    """Map a canonical decision to additive fields in the legacy response."""
    decision = result.decision
    quote = decision.quote if decision.is_recommended else None
    return {
        "recommended": quote is not None,
        "quote": quote,
        "model_prob": _safe(decision.model_probability),
        "odds": _safe(quote.odds) if quote else None,
        "bookmaker": quote.bookmaker if quote else None,
        "value_edge": _safe(decision.value_edge),
        "confidence": decision.confidence,
        "status": decision.status.value,
        "reason": decision.reason,
    }


def _totals_from_result(result) -> TotalsPrediction:
    fields = _decision_fields(result)
    quote = fields["quote"]
    projected, source = published_projection(result)
    return TotalsPrediction(
        projected_total=_safe(projected), projection_source=source,
        recommended_side=quote.side.title() if quote else None,
        recommended_line=_safe(quote.line) if quote else None,
        model_prob=fields["model_prob"], probability_source=probability_source(result),
        odds=fields["odds"], bookmaker=fields["bookmaker"],
        value_edge=fields["value_edge"], confidence=fields["confidence"],
        status=fields["status"], reason=fields["reason"],
    )


def _btts_from_result(result) -> BttsPrediction:
    fields = _decision_fields(result)
    quote = fields["quote"]
    probability, source = published_projection(result)
    return BttsPrediction(
        probability=_safe(probability), probability_source=source,
        recommended_side=quote.side.title() if quote else None,
        odds=fields["odds"], bookmaker=fields["bookmaker"], value_edge=fields["value_edge"],
        confidence=fields["confidence"], status=fields["status"], reason=fields["reason"],
    )


def _moneyline_from_result(result) -> MoneylinePrediction:
    fields = _decision_fields(result)
    quote = fields["quote"]
    probabilities, source = published_result_probabilities(result)
    probabilities = probabilities or {}
    return MoneylinePrediction(
        home_prob=_safe(probabilities.get("home")),
        draw_prob=_safe(probabilities.get("draw")),
        away_prob=_safe(probabilities.get("away")),
        probability_source=source,
        recommended=quote.side if quote else None,
        odds=fields["odds"], bookmaker=fields["bookmaker"], value_edge=fields["value_edge"],
        confidence=fields["confidence"], status=fields["status"], reason=fields["reason"],
    )


def _spread_from_result(result) -> SpreadPrediction:
    fields = _decision_fields(result)
    quote = fields["quote"]
    projected, source = published_projection(result)
    return SpreadPrediction(
        projected_diff=_safe(projected), projection_source=source,
        recommended_team=quote.side if quote else None,
        recommended_line=_safe(quote.line) if quote else None,
        model_prob=fields["model_prob"], probability_source=probability_source(result),
        odds=fields["odds"], bookmaker=fields["bookmaker"],
        value_edge=fields["value_edge"], confidence=fields["confidence"],
        status=fields["status"], reason=fields["reason"],
    )


def _result_pick_label(result) -> str:
    quote = result.decision.quote
    if quote is None:
        return ""
    side = quote.side.title()
    if result.market.group == "btts":
        return f"BTTS {side}"
    if quote.line is None:
        return side
    if result.market.group == "spreads":
        return f"{side} {quote.line:+g}"
    return f"{side} {quote.line:g}"


def _select_best_bet_from_results(results) -> Optional[BestBet]:
    candidates = [result for result in results if result.decision.is_recommended and result.decision.quote]
    if not candidates:
        return None
    confidence_rank = {"high": 3, "medium": 2, "low": 1}
    candidates.sort(key=lambda result: (
        confidence_rank.get(result.decision.confidence, 0),
        abs(result.decision.value_edge or 0.0),
    ), reverse=True)
    best = candidates[0]
    decision = best.decision
    return BestBet(
        market=best.market.group,
        pick=_result_pick_label(best),
        odds=_safe(decision.quote.odds),
        confidence=decision.confidence,
        edge=_safe(decision.value_edge),
        reason=f"Canonical {best.market.group} projection: {best.projection.value!r}.",
    )


def _build_fixture_prediction(
    event: Dict, league: str
) -> FixturePrediction:
    """Adapt canonical market results to the website's established response shape."""
    kickoff = event.get("commence_time")
    fixture_date = str(kickoff or "")[:10] or None
    try:
        results = evaluate_event(event, league, markets=SUPPORTED_MARKETS, fixture_date=fixture_date)
    except Exception as exc:
        log.warning("Canonical prediction failed for %s vs %s: %s",
                    event.get("home_team"), event.get("away_team"), exc)
        results = []

    by_group = {result.market.group: result for result in results}
    fixture = results[0].fixture if results else None
    pred = FixturePrediction(
        event_id=fixture.event_id if fixture else str(event.get("id") or ""),
        home_team=fixture.home_team if fixture else str(event.get("home_team") or ""),
        away_team=fixture.away_team if fixture else str(event.get("away_team") or ""),
        kickoff=fixture.kickoff if fixture else kickoff,
        goals=_totals_from_result(by_group["goals"]) if "goals" in by_group else None,
        corners=_totals_from_result(by_group["corners"]) if "corners" in by_group else None,
        cards=_totals_from_result(by_group["cards"]) if "cards" in by_group else None,
        sot=_totals_from_result(by_group["sot"]) if "sot" in by_group else None,
        btts=_btts_from_result(by_group["btts"]) if "btts" in by_group else None,
        moneyline=_moneyline_from_result(by_group["moneyline"]) if "moneyline" in by_group else None,
        spreads=_spread_from_result(by_group["spreads"]) if "spreads" in by_group else None,
        market_results=[result.to_dict() for result in results],
    )
    pred.best_bet = _select_best_bet_from_results(results)
    return pred


def _market_results_to_best_bets(results) -> List[BestBetEntry]:
    """Expose only real, priced canonical recommendations as best-bet candidates."""
    entries: List[BestBetEntry] = []
    for result in results:
        decision = result.decision
        quote = decision.quote
        if not decision.is_recommended or quote is None:
            continue
        projection = result.projection.value
        reason = f"Canonical {result.market.group} projection: {projection!r}."
        if decision.value_edge is not None:
            reason += f" {decision.value_edge:+.1%} value edge."
        entries.append(BestBetEntry(
            league=result.fixture.league,
            event_id=result.fixture.event_id,
            home_team=result.fixture.home_team,
            away_team=result.fixture.away_team,
            kickoff=result.fixture.kickoff,
            market=result.market.group,
            pick=_result_pick_label(result),
            odds=_safe(quote.odds),
            model_prob=_safe(decision.model_probability),
            value_edge=_safe(decision.value_edge),
            confidence=decision.confidence or "low",
            reason=reason,
        ))
    return entries


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/leagues", response_model=List[LeagueInfo])
def get_leagues():
    """Return list of available leagues."""
    return [
        LeagueInfo(code=code, name=_LEAGUE_NAMES.get(code, code), odds_sport_key=key)
        for code, key in LEAGUE_TO_ODDS_SPORT.items()
    ]


@app.get("/api/fixtures/{league}/{target_date}", response_model=FixturesResponse)
def get_fixtures(league: str, target_date: str):
    """
    Return all fixtures for a league on a given date with full predictions.

    - **league**: League code (EPL, LaLiga, SerieA, Bundesliga, Ligue1, UCL, UEL, UECL)
    - **target_date**: Date in YYYY-MM-DD format
    """
    if league not in LEAGUE_TO_ODDS_SPORT:
        raise HTTPException(status_code=400, detail=f"Unknown league '{league}'. Valid: {list(LEAGUE_TO_ODDS_SPORT.keys())}")

    try:
        dt = date.fromisoformat(target_date)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid date format '{target_date}'. Use YYYY-MM-DD.")

    log.info("Fetching fixtures for %s on %s", league, target_date)

    events, notes = _cached_fetch_events(league, dt)
    day_events = filter_events_by_exact_date(events, dt)

    if not day_events:
        return FixturesResponse(league=league, date=target_date, fixtures=[], notes=notes + [f"No fixtures found for {target_date}."])

    fixtures: List[FixturePrediction] = []
    for ev in day_events:
        pred = _build_fixture_prediction(ev, league)
        fixtures.append(pred)

    return FixturesResponse(
        league=league,
        date=target_date,
        fixtures=fixtures,
        notes=notes,
    )


@app.get("/api/best-bets/{target_date}", response_model=BestBetsResponse)
def get_best_bets(
    target_date: str,
    limit: int = Query(default=15, ge=1, le=50, description="Max picks to return"),
):
    """
    Return the top value picks across all 5 domestic leagues for a given date.

    Aggregates predictions from EPL, LaLiga, SerieA, Bundesliga, Ligue1 and
    returns the best opportunities sorted by confidence and value edge.
    """
    try:
        dt = date.fromisoformat(target_date)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid date format '{target_date}'. Use YYYY-MM-DD.")

    log.info("Computing best bets across all leagues for %s", target_date)

    all_picks: List[BestBetEntry] = []
    all_notes: List[str] = []

    for league in LEGACY_PUBLIC_DOMESTIC_LEAGUES:
        try:
            events, notes = _cached_fetch_events(league, dt)
            all_notes.extend(notes)
            day_events = filter_events_by_exact_date(events, dt)

            for ev in day_events:
                fixture_date = str(ev.get("commence_time") or "")[:10] or None
                results = evaluate_event(ev, league, markets=SUPPORTED_MARKETS, fixture_date=fixture_date)
                all_picks.extend(_market_results_to_best_bets(results))

        except Exception as exc:
            log.warning("Failed to process %s for best bets: %s", league, exc)
            all_notes.append(f"{league}: {exc}")

    # Sort by confidence rank (high first), then by absolute value edge descending
    conf_rank = {"high": 3, "medium": 2, "low": 1}
    all_picks.sort(key=lambda p: (
        conf_rank.get(p.confidence, 0),
        abs(p.value_edge) if p.value_edge is not None else 0,
    ), reverse=True)

    # Filter: only return medium+ confidence picks
    quality_picks = [p for p in all_picks if p.confidence in ("high", "medium")]

    return BestBetsResponse(
        date=target_date,
        picks=quality_picks[:limit],
    )


def _extract_market_candidates(
    pred: FixturePrediction, league: str, event_id: str,
    home: str, away: str, kickoff: Optional[str]
) -> List[BestBetEntry]:
    """Extract all market predictions from a fixture as BestBetEntry objects."""
    entries: List[BestBetEntry] = []

    def _add(market: str, pick: str, odds: Optional[float], model_prob: Optional[float],
             val_edge: Optional[float], confidence: Optional[str], reason: str):
        if confidence is None:
            return
        entries.append(BestBetEntry(
            league=league,
            event_id=event_id,
            home_team=home,
            away_team=away,
            kickoff=kickoff,
            market=market,
            pick=pick,
            odds=odds,
            model_prob=model_prob,
            value_edge=val_edge,
            confidence=confidence,
            reason=reason,
        ))

    if pred.goals and pred.goals.projected_total is not None:
        g = pred.goals
        pick = f"{g.recommended_side or 'Over'} {g.recommended_line or '?'} Goals"
        reason = f"Projected {g.projected_total} total goals."
        _add("goals", pick, g.odds, g.model_prob, g.value_edge, g.confidence, reason)

    if pred.corners and pred.corners.projected_total is not None:
        c = pred.corners
        pick = f"{c.recommended_side or 'Over'} {c.recommended_line or '?'} Corners"
        reason = f"Projected {c.projected_total} total corners."
        _add("corners", pick, c.odds, c.model_prob, c.value_edge, c.confidence, reason)

    if pred.cards and pred.cards.projected_total is not None:
        k = pred.cards
        pick = f"{k.recommended_side or 'Over'} {k.recommended_line or '?'} Cards"
        reason = f"Projected {k.projected_total} total cards."
        _add("cards", pick, k.odds, k.model_prob, k.value_edge, k.confidence, reason)

    if pred.sot and pred.sot.projected_total is not None:
        s = pred.sot
        pick = f"{s.recommended_side or 'Over'} {s.recommended_line or '?'} SOT"
        reason = f"Projected {s.projected_total} total SOT."
        _add("sot", pick, s.odds, s.model_prob, s.value_edge, s.confidence, reason)

    if pred.btts and pred.btts.probability is not None:
        b = pred.btts
        pick = f"BTTS {b.recommended_side or 'Yes'}"
        reason = f"BTTS probability {b.probability*100:.0f}%."
        _add("btts", pick, b.odds, None, b.value_edge, b.confidence, reason)

    if pred.moneyline and pred.moneyline.home_prob is not None:
        m = pred.moneyline
        pick = f"{m.recommended or 'Home'} Win"
        reason = f"Model: Home {m.home_prob*100:.0f}% / Draw {(m.draw_prob or 0)*100:.0f}% / Away {(m.away_prob or 0)*100:.0f}%."
        _add("moneyline", pick, m.odds, None, m.value_edge, m.confidence, reason)

    if pred.spreads and pred.spreads.projected_diff is not None:
        sp = pred.spreads
        pick = f"{sp.recommended_team or '?'} {sp.recommended_line or '?'}"
        reason = f"Projected goal diff {sp.projected_diff:+.2f}."
        _add("spreads", pick, sp.odds, sp.model_prob, sp.value_edge, sp.confidence, reason)

    return entries


@app.post("/api/parlay/score", response_model=ParlayResponse)
def score_parlay(request: ParlayRequest):
    """
    Score a user-assembled parlay. Accepts a list of legs and returns
    quality analysis using the KB scoring engine.
    """
    if not request.legs:
        raise HTTPException(status_code=400, detail="At least one leg is required.")

    if len(request.legs) > 15:
        raise HTTPException(status_code=400, detail="Maximum 15 legs per parlay.")

    combined_odds = 1.0
    legs_analysis: List[ParlayLegAnalysis] = []
    warnings: List[str] = []
    quality_scores: List[float] = []

    # We need to find the events for each leg to run KB scoring.
    # Group legs by event_id, fetch events if not cached.
    # For simplicity, we score each leg using projected totals + edge.

    for leg in request.legs:
        combined_odds *= leg.odds

        pick_label = f"{leg.side} {leg.line}" if leg.line is not None else leg.side
        pick_label = f"{pick_label} ({leg.market})"

        # Attempt to score this leg via the projection pipeline
        leg_edge: Optional[float] = None
        leg_prob: Optional[float] = None
        leg_conf: Optional[str] = None

        # We cannot easily re-fetch individual events without league context,
        # so we provide basic implied probability analysis.
        imp_prob = implied_prob(leg.odds)
        if imp_prob < 0.30:
            warnings.append(f"Leg '{pick_label}' has low implied probability ({imp_prob*100:.0f}%).")

        # Basic quality heuristic based on odds range
        if 1.40 <= leg.odds <= 2.50:
            q = 8.0  # ideal range
        elif 1.20 <= leg.odds < 1.40:
            q = 6.5  # short price
        elif 2.50 < leg.odds <= 4.00:
            q = 6.0  # longish
        elif leg.odds > 4.00:
            q = 4.0  # speculative
            warnings.append(f"Leg '{pick_label}' at {leg.odds} odds is speculative.")
        else:
            q = 5.0

        quality_scores.append(q)

        legs_analysis.append(ParlayLegAnalysis(
            market=leg.market,
            pick=pick_label,
            confidence=leg_conf,
            edge=leg_edge,
            model_prob=leg_prob,
        ))

    combined_odds = round(combined_odds, 2)

    # Overall quality score (0-10)
    if quality_scores:
        avg_quality = sum(quality_scores) / len(quality_scores)
    else:
        avg_quality = 5.0

    # Adjust for leg count (more legs = higher variance = lower quality)
    n_legs = len(request.legs)
    if n_legs > 5:
        avg_quality *= 0.85
    elif n_legs > 3:
        avg_quality *= 0.92

    # Check for contradictions
    if combined_odds > 50:
        warnings.append("Combined odds exceed 50x. Very unlikely to hit.")
        avg_quality *= 0.7

    quality_score = round(min(10.0, max(0.0, avg_quality)), 1)

    if quality_score >= 7.5:
        quality_label = "Strong"
    elif quality_score >= 6.0:
        quality_label = "Good"
    elif quality_score >= 4.5:
        quality_label = "Fair"
    else:
        quality_label = "Weak"

    return ParlayResponse(
        combined_odds=combined_odds,
        quality_score=quality_score,
        quality_label=quality_label,
        legs_analysis=legs_analysis,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health_check():
    """Basic health check endpoint."""
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "leagues_available": len(LEAGUE_TO_ODDS_SPORT),
        "communication_release": communication_release_manifest(),
    }


# ---------------------------------------------------------------------------
# Static file serving (frontend)
# ---------------------------------------------------------------------------

_STATIC_DIR = Path(__file__).parent / "static"


def _app_shell():
    # The shell names versioned asset URLs, so browsers must revalidate it on
    # every visit (a cheap 304 when unchanged) or they keep loading old code.
    return FileResponse(_STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

@app.get("/")
def serve_root():
    """Serve the main HTML page."""
    return _app_shell()

@app.get("/app")
def serve_app():
    """Serve the SPA for the /app route (client-side routing)."""
    return _app_shell()

@app.get("/checkout/success")
def serve_checkout_success():
    """Serve the SPA for checkout success (client-side handles the token)."""
    return _app_shell()

# Mount static files AFTER API routes so /api/* takes priority
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
