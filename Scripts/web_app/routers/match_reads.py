"""Public, persisted Match Read delivery endpoints.

The website must never re-run a model merely because a visitor loads a page.
These routes therefore only read immutable Match Reads already stored in the
platform database.  They expose the shared card DTO used by website and
Discord delivery, rather than legacy formatted text or the raw archival JSON.

An effective card is deliberately chosen here (at the presentation boundary):
the newest confirmed-lineups read wins; if none exists, the newest pre-match
read wins.  Historical versions remain available from the fixture detail
endpoint for transparent amendment history.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from fastapi import APIRouter, HTTPException, Query


logger = logging.getLogger("web_app.match_reads")

_HERE = Path(__file__).resolve()
_SCRIPTS = _HERE.parents[2]
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))


router = APIRouter(prefix="/api/match-reads", tags=["match-reads"])

MATCH_READ_BOARD_SCHEMA_VERSION = "match-read-board.v1"
MATCH_READ_DETAIL_SCHEMA_VERSION = "match-read-detail.v1"
# This only governs the cross-league ``/best`` shortlist.  Individual league
# boards already read their own explicitly delivered Match Reads.  Keep the
# established domestic order intact, include every public UEFA competition,
# and append the newly approved domestic leagues; the shortlist itself remains
# capped at five fixtures.
PUBLIC_MATCH_READ_LEAGUES = (
    "EPL", "LaLiga", "SerieA", "Bundesliga", "Ligue1", "UCL", "UEL", "UECL",
    "Championship", "SuperLig", "Eredivisie", "PrimeiraLiga", "BelgianProLeague",
)
_EFFECTIVE_STAGES = ("confirmed_lineups", "pre_match")
_CONFIDENCE_RANK = {"high": 3, "medium": 2, "low": 1}


def _get_match_read_service():
    """Construct the read-only platform service lazily.

    Keeping this as a tiny dependency seam makes the router usable in an
    environment where the platform has not been bootstrapped yet, and lets
    tests supply an isolated database without starting the full website app.
    """
    from data_platform.services.match_reads import MatchReadService

    return MatchReadService()


def _get_match_read_observation_service():
    """Construct the optional freshness-ledger reader lazily.

    A database upgraded through the Match Read worker migration can prove that
    an unchanged immutable card was checked again recently.  The router still
    degrades to the original evaluated-at rule during a rolling upgrade rather
    than turning a missing operational table into a public model calculation.
    """
    from data_platform.services.match_read_observations import MatchReadObservationService

    return MatchReadObservationService()


def _get_fixture_schedule_repository():
    from data_platform.repositories.fixture_schedule import FixtureScheduleRepository

    return FixtureScheduleRepository()


_LIVE_STATUSES = None


def _get_live_statuses():
    """One in-memory live-status cache per website process (D70), shared by every board request."""
    global _LIVE_STATUSES
    if _LIVE_STATUSES is None:
        from data_platform.services.live_feed import board_feed
        from data_platform.services.live_status import LiveStatuses

        _LIVE_STATUSES = LiveStatuses(feed=board_feed)
    return _LIVE_STATUSES


_PICK_NOTES = None


def _get_pick_notes():
    """One pick-notes service per website process (D75), so each fixture's form is read once an hour."""
    global _PICK_NOTES
    if _PICK_NOTES is None:
        from data_platform.services.pick_note_service import PickNotes

        _PICK_NOTES = PickNotes()
    return _PICK_NOTES


_PICK_EVIDENCE = None
_PRICED_PICK_EVIDENCE = None


def _get_priced_pick_evidence():
    """One Priced like this service per website process (D156), so the past-prices file is read when it changes."""
    global _PRICED_PICK_EVIDENCE
    if _PRICED_PICK_EVIDENCE is None:
        from data_platform.services.pick_evidence_service import PricedPickEvidence

        _PRICED_PICK_EVIDENCE = PricedPickEvidence()
    return _PRICED_PICK_EVIDENCE


def priced_check(fixture):
    """The Priced like this check every page's cards use (D162), so they all show the match page's Most likely."""
    return _get_priced_pick_evidence().check_for(fixture, now=_utc_now())


def _get_pick_evidence():
    """One pick-evidence service per website process (D82), so the history is loaded once an hour."""
    global _PICK_EVIDENCE
    if _PICK_EVIDENCE is None:
        from data_platform.services.pick_evidence_service import PickEvidence

        _PICK_EVIDENCE = PickEvidence()
    return _PICK_EVIDENCE


def _live_statuses_for(matchday: date, now: datetime, rows: Optional[Sequence[Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """Live status for the day's started matches in every public league, so one request covers the whole board.
    Only called while ``SPIX_LIVE_STATUS`` is on; a schedule failure gives no statuses, never an error page."""
    try:
        if rows is None:
            rows = _get_fixture_schedule_repository().list_for_matchday(
                target_date=matchday, leagues=PUBLIC_MATCH_READ_LEAGUES)
        return _get_live_statuses().lookup([row.get("fixture") or {} for row in rows], now=now)
    except Exception as exc:
        logger.warning("Live status is unavailable for %s: %s", matchday, type(exc).__name__)
        return {}


def _utc_now() -> datetime:
    """Small clock seam so public-card freshness is testable."""
    return datetime.now(timezone.utc)


def _parse_matchday(value: str) -> date:
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="target_date must use YYYY-MM-DD format.",
        ) from exc
    if str(value) != parsed.isoformat():
        raise HTTPException(
            status_code=400,
            detail="target_date must use YYYY-MM-DD format.",
        )
    return parsed


def _timestamp_rank(value: Any) -> float:
    """Safely normalise an ISO timestamp for deterministic ordering."""
    raw = str(value or "").strip()
    if not raw:
        return float("-inf")
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return float("-inf")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _revision_key(read: Mapping[str, Any]) -> tuple[int, float, float, int]:
    """Return a stable latest-version key within one fixture/stage stream."""
    try:
        version = int(read.get("version") or 0)
    except (TypeError, ValueError):
        version = 0
    try:
        record_id = int(read.get("id") or 0)
    except (TypeError, ValueError):
        record_id = 0
    provenance = read.get("provenance")
    evaluated_at = provenance.get("evaluated_at") if isinstance(provenance, Mapping) else None
    return (
        version,
        _timestamp_rank(evaluated_at),
        _timestamp_rank(read.get("created_at")),
        record_id,
    )


def select_effective_match_read(reads: Iterable[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Choose the approved visible revision without discarding history.

    The stage order is intentional product policy, not an inferred timestamp:
    any confirmed-lineups revision wins over every pre-match revision.  Within
    that stage, the immutable revision number is primary and timestamps/ID
    only resolve malformed or imported ties deterministically.
    """
    snapshots = [dict(read) for read in reads if isinstance(read, Mapping)]
    for stage in _EFFECTIVE_STAGES:
        candidates = [read for read in snapshots if read.get("stage") == stage]
        if candidates:
            return max(candidates, key=_revision_key)
    return None


def _history_key(read: Mapping[str, Any]) -> tuple[float, int, int, int]:
    """Order history newest first while retaining a stable tie-break."""
    provenance = read.get("provenance")
    evaluated_at = provenance.get("evaluated_at") if isinstance(provenance, Mapping) else None
    stage_rank = 1 if read.get("stage") == "confirmed_lineups" else 0
    version, _, _, record_id = _revision_key(read)
    return (_timestamp_rank(evaluated_at) or _timestamp_rank(read.get("created_at")), stage_rank, version, record_id)


def _update_metadata(read: Mapping[str, Any]) -> Dict[str, Any]:
    """Describe the visible amendment state without mutating the snapshot."""
    stage = str(read.get("stage") or "")
    supersedes = read.get("supersedes_id")
    try:
        version = int(read.get("version") or 0)
    except (TypeError, ValueError):
        version = 0

    if stage == "confirmed_lineups":
        return {
            "is_updated": True,
            "label": "Updated after confirmed lineups",
            "reason": "confirmed_lineups",
            "supersedes_id": supersedes,
        }
    if supersedes is not None or version > 1:
        return {
            "is_updated": True,
            "label": "Updated",
            "reason": "revised_pre_match",
            "supersedes_id": supersedes,
        }
    return {
        "is_updated": False,
        "label": None,
        "reason": None,
        "supersedes_id": None,
    }


def _card_from_read(read: Mapping[str, Any]) -> Dict[str, Any]:
    """Adapt a persisted record to the shared public card contract."""
    from data_platform.services.match_read_cards import (
        MatchReadCardError,
        build_match_read_card,
    )

    try:
        # Most likely keeps only bets Priced like this can back on a read that recorded the switch (D162)
        card = build_match_read_card(read, priced_check=priced_check)
    except MatchReadCardError as exc:
        raise ValueError(f"Stored Match Read {read.get('id')} is not deliverable: {exc}") from exc
    card["update"] = _update_metadata(read)
    from data_platform.services import pick_note_service

    if pick_note_service.enabled():
        _get_pick_notes().attach(card, now=_utc_now())
    from data_platform.services import pick_evidence_service

    evidence_mode = pick_evidence_service.mode()
    if evidence_mode != "off":
        service = _get_priced_pick_evidence() if evidence_mode == "priced" else _get_pick_evidence()
        service.attach(card, (read.get("data") or {}).get("canonical_results"), now=_utc_now())
    return card


def _effective_cards(
    reads: Sequence[Mapping[str, Any]],
    *,
    now: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Return one *current* card per fixture, ordered by kickoff then ID.

    A delivery is proof that a card was once public; it is not permission to
    keep serving its price after kickoff or after its input snapshot becomes
    stale.  This repeats the release-time check at read time so a page left
    open across kickoff cannot turn an archival card into a live suggestion.
    """
    cards: List[Dict[str, Any]] = []
    for fixture_id, effective in _current_reads(reads, now=now or _utc_now()):
        try:
            cards.append(_card_from_read(effective))
        except ValueError as exc:
            # A corrupt archival row should not hide the rest of a matchday
            # board.  It remains visible to operations through the log.
            logger.warning("Skipping unreadable Match Read fixture %s: %s", fixture_id, exc)

    return _by_kickoff(cards)


def _current_reads(reads: Sequence[Mapping[str, Any]], *, now: datetime) -> List[tuple]:
    """``(fixture id, effective read)`` for each fixture whose effective read passes the release check now: the reads
    the board shows (the Fixtures tab, D144, asks only which these are)."""
    from data_platform.services.match_read_release import assess_match_read_release

    by_fixture: Dict[str, List[Mapping[str, Any]]] = {}
    for read in reads:
        fixture = read.get("fixture") if isinstance(read.get("fixture"), Mapping) else {}
        fixture_id = str(fixture.get("event_id") or "").strip()
        if not fixture_id:
            logger.warning("Skipping Match Read with no fixture event ID: %r", read.get("id"))
            continue
        by_fixture.setdefault(fixture_id, []).append(read)

    observed_at_by_match_read_id = _latest_successful_observations(reads)
    current = []
    for fixture_id, fixture_reads in by_fixture.items():
        effective = select_effective_match_read(fixture_reads)
        if effective is None:
            logger.warning("Skipping Match Read fixture %s with no delivery-supported stage", fixture_id)
            continue
        assessment = assess_match_read_release(
            effective,
            now=now,
            observed_at=_observed_at_for_read(effective, observed_at_by_match_read_id),
        )
        if not assessment.eligible:
            logger.info(
                "Withholding non-current Match Read fixture %s from public board: %s",
                fixture_id,
                assessment.reason,
            )
            continue
        current.append((fixture_id, effective))
    return current


def _before_kickoff(reads: Sequence[Mapping[str, Any]], *, now: datetime) -> List[Dict[str, Any]]:
    """Each started match's picks as the board showed them at kickoff (D70)."""
    from data_platform.services import before_kickoff

    entries = []
    for read, read_at in _shown_at_kickoff(reads, now=now):
        try:
            card = _card_from_read(read)
        except ValueError as exc:
            logger.warning("Skipping unreadable Match Read fixture %s: %s",
                           (read.get("fixture") or {}).get("event_id"), exc)
            continue
        item = before_kickoff.entry(card, read_at=read_at)
        if item is not None:
            entries.append(item)
    return _by_kickoff(entries)


def _shown_at_kickoff(reads: Sequence[Mapping[str, Any]], *, now: datetime) -> List[tuple]:
    """Each started match's read as the board showed it at kickoff, with when it was read (D70; the home page's
    wins reel, D99, builds its cards from the same reads).

    Only reads evaluated before kickoff count, and the effective one among them must have passed the release
    check a second before kickoff: what a visitor could see then, never a read made or refreshed afterwards.
    """
    from data_platform.services.match_read_release import assess_match_read_release

    observations = _latest_successful_observations(reads)
    by_fixture: Dict[str, List[Mapping[str, Any]]] = {}
    for read in reads:
        fixture = read.get("fixture") if isinstance(read.get("fixture"), Mapping) else {}
        fixture_id = str(fixture.get("event_id") or "").strip()
        if fixture_id:
            by_fixture.setdefault(fixture_id, []).append(read)
    shown = []
    for fixture_reads in by_fixture.values():
        kickoff = _timestamp_rank((fixture_reads[0].get("fixture") or {}).get("kickoff"))
        if kickoff == float("-inf") or kickoff > now.timestamp():
            continue
        effective = select_effective_match_read(
            read for read in fixture_reads if _timestamp_rank(_evaluated_at(read)) < kickoff)
        if effective is None:
            continue
        observed = _observed_at_for_read(effective, observations)
        if observed is not None and _timestamp_rank(
                observed.isoformat() if isinstance(observed, datetime) else observed) > kickoff:
            observed = None  # a check after kickoff says nothing about what was shown at kickoff
        assessment = assess_match_read_release(
            effective, now=datetime.fromtimestamp(kickoff - 1, tz=timezone.utc), observed_at=observed)
        if not assessment.eligible:
            continue
        read_at = assessment.freshness_checked_at or assessment.evaluated_at
        shown.append((effective, read_at.isoformat().replace("+00:00", "Z") if read_at else None))
    return shown


def _evaluated_at(read: Mapping[str, Any]) -> Any:
    provenance = read.get("provenance")
    return provenance.get("evaluated_at") if isinstance(provenance, Mapping) else None


def _by_kickoff(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        items,
        key=lambda card: (
            str(card.get("fixture", {}).get("kickoff") or ""),
            str(card.get("fixture", {}).get("event_id") or ""),
        ),
    )


def _load_matchday_reads(service: Any, *, league: str, target_date: date) -> List[Dict[str, Any]]:
    """Load only cards explicitly released to the public website surface, and of those only the versions the board
    can show (D148): unpacking every stored version, about 13 a match of 0.9 MB each, cost seconds and gigabytes."""
    try:
        heads = service.list_delivered_heads_for_matchday(
            league=league,
            target_date=target_date,
            surface="website",
        )
        return service.get_many(_shown_read_ids(heads))
    except Exception as exc:
        logger.exception("Match Read store failed for %s on %s", league, target_date)
        raise HTTPException(
            status_code=503,
            detail="Persisted Match Reads are temporarily unavailable.",
        ) from exc


def _shown_read_ids(heads: Sequence[Mapping[str, Any]]) -> List[int]:
    """The ids, in list order, of the versions ``_current_reads`` and ``_shown_at_kickoff`` can choose (D148).

    Per match: the effective read, and the effective one among those made before kickoff. ``_shown_at_kickoff`` takes
    the kickoff from the match's first listed version, so that one is kept too when no kept version shares its kickoff
    (a match moved to a new time). Both choose with ``select_effective_match_read``, the newest of the best stage, so
    the same read wins from these as from every version.
    """
    by_fixture: Dict[str, List[Mapping[str, Any]]] = {}
    for head in heads:
        fixture = head.get("fixture") if isinstance(head.get("fixture"), Mapping) else {}
        by_fixture.setdefault(str(fixture.get("event_id") or "").strip(), []).append(head)
    keep = set()
    for versions in by_fixture.values():
        first_kickoff = (versions[0].get("fixture") or {}).get("kickoff")
        kickoff = _timestamp_rank(first_kickoff)
        chosen = [select_effective_match_read(versions),
                  select_effective_match_read(head for head in versions if _timestamp_rank(_evaluated_at(head)) < kickoff)]
        chosen = [read for read in chosen if read is not None]
        keep.update(read.get("id") for read in chosen)
        if not any((read.get("fixture") or {}).get("kickoff") == first_kickoff for read in chosen):
            keep.add(versions[0].get("id"))
    return [int(head["id"]) for head in heads if head.get("id") in keep]


def _latest_successful_observations(reads: Iterable[Mapping[str, Any]]) -> Dict[int, Any]:
    """Load verified worker check times without making public reads mutable.

    This is intentionally best-effort during the schema rollout. A missing
    ledger simply means the established evaluation-time freshness policy is
    used; a public GET never writes, retries a provider call, or makes a card
    appear fresh by itself.
    """
    ids = []
    for read in reads:
        try:
            ids.append(int(read.get("id")))
        except (AttributeError, TypeError, ValueError):
            continue
    if not ids:
        return {}
    try:
        return _get_match_read_observation_service().latest_successful_by_match_read_ids(ids)
    except Exception as exc:
        logger.warning("Match Read freshness observations are unavailable; using evaluated_at only: %s", exc)
        return {}


def _observed_at_for_read(read: Mapping[str, Any], observations: Mapping[int, Any]) -> Optional[Any]:
    try:
        return observations.get(int(read.get("id")))
    except (TypeError, ValueError):
        return None


def _core_rank(card: Mapping[str, Any]) -> tuple[int, float, float, str]:
    """Rank a public fixture card for the five-card daily shortlist."""
    selections = card.get("selections")
    core = next(
        (
            item for item in selections
            if isinstance(item, Mapping) and item.get("role") == "core"
        ),
        {},
    ) if isinstance(selections, Sequence) else {}
    confidence = str(core.get("confidence") or "").lower()
    try:
        edge = float(core.get("value_edge"))
    except (TypeError, ValueError):
        edge = float("-inf")
    try:
        probability = float(core.get("model_probability"))
    except (TypeError, ValueError):
        probability = float("-inf")
    return (
        _CONFIDENCE_RANK.get(confidence, 0),
        edge,
        probability,
        str(card.get("id") or ""),
    )


@router.get("/schedule/{target_date}")
def get_matchday_schedule(target_date: str, league: Optional[str] = None) -> Dict[str, Any]:
    """Return the seven-day board's stored schedule, independent of publication.

    A schedule entry is not a Match Read or a recommendation. This endpoint
    cannot invoke the prediction engine or the publication worker. Its one
    provider call is the live status of started matches (D70), only while
    ``SPIX_LIVE_STATUS`` is on, kept in memory and never written.
    """
    matchday = _parse_matchday(target_date)
    today = _utc_now().date()
    # The browser offers seven local calendar dates; allow the adjoining UTC
    # dates so the last tab also works across midnight in other timezones.
    if not today - timedelta(days=1) <= matchday <= today + timedelta(days=7):
        raise HTTPException(status_code=400, detail="Choose a date within the current fixture schedule.")
    if league is not None and league not in PUBLIC_MATCH_READ_LEAGUES:
        raise HTTPException(status_code=400, detail="Unsupported schedule league.")
    leagues = (league,) if league else PUBLIC_MATCH_READ_LEAGUES
    try:
        fixtures = _get_fixture_schedule_repository().list_for_matchday(
            target_date=matchday, leagues=leagues,
        )
    except Exception as exc:
        logger.exception("Stored fixture schedule failed for %s", matchday)
        raise HTTPException(status_code=503, detail="The fixture schedule is temporarily unavailable.") from exc
    from data_platform.services import live_status

    if live_status.enabled():
        statuses = _live_statuses_for(matchday, _utc_now(), None if league else fixtures)
        for row in fixtures:
            row["live_status"] = statuses.get(str((row.get("fixture") or {}).get("event_id")))
    _attach_team_ids([row["fixture"] for row in fixtures if isinstance(row.get("fixture"), dict)])
    return {"schema_version": "fixture-schedule.v1", "date": matchday.isoformat(),
            "fixtures": fixtures, "count": len(fixtures)}


@router.get("/best/{target_date}")
def get_best_match_reads(
    target_date: str,
    limit: int = Query(default=5, ge=1, le=5, description="Maximum fixture reads to return"),
) -> Dict[str, Any]:
    """Return the public, capped cross-league Match Read shortlist.

    Only already-persisted recommended cards participate.  No-bet and
    unavailable cards remain visible on their league boards, but are never
    disguised as a "best" opportunity.
    """
    matchday = _parse_matchday(target_date)
    service = _get_match_read_service()
    now = _utc_now()
    cards: List[Dict[str, Any]] = []
    for league in PUBLIC_MATCH_READ_LEAGUES:
        cards.extend(_effective_cards(_load_matchday_reads(
            service,
            league=league,
            target_date=matchday,
        ), now=now))
    recommended = [card for card in cards if card.get("status") == "recommended"]
    recommended.sort(key=_core_rank, reverse=True)
    return {
        "schema_version": MATCH_READ_BOARD_SCHEMA_VERSION,
        "date": matchday.isoformat(),
        "limit": limit,
        "available_count": len(recommended),
        "cards": recommended[:limit],
    }


def _actionable_reads(fixture_id: str) -> tuple[str, Mapping[str, Any], List[Mapping[str, Any]]]:
    """(fixture id, effective read, every delivered read) for a fixture whose effective read is still actionable."""
    normalised_id = str(fixture_id or "").strip()
    if not normalised_id:
        raise HTTPException(status_code=400, detail="fixture_id is required.")
    service = _get_match_read_service()
    try:
        reads = service.list_delivered_for_fixture(
            normalised_id,
            surface="website",
            limit=100,
        )
    except Exception as exc:
        logger.exception("Match Read store failed for fixture %s", normalised_id)
        raise HTTPException(
            status_code=503,
            detail="Persisted Match Reads are temporarily unavailable.",
        ) from exc
    if not reads:
        raise HTTPException(status_code=404, detail="No persisted Match Read exists for this fixture.")

    effective = select_effective_match_read(reads)
    if effective is None:
        raise HTTPException(status_code=404, detail="No delivery-supported Match Read exists for this fixture.")
    from data_platform.services.match_read_release import assess_match_read_release
    assessment = assess_match_read_release(
        effective,
        now=_utc_now(),
        observed_at=_observed_at_for_read(effective, _latest_successful_observations(reads)),
    )
    if not assessment.eligible:
        # Historical snapshots remain in the platform audit trail, but this
        # public actionable endpoint must not hand out a stale/in-play price.
        raise HTTPException(
            status_code=410,
            detail=f"This Match Read is no longer actionable: {assessment.reason}",
        )
    return normalised_id, effective, reads


@router.get("/fixtures/{fixture_id}")
def get_match_read_fixture(fixture_id: str) -> Dict[str, Any]:
    """Return the effective public card plus its immutable amendment history."""
    normalised_id, effective, reads = _actionable_reads(fixture_id)
    try:
        effective_card = _card_from_read(effective)
        history = [_card_from_read(read) for read in sorted(reads, key=_history_key, reverse=True)]
    except ValueError as exc:
        logger.warning("Unreadable Match Read history for fixture %s: %s", normalised_id, exc)
        raise HTTPException(status_code=503, detail="Persisted Match Read is not deliverable.") from exc

    return {
        "schema_version": MATCH_READ_DETAIL_SCHEMA_VERSION,
        "fixture_id": normalised_id,
        "effective": effective_card,
        "history": history,
        "history_count": len(history),
    }


PRICE_CHECK_SCHEMA_VERSION = "price-check.v1"


@router.get("/fixtures/{fixture_id}/price-check")
def price_check_fixture(
    fixture_id: str,
    market: str,
    side: str,
    odds: float = Query(..., gt=1.0, description="The decimal odds the member's bookmaker shows."),
    line: Optional[float] = None,
) -> Dict[str, Any]:
    """Rate a member's odds for one outcome against the fair price of the fixture's effective Match Read (D36).

    The fair price is the market's, from the prices the read stored; no bookmaker is named.
    """
    from data_platform.fair_prices import MARKETS, fair_outcome, price_check

    if market not in MARKETS:
        raise HTTPException(status_code=400, detail=f"market must be one of: {', '.join(MARKETS)}.")
    normalised_id, effective, _ = _actionable_reads(fixture_id)
    results = (effective.get("data") or {}).get("canonical_results") or []
    outcome = fair_outcome(results, market, side, line)
    if outcome is None:
        raise HTTPException(status_code=404, detail="No fair price exists for this outcome in the Match Read.")
    checked = price_check(outcome["fair_probability"], odds)
    return {"schema_version": PRICE_CHECK_SCHEMA_VERSION, "fixture_id": normalised_id,
            "match_read_id": effective.get("id"), "market": market, "side": outcome["side"], "line": outcome["line"],
            "odds": odds, "fair_probability": outcome["fair_probability"], "book_count": outcome["book_count"],
            "spix_probability": outcome["spix_probability"], **checked}


def _attach_referees(cards: Sequence[Dict[str, Any]]) -> None:
    """Each card's referee as the Research Area names him (D124): ``fixture.referee`` is ``{"name", "referee_key"}``,
    or None while none is named. Left out for a match the database does not know, and for every card while the
    refresh writes (the read never waits for it) or the read fails."""
    from data_platform.services import refresh_coordination
    from data_platform.services.research_upcoming import board_referees

    if not cards:
        return
    try:
        with refresh_coordination.read_gate():
            found = board_referees([card["fixture"].get("event_id") for card in cards])
    except refresh_coordination.RefreshBusy:
        return
    except Exception:
        logger.exception("Board referees unavailable")
        return
    for card in cards:
        event_id = str(card["fixture"].get("event_id"))
        if event_id in found:
            card["fixture"]["referee"] = found[event_id]


def _attach_team_ids(fixtures: Sequence[Dict[str, Any]]) -> None:
    """Each fixture's team ids as the Research Area takes them (D131): ``home_team_id`` and ``away_team_id``, None
    for a team with no page yet. Left out for a match the database does not know, and for every fixture while the
    refresh writes (the read never waits for it) or the read fails."""
    from data_platform.services import refresh_coordination
    from data_platform.services.research_upcoming import board_team_ids

    if not fixtures:
        return
    try:
        with refresh_coordination.read_gate():
            found = board_team_ids([fixture.get("event_id") for fixture in fixtures])
    except refresh_coordination.RefreshBusy:
        return
    except Exception:
        logger.exception("Board team ids unavailable")
        return
    for fixture in fixtures:
        fixture.update(found.get(str(fixture.get("event_id")), {}))


@router.get("/{league}/{target_date}")
def get_matchday_match_reads(league: str, target_date: str) -> Dict[str, Any]:
    """Return one public effective Match Read card per stored fixture.

    This is additive to the legacy live-calculation fixture endpoint.  An
    empty board is a valid response while the shadow pipeline has not yet
    persisted cards; GET never creates, updates, publishes, or delivers one.
    """
    league_code = str(league or "").strip()
    if not league_code:
        raise HTTPException(status_code=400, detail="league is required.")
    matchday = _parse_matchday(target_date)
    service = _get_match_read_service()
    reads = _load_matchday_reads(service, league=league_code, target_date=matchday)
    now = _utc_now()
    cards = _effective_cards(reads, now=now)
    _attach_referees(cards)
    body = {
        "schema_version": MATCH_READ_BOARD_SCHEMA_VERSION,
        "league": league_code,
        "date": matchday.isoformat(),
        "cards": cards,
        "count": len(cards),
    }
    from data_platform.services import before_kickoff, live_status

    if before_kickoff.enabled():
        entries = _before_kickoff(reads, now=now)
        if entries and live_status.enabled():
            statuses = _live_statuses_for(matchday, now)
            for entry in entries:
                entry["status"] = statuses.get(entry["fixture"]["event_id"])
        body["before_kickoff"] = entries
    _attach_team_ids([item["fixture"] for item in cards + body.get("before_kickoff", [])])
    return body
