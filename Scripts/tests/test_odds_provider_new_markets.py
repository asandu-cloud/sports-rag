"""New markets (D158, plan 2026-12-17-new-markets task 2): the odds call keeps the catalogue's bets as plain rows on
the event (``extra_markets``) when ``SPIX_NEW_MARKETS`` is on, and never touches ``bookmakers``, which every existing
extractor and the legacy candidate builder read."""
from __future__ import annotations

import copy
import json
import sys
from datetime import date
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Scripts" / "rag_ingest"))
sys.path.insert(0, str(ROOT / "Scripts"))

import odds_provider  # noqa: E402
import rag_cli_v2  # noqa: E402
from core import odds_extraction as ox  # noqa: E402

FIXTURE = {"fixture": {"id": 1501, "date": "2026-12-20T15:00:00+00:00"},
           "teams": {"home": {"name": "Arsenal"}, "away": {"name": "Chelsea"}}, "league": {}}


def bet(bet_id, name, values):
    return {"id": bet_id, "name": name, "values": [{"value": v, "odd": o} for v, o in values]}


def bookmaker(name, bets):
    return {"id": 1, "name": name, "bets": bets}


# A recorded /odds answer's shape: today's bets (1, 4, 5, 8, 45, 16) beside new ones (6, 12, 56, 13).
RAW = [
    bookmaker("Pinnacle", [
        bet(1, "Match Winner", [("Home", "2.10"), ("Draw", "3.40"), ("Away", "3.60")]),
        bet(4, "Asian Handicap", [("Home -0.5", "2.10"), ("Away -0.5", "1.80")]),
        bet(5, "Goals Over/Under", [("Over 2.5", "1.95"), ("Under 2.5", "1.90")]),
        bet(8, "Both Teams Score", [("Yes", "1.80"), ("No", "2.00")]),
        bet(45, "Corners Over Under", [("Over 9.5", "1.90"), ("Under 9.5", "1.90")]),
        bet(16, "Total - Home", [("Over 1.5", "2.20"), ("Under 1.5", "1.65")]),
        bet(6, "Goals Over/Under First Half", [("Over 0.5", "1.40"), ("Under 0.5", "2.90"), ("Over 1.5", "3.00")]),
        bet(12, "Double Chance", [("Home/Draw", "1.30"), ("Home/Away", "1.33"), ("Draw/Away", "1.75")]),
        bet(56, "Corners Asian Handicap", [("Home -1.5", "1.90"), ("Away -1.5", "1.90")]),
        bet(13, "First Half Winner", [("Home", "2.80"), ("Draw", "2.10"), ("Away", "4.00"), ("Away", "1.00")]),
    ]),
    bookmaker("Bet365", [
        bet(5, "Goals Over/Under", [("Over 2.5", "1.91"), ("Under 2.5", "1.91")]),
        bet(12, "Double Chance", [("Home/Draw", "1.28"), ("Home/Away", "1.30"), ("Draw/Away", "1.72")]),
    ]),
]


@pytest.fixture(autouse=True)
def no_cache():
    odds_provider.clear_cache()
    yield
    odds_provider.clear_cache()


def events(monkeypatch, switch):
    if switch is None:
        monkeypatch.delenv("SPIX_NEW_MARKETS", raising=False)
    else:
        monkeypatch.setenv("SPIX_NEW_MARKETS", switch)
    odds_provider.clear_cache()
    with mock.patch.object(odds_provider, "_fetch_fixtures", return_value=([FIXTURE], None)), \
            mock.patch.object(odds_provider, "_fetch_fixture_odds", return_value=(copy.deepcopy(RAW), None)):
        found, _ = odds_provider.fetch_events_apifootball("EPL", date(2026, 12, 20), force_refresh=True)
    return found


def test_off_event_is_unchanged(monkeypatch):
    off = events(monkeypatch, None)
    assert len(off) == 1 and "extra_markets" not in off[0]
    assert events(monkeypatch, "off") == off


def test_on_event_keeps_new_bets_as_rows(monkeypatch):
    [event] = events(monkeypatch, "on")
    rows = event["extra_markets"]
    assert {(r["bookmaker"], r["bet_id"], r["selection"], r["line"], r["price"]) for r in rows} == {
        ("Pinnacle", 16, "Over", 1.5, 2.20), ("Pinnacle", 16, "Under", 1.5, 1.65),
        ("Pinnacle", 6, "Over", 0.5, 1.40), ("Pinnacle", 6, "Under", 0.5, 2.90), ("Pinnacle", 6, "Over", 1.5, 3.00),
        ("Pinnacle", 12, "Home/Draw", None, 1.30), ("Pinnacle", 12, "Home/Away", None, 1.33),
        ("Pinnacle", 12, "Draw/Away", None, 1.75),
        ("Pinnacle", 56, "Home", -1.5, 1.90), ("Pinnacle", 56, "Away", -1.5, 1.90),
        ("Pinnacle", 13, "Home", None, 2.80), ("Pinnacle", 13, "Draw", None, 2.10), ("Pinnacle", 13, "Away", None, 4.00),
        ("Bet365", 12, "Home/Draw", None, 1.28), ("Bet365", 12, "Home/Away", None, 1.30),
        ("Bet365", 12, "Draw/Away", None, 1.72)}  # a price below 1.01 is dropped; bets 1, 4, 5, 8, 45 are not rows
    json.dumps(rows)  # stored with the read: plain values only


def _extracted(event):
    return {"totals_goals": ox.extract_total_line_options(event, "goals"),
            "totals_corners": ox.extract_total_line_options(event, "corners"),
            "team_home": ox.extract_team_total_line_options(event, "Arsenal", "goals"),
            "spreads": ox.extract_spread_line_options(event), "moneyline": ox.extract_moneyline_odds(event),
            "btts": ox.extract_btts_odds(event), "correct": ox.extract_correct_score_odds(event),
            "intervals": ox.extract_goal_interval_odds(event)}


def test_existing_extractors_unchanged_with_new_markets_on(monkeypatch):
    [off] = events(monkeypatch, "off")
    [on] = events(monkeypatch, "on")
    assert on["bookmakers"] == off["bookmakers"]
    assert _extracted(on) == _extracted(off)
    # Each leg keeps the whole event it came from (now with ``extra_markets``); everything else must match.
    as_rows = lambda legs: sorted(json.dumps({k: v for k, v in vars(leg).items() if k != "event"}, sort_keys=True,
                                             default=str) for leg in legs)
    assert as_rows(rag_cli_v2.build_candidates([on])) == as_rows(rag_cli_v2.build_candidates([off]))


def test_enrich_keeps_them_too(monkeypatch):
    monkeypatch.setenv("SPIX_NEW_MARKETS", "on")
    event = {"id": "1501", "_fixture_id": 1501, "home_team": "Arsenal", "away_team": "Chelsea", "bookmakers": []}
    with mock.patch.object(odds_provider, "_fetch_fixture_odds", return_value=(copy.deepcopy(RAW), None)):
        odds_provider.enrich_event_odds(event, "EPL")
    assert len(event["extra_markets"]) == 16
    monkeypatch.setenv("SPIX_NEW_MARKETS", "off")
    plain = {"id": "1501", "_fixture_id": 1501, "home_team": "Arsenal", "away_team": "Chelsea", "bookmakers": []}
    with mock.patch.object(odds_provider, "_fetch_fixture_odds", return_value=(copy.deepcopy(RAW), None)):
        odds_provider.enrich_event_odds(plain, "EPL")
    assert "extra_markets" not in plain
