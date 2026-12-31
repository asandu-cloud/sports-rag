"""Spix's picks phase 0, task 4 (D156): each match as it stood before kickoff."""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone

KICKOFF = "2026-12-02T19:30:00+00:00"
NOW = datetime(2026, 12, 3, 9, tzinfo=timezone.utc)


def price_file(tmp_path, fixtures=((7, KICKOFF),)):
    from data_platform.services import price_table

    path = tmp_path / "prices.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript(price_table.SCHEMA)
        db.executemany("INSERT INTO built VALUES (?, ?, 'x', 'x', 0)", fixtures)
    return path


def card(event_id=7, evaluated="2026-12-02T17:00:00+00:00"):
    return {"id": 9209, "fixture": {"event_id": str(event_id), "league": "EPL", "kickoff": "2026-12-02T19:30:00Z"},
            "metrics": {"projected_total_goals": 2.5}, "fair_prices": {"lines": []},
            "recommendations": {"most_likely": [{"market": "goals", "side": "over", "line": 1.5, "chance": 0.74}],
                                "value": [], "markets": [{"market": "goals", "options": []}]},
            "provenance": {"evaluated_at": evaluated}, "created_at": "2026-12-02T17:00:01"}


def lineup_file(tmp_path, versions):
    path = tmp_path / "lineups.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE lineups (event_id TEXT, version INTEGER, seen_at TEXT, kickoff_utc TEXT, "
                   "status_short TEXT, home_team_id INTEGER, away_team_id INTEGER, sides_json TEXT)")
        db.executemany("INSERT INTO lineups VALUES ('7', ?, ?, ?, 'NS', 1, 2, ?)",
                       [(n, seen, KICKOFF, json.dumps(sides)) for n, (seen, sides) in enumerate(versions, 1)])
    return path


def fixtures(ids):
    return {i: {"league": "EPL", "home_id": 1, "away_id": 2, "referee": "M. Oliver"} for i in ids}


def rows(path):
    with sqlite3.connect(path) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute("SELECT * FROM matches ORDER BY fixture_id")]


def test_last_read_before_kickoff_is_taken(tmp_path):
    from data_platform.services import match_before_kickoff

    path, asked = price_file(tmp_path), []
    loader = lambda days, now: asked.append(days) or [card()]  # noqa: E731
    counts = match_before_kickoff.build(path, load_cards=loader, load_fixtures=fixtures,
                                        lineups_path=tmp_path / "none.sqlite3", now=NOW)
    assert counts == {"matches": 1, "with_read": 1, "with_lineups": 0}
    assert asked == [[date(2026, 12, 2)]]
    found = rows(path)[0]
    assert (found["league"], found["home_id"], found["away_id"], found["referee"]) == ("EPL", 1, 2, "M. Oliver")
    assert (found["last_read_id"], found["last_read_at"]) == (9209, "2026-12-02T17:00:00+00:00")
    assert json.loads(found["most_likely_json"])[0]["chance"] == 0.74
    assert json.loads(found["figures_json"])["metrics"] == {"projected_total_goals": 2.5}
    assert json.loads(found["markets_json"]) == [{"market": "goals", "options": []}]


def test_a_read_after_kickoff_is_left_out(tmp_path):
    from data_platform.services import match_before_kickoff

    path = price_file(tmp_path)
    match_before_kickoff.build(path, load_cards=lambda days, now: [card(evaluated="2026-12-02T19:45:00+00:00")],
                               load_fixtures=fixtures, lineups_path=tmp_path / "none.sqlite3", now=NOW)
    assert rows(path)[0]["last_read_id"] is None


def test_lineup_after_kickoff_is_left_out(tmp_path):
    from data_platform.services import match_before_kickoff

    path = price_file(tmp_path)
    lineups = lineup_file(tmp_path, [("2026-12-02T18:31:00+00:00", {"home": ["A"]}),
                                     ("2026-12-02T19:10:00+00:00", {"home": ["B"]}),
                                     ("2026-12-02T19:40:00+00:00", {"home": ["C"]})])
    counts = match_before_kickoff.build(path, load_cards=lambda days, now: [], load_fixtures=fixtures,
                                        lineups_path=lineups, now=NOW)
    found = rows(path)[0]
    assert counts["with_lineups"] == 1
    assert found["lineups_named_at"] == "2026-12-02T18:31:00+00:00"  # first named
    assert json.loads(found["sides_json"]) == {"home": ["B"]}  # the last version before kickoff


def test_a_match_is_written_once_and_future_matches_wait(tmp_path):
    from data_platform.services import match_before_kickoff

    path = price_file(tmp_path, fixtures=((7, KICKOFF), (8, "2026-12-03T20:00:00+00:00")))
    calls = []
    loader = lambda days, now: calls.append(days) or [card()]  # noqa: E731
    args = dict(load_cards=loader, load_fixtures=fixtures, lineups_path=tmp_path / "none.sqlite3", now=NOW)
    assert match_before_kickoff.build(path, **args)["matches"] == 1
    assert match_before_kickoff.build(path, **args)["matches"] == 0
    assert calls == [[date(2026, 12, 2)]]
    assert [r["fixture_id"] for r in rows(path)] == [7]


def test_stored_fixtures_reads_league_teams_and_referee(session_factory):
    from contextlib import nullcontext

    from data_platform.models import Competition, Fixture, Season, Team
    from data_platform.services.match_before_kickoff import stored_fixtures

    with session_factory() as s:
        league = Competition(code="EPL", name="Premier League", api_football_id=39,
                             competition_type="domestic_league", country="England")
        s.add(league); s.flush()
        season = Season(competition_id=league.id, year=2026, label="2026/27")
        alpha, beta = Team(name="Alpha", api_football_id=40), Team(name="Beta", api_football_id=50)
        s.add_all([season, alpha, beta]); s.flush()
        s.add(Fixture(api_football_id=501, competition_id=league.id, season_id=season.id, home_team_id=alpha.id,
                      away_team_id=beta.id, status="FT", referee="M. Oliver, England"))
        s.commit()
    assert stored_fixtures([501, 9], session_factory=session_factory, gate=nullcontext) == {
        501: {"league": "EPL", "home_id": 40, "away_id": 50, "referee": "M. Oliver, England"}}


def test_the_command_uses_the_gated_loaders_and_a_failure_is_a_warning(tmp_path, monkeypatch, capsys):
    from data_platform import cli
    from data_platform.services import match_before_kickoff

    calls = []
    monkeypatch.setattr(match_before_kickoff, "build", lambda path, **kw: calls.append((path, sorted(kw))) or
                        {"matches": 4, "with_read": 3, "with_lineups": 2})
    assert cli.main(["match-before-kickoff", "--out", str(tmp_path / "p.sqlite3")]) == 0
    assert calls == [(tmp_path / "p.sqlite3", ["load_cards", "load_fixtures"])]
    assert "4 matches added (3 with the read shown at kickoff, 2 with line-ups)" in capsys.readouterr().out
    monkeypatch.setattr(match_before_kickoff, "build", lambda path, **kw: 1 / 0)
    assert cli.main(["match-before-kickoff", "--out", str(tmp_path / "p.sqlite3")]) == 1


def test_the_hidden_record_is_kept_and_an_old_table_gains_its_column(tmp_path):
    """D181: a file written before the column gets it, and a card without a hidden record leaves it empty."""
    from data_platform.services import match_before_kickoff

    path = price_file(tmp_path, ((7, KICKOFF), (8, KICKOFF)))
    with sqlite3.connect(path) as db:
        db.executescript(match_before_kickoff.SCHEMA)
        db.execute("ALTER TABLE matches DROP COLUMN shadow_json")
    kept = {"shown": [], "reasoned": [{"market": "goals", "side": "under", "line": 2.5}]}
    match_before_kickoff.build(path, load_cards=lambda days, now: [{**card(7), "shadow": kept}, card(8)], load_fixtures=fixtures,
                               lineups_path=tmp_path / "none.sqlite3", now=NOW)
    assert [json.loads(r["shadow_json"]) if r["shadow_json"] else None for r in rows(path)] == [kept, None]
