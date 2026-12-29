"""Spix's picks phase 0, task 3 (D156): a result for every market in the price table."""
from __future__ import annotations

import pytest

# Home 2-1 Away; half time 1-0; corners 6-4; cards 2+1 yellow and 0+1 red; Saka scored first and Watkins last.
MATCH = {"status": "FT", "home_goals": 2, "away_goals": 1, "ht": (1, 0), "corners": (6, 4), "cards": (2, 2),
         "first_scorer": 11, "last_scorer": 22,
         "players": [{"api_id": 11, "name": "Bukayo Saka", "side": "home", "goals": 1, "assists": 1, "shots_total": 4,
                      "shots_on": 2, "fouls_committed": 1},
                     {"api_id": 12, "name": "Kai Havertz", "side": "home", "goals": 1, "assists": 0, "shots_total": 2,
                      "shots_on": 1, "fouls_committed": 3},
                     {"api_id": 22, "name": "Ollie Watkins", "side": "away", "goals": 1, "assists": 0,
                      "shots_total": 3, "shots_on": 1, "fouls_committed": 0}]}


def g(bet_id, selection, line=None, player=None, match=MATCH):
    from data_platform.services.market_results import grade

    return grade(bet_id, selection, line, player, match)


def test_each_market_family_grades_a_known_match():
    cases = [
        ((1, "Home"), "won"), ((1, "Draw"), "lost"), ((2, "Home"), "won"), ((12, "Draw/Away"), "lost"),
        ((12, "Home/Draw"), "won"), ((5, "Over", 2.5), "won"), ((5, "Under", 2.5), "lost"),
        ((16, "Over", 1.5), "won"), ((17, "Under", 0.5), "lost"), ((8, "Yes"), "won"), ((8, "No"), "lost"),
        ((4, "Home", -1.5), "lost"), ((4, "Away", -1.5), "won"), ((9, "Draw", -1), "won"),
        ((9, "Home", -1), "lost"), ((10, "2:1"), "won"), ((10, "1:1"), "lost"), ((38, "3"), "won"),
        ((21, "Odd"), "won"), ((27, "No"), "won"), ((29, "No"), "won"), ((43, "Yes"), "won"),
        ((24, "Home/Yes"), "won"), ((25, "Home/Over 2.5"), "won"), ((49, "o/yes 2.5"), "won"),
        ((13, "Home"), "won"), ((3, "Draw"), "won"), ((6, "Over", 0.5), "won"), ((26, "Over", 1.5), "won"),
        ((7, "Home/Home"), "won"), ((31, "1:0"), "won"), ((34, "No"), "won"),
        ((45, "Over", 9.5), "won"), ((57, "Over", 5.5), "won"), ((58, "Under", 4.5), "won"),
        ((55, "Home"), "won"), ((85, "Exactly", 10), "won"),
        ((80, "Over", 3.5), "won"), ((82, "Under", 2.5), "won"), ((83, "Over", 1.5), "won"),
        ((92, "Yes", None, "Bukayo Saka"), "won"), ((92, "Yes", None, "Martin Odegaard"), "unknown"),
        ((93, "Yes", None, "Saka"), "won"), ((94, "Yes", None, "Bukayo Saka"), "lost"),
        ((93, "No Goalscorer"), "lost"), ((257, "Yes", None, "Kai Havertz"), "won"),
        ((240, "Over", 2.5, "Bukayo Saka"), "won"), ((241, "Over", 3.5, "Ollie Watkins"), "lost"),
        ((269, "Over", 1.5, "Bukayo Saka"), "won"), ((266, "Over", 1.5, "Kai Havertz"), "won"),
    ]
    for args, expected in cases:
        assert g(*args) == expected, (args, expected)


def test_push_and_void():
    assert g(5, "Over", 3) == "push" and g(16, "Under", 2) == "push" and g(4, "Home", -1) == "push"
    assert g(2, "Home", match={**MATCH, "home_goals": 1}) == "push"  # draw no bet on a draw
    postponed = {**MATCH, "status": "PST"}
    assert g(1, "Home", match=postponed) == "void" and g(92, "Yes", None, "Bukayo Saka", match=postponed) == "void"


def test_quarter_lines_split():
    assert g(5, "Over", 2.75) == "half_won"   # 2.5 won, 3 push
    assert g(5, "Over", 3.25) == "half_lost"  # 3 push, 3.5 lost
    assert g(4, "Home", -1.25) == "half_lost"  # -1 push, -1.5 lost
    assert g(4, "Away", -0.75) == "half_lost"  # away +0.75 on a one-goal defeat: +0.5 lost, +1 push


def test_unknown_market_is_left_unknown():
    assert g(999, "Home") == "unknown"
    assert g(47, "1 by 1") == "unknown"            # winning margin: not graded yet
    assert g(1, "Home", match={**MATCH, "status": "AET"}) == "unknown"  # 90-minute score not stored
    assert g(13, "Home", match={**MATCH, "ht": None}) == "unknown"     # halves unknown
    assert g(45, "Over", 9.5, match={**MATCH, "corners": None}) == "unknown"
    assert g(240, "Over", 0.5, "Ben White", match=MATCH) == "unknown"  # player not in the match's list


def test_players_match_by_full_name_or_unique_surname_without_accents():
    from data_platform.services.market_results import find_player

    players = MATCH["players"] + [{"api_id": 33, "name": "Martin Ødegaard", "side": "home"},
                                  {"api_id": 44, "name": "Ben Watkins", "side": "home"}]
    assert find_player("Martin Odegaard", players)["api_id"] == 33
    assert find_player("bukayo saka", players)["api_id"] == 11
    assert find_player("Havertz", players)["api_id"] == 12
    assert find_player("Watkins", players) is None  # two Watkins: not guessed


def test_grade_pending_writes_results_once(tmp_path):
    import sqlite3
    from data_platform.services import market_results, price_table

    path = tmp_path / "prices.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript(price_table.SCHEMA)
        db.execute("INSERT INTO built VALUES (7, '2026-12-02T19:30:00+00:00', 'x', 'x', 3)")
        db.execute("INSERT INTO built VALUES (8, '2026-12-02T19:30:00+00:00', 'x', 'x', 1)")
        db.executemany("INSERT INTO prices VALUES (?, ?, ?, ?, ?, ?, ?)",
                       [(7, 1, 1, "Home", None, None, 2.0), (7, 2, 1, "Home", None, None, 2.1),
                        (7, 1, 5, "Over", 2.5, None, 1.9), (8, 1, 1, "Home", None, None, 1.5)])
    asked = []

    def loader(ids):
        asked.append(sorted(ids))
        return {7: MATCH, 8: {**MATCH, "status": "NS"}}

    assert market_results.grade_pending(path, loader) == {"matches": 1, "results": 2}
    with sqlite3.connect(path) as db:
        found = sorted(db.execute("SELECT fixture_id, bet_id, selection, line, result FROM results").fetchall())
    assert found == [(7, 1, "Home", None, "won"), (7, 5, "Over", 2.5, "won")]
    assert market_results.grade_pending(path, loader) == {"matches": 0, "results": 0}  # 8 not finished yet
    assert asked == [[7, 8], [8]]


def event(minute, kind, detail, team, player=None, extra=None):
    return {"time": {"elapsed": minute, "extra": extra}, "type": kind, "detail": detail,
            "team": {"id": team}, "player": {"id": player}}


def test_halves_scorers_and_cards_come_from_the_events():
    from data_platform.services.market_results import from_events

    events = [event(12, "Goal", "Normal Goal", 1, 11), event(30, "Card", "Yellow Card", 2, 22),
              event(45, "Goal", "Penalty", 2, 22, extra=2), event(50, "Goal", "Missed Penalty", 1, 12),
              event(60, "Card", "Red Card", 1, 13), event(70, "Goal", "Own Goal", 1, 40),
              event(88, "Goal", "Normal Goal", 1, 12)]
    facts = from_events(events, home=1, away=2, home_goals=3, away_goals=1)
    assert facts["ht"] == (1, 1)
    assert facts["first_scorer"] == 11 and facts["last_scorer"] == 12  # the own goal is left out
    assert facts["cards"] == (2, 1)  # red 2, yellow 1


def test_only_people_who_played_are_booked():
    from data_platform.services.market_results import half_time_and_cards

    events = [event(30, "Card", "Yellow Card", 1, 11), event(60, "Card", "Yellow Card", 1),
              event(70, "Card", "Yellow Card", 2, 29), event(80, "Card", "Yellow Card", 2, 40)]
    facts = half_time_and_cards(events, home=1, away=2, home_goals=0, away_goals=0,
                                bookings={"booked": {1: (1, 0), 2: (2, 0)}, "unused": {29}})
    assert facts["cards"] == (1, 1)  # out: the home coach and the away substitute who never came on
    assert half_time_and_cards(events, home=1, away=2, home_goals=0, away_goals=0)["cards"] == (1, 2)


def test_events_that_disagree_with_the_score_give_no_halves():
    from data_platform.services.market_results import from_events

    facts = from_events([event(12, "Goal", "Normal Goal", 1, 11)], home=1, away=2, home_goals=2, away_goals=0)
    assert "ht" not in facts and "first_scorer" not in facts
    assert from_events([], home=1, away=2, home_goals=0, away_goals=0) == {"first_scorer": None,
                                                                          "last_scorer": None, "ht": (0, 0)}


def test_stored_matches_reads_score_corners_events_and_players_who_played(session_factory):
    from contextlib import nullcontext
    from datetime import datetime, timezone

    from data_platform.models import (Competition, Fixture, FixtureEvent, FixturePlayerStats, FixtureTeamStats,
                                      Player, Season, Team)
    from data_platform.services.market_results import stored_matches

    now = datetime(2026, 12, 2, 22, tzinfo=timezone.utc)
    with session_factory() as s:
        league = Competition(code="EPL", name="Premier League", api_football_id=39,
                             competition_type="domestic_league", country="England")
        s.add(league); s.flush()
        season = Season(competition_id=league.id, year=2026, label="2026/27")
        alpha, beta = Team(name="Alpha", api_football_id=1), Team(name="Beta", api_football_id=2)
        saka, bench = Player(name="B. Saka", api_football_id=11), Player(name="J. Bench", api_football_id=19)
        sub = Player(name="K. Sub", api_football_id=23)
        s.add_all([season, alpha, beta, saka, bench, sub]); s.flush()
        f = Fixture(api_football_id=501, competition_id=league.id, season_id=season.id, home_team_id=alpha.id,
                    away_team_id=beta.id, status="FT", home_goals=1, away_goals=0, kickoff_utc=now)
        s.add(f); s.flush()
        s.add_all([FixtureTeamStats(fixture_id=f.id, team_id=alpha.id, opponent_team_id=beta.id, is_home=True,
                                    corners=7, yellow_cards=1, red_cards=0),
                   FixtureTeamStats(fixture_id=f.id, team_id=beta.id, opponent_team_id=alpha.id, is_home=False,
                                    corners=2),
                   FixtureEvent(fixture_id=f.id, event_index=0, team_api_id=1, player_api_id=11, elapsed=50,
                                event_type="Goal", detail="Normal Goal", fetched_at=now,
                                raw_json=event(50, "Goal", "Normal Goal", 1, 11)),
                   *[FixtureEvent(fixture_id=f.id, event_index=index, team_api_id=1, player_api_id=player, elapsed=60,
                                  event_type="Card", detail="Yellow Card", fetched_at=now,
                                  raw_json=event(60, "Card", "Yellow Card", 1, player))
                     for index, player in ((1, 11), (2, 19), (3, None))],  # Saka, the unused substitute, the coach
                   FixturePlayerStats(fixture_id=f.id, player_id=saka.id, team_id=alpha.id, minutes=90, goals=1,
                                      assists=0, shots_total=3, shots_on=2, fouls_committed=1),
                   FixturePlayerStats(fixture_id=f.id, player_id=bench.id, team_id=alpha.id, minutes=None),
                   FixturePlayerStats(fixture_id=f.id, player_id=sub.id, team_id=beta.id, minutes=20)])
        s.commit()
    found = stored_matches([501, 777], session_factory=session_factory, gate=nullcontext)
    assert list(found) == [501]
    match = found[501]
    assert (match["status"], match["home_goals"], match["corners"], match["ht"]) == ("FT", 1, (7, 2), (0, 0))
    assert match["first_scorer"] == 11 and match["cards"] == (1, 0)
    assert match["players"] == [{"api_id": 11, "name": "B. Saka", "side": "home", "goals": 1, "assists": 0,
                                 "shots_total": 3, "shots_on": 2, "fouls_committed": 1},
                                {"api_id": 23, "name": "K. Sub", "side": "away", "goals": 0, "assists": 0,
                                 "shots_total": 0, "shots_on": 0, "fouls_committed": 0}]  # the API leaves zeros empty


def test_card_results_are_graded_again_and_nothing_else_moves(tmp_path):
    import sqlite3

    from data_platform.services import market_results, price_table

    path = tmp_path / "p.sqlite3"
    with sqlite3.connect(path) as db:
        db.executescript(price_table.SCHEMA + market_results.SCHEMA)
        db.executemany("INSERT INTO results VALUES (?, ?, ?, ?, ?, ?)", [
            (501, 80, "Over", 3.5, None, "won"), (501, 80, "Under", 3.5, None, "lost"),
            (501, 82, "Over", 1.5, None, "won"), (501, 5, "Over", 2.5, None, "lost"),
            (501, 81, "Home", -0.5, None, "unknown"),
            (502, 80, "Over", 3.5, None, "won")])
        db.executemany("INSERT INTO graded VALUES (?, 'FT', 'then', 4, 0)", [(501,), (502,)])
    match = {"status": "FT", "home_goals": 1, "away_goals": 0, "cards": (2, 1)}
    counts = market_results.regrade_cards(path, lambda ids: {501: match, 502: {**match, "cards": None}})
    assert counts == {"matches": 2, "checked": 4, "changed": 2, "matches_changed": 1, "left": 1}
    with sqlite3.connect(path) as db:
        rows = db.execute("SELECT fixture_id, bet_id, selection, result FROM results ORDER BY fixture_id, bet_id, "
                          "selection").fetchall()
        assert db.execute("SELECT DISTINCT graded_at FROM graded").fetchall() == [("then",)]
    assert rows == [(501, 5, "Over", "lost"), (501, 80, "Over", "lost"), (501, 80, "Under", "won"),
                    (501, 81, "Home", "unknown"), (501, 82, "Over", "won"), (502, 80, "Over", "won")]  # no count for 502: its grades stay
    assert market_results.regrade_cards(path, lambda ids: {501: match})["changed"] == 0


def test_the_command_grades_with_the_gated_loader_and_a_failure_is_a_warning(tmp_path, monkeypatch, capsys):
    from data_platform import cli
    from data_platform.services import market_results

    calls = []
    monkeypatch.setattr(market_results, "grade_pending",
                        lambda path, loader: calls.append(path) or {"matches": 3, "results": 120})
    assert cli.main(["market-results", "--out", str(tmp_path / "p.sqlite3")]) == 0
    assert calls == [tmp_path / "p.sqlite3"]
    assert "3 matches graded, 120 results" in capsys.readouterr().out
    monkeypatch.setattr(market_results, "grade_pending", lambda path, loader: 1 / 0)
    assert cli.main(["market-results", "--out", str(tmp_path / "p.sqlite3")]) == 1



# Owner's list of 21 Dec (D158): the card handicap (bet 81) and team cards (82, 83), on Spix's count (yellow 1, red 2).
def test_card_handicap_graded_on_the_card_difference():
    match = {**MATCH, "cards": (4, 2)}
    assert g(81, "Home", -1.5, None, match) == "won"  # 4 - 2 = 2 > 1.5
    assert g(81, "Away", -1.5, None, match) == "lost"  # the away side gets +1.5: 2 + 1.5 < 4
    assert g(81, "Home", -2.0, None, match) == "push" and g(81, "Away", -2.0, None, match) == "push"
    assert g(81, "Away", 0.5, None, match) == "lost"
    assert g(81, "Home", -0.5, None, {**MATCH, "cards": None}) == "unknown"


def test_team_cards_count_a_red_as_two():
    match = {**MATCH, "cards": (3, 1)}  # home: one yellow and one straight red
    assert g(82, "Over", 2.5, None, match) == "won"
    assert g(83, "Under", 1.5, None, match) == "won"
