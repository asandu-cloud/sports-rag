"""The Research Area's minutes, saves, team shots, club matches and rest days (D174)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from data_platform.services.research_events import match_events

HOME, AWAY = 1, 2


def event(minute, kind, detail, team, player=None, *, extra=None, assist=None, comments=None):
    return {"elapsed": minute, "extra": extra, "event_type": kind, "detail": detail, "team_api_id": team,
            "player_api_id": player, "assist_api_id": assist, "comments": comments}


def goal(minute, team, player=None, detail="Normal Goal", **more):
    return event(minute, "Goal", detail, team, player, **more)


def card(minute, team, player=None, detail="Yellow Card", **more):
    return event(minute, "Card", detail, team, player, **more)


def read(events, score=(0, 0), cards=(0, 0), **more):
    return match_events(events, home=HOME, away=AWAY, score=score, cards=cards, **more)


def colours(found):
    return [(c["minute"], c["colour"], c["player"]) for c in found["cards"]]


def test_goals_in_match_order_with_their_kind():
    found = read([goal(90, HOME, 11, extra=3), goal(12, AWAY, 21, "Penalty"), goal(90, HOME, 12, assist=11),
                  goal(50, HOME, 29, "Own Goal")], score=(3, 1))
    assert found["goals"] == [
        {"minute": 12, "extra": None, "side": "away", "kind": "penalty", "player": 21, "assist": None},
        {"minute": 50, "extra": None, "side": "home", "kind": "own_goal", "player": 29, "assist": None},  # counted for
        {"minute": 90, "extra": None, "side": "home", "kind": None, "player": 12, "assist": 11},
        {"minute": 90, "extra": 3, "side": "home", "kind": None, "player": 11, "assist": None}]


def test_missed_penalties_are_not_goals_and_shootouts_are_left_out():
    found = read([goal(30, HOME, 11, "Missed Penalty"), goal(120, HOME, 12, "Penalty", comments="Penalty Shootout"),
                  goal(120, AWAY, 22, "Missed Penalty", comments="Penalty Shootout")])
    assert found["goals"] == []
    assert found["missed_penalties"] == [{"minute": 30, "extra": None, "side": "home", "player": 11}]


def test_null_without_events_or_when_the_goals_do_not_add_up():
    assert read([]) is None
    assert read([goal(10, HOME, 11)], score=(1, 1)) is None
    assert read([goal(10, 999, 11)], score=(1, 0)) is None  # a team that is not playing
    assert read([goal(None, HOME, 11)], score=(1, 0)) is None  # no minute to place it by


def test_a_second_yellow_is_one_red_unless_the_total_counts_the_yellows():
    """API-Football's team totals count a second yellow's sending-off as two cards or three, without a rule; the list
    is the one that adds up to the total the page shows."""
    sent_off = [card(20, HOME, 7), card(60, HOME, 7), card(60, HOME, 7, "Red Card"), card(70, HOME, 8)]
    assert colours(read(sent_off, cards=(2, 0))) == [(60, "red", 7), (70, "yellow", 8)]
    assert colours(read(sent_off, cards=(3, 0))) == [(20, "yellow", 7), (60, "red", 7), (70, "yellow", 8)]
    assert colours(read(sent_off, cards=(4, 0))) == [(20, "yellow", 7), (60, "yellow", 7), (60, "red", 7),
                                                     (70, "yellow", 8)]
    assert read(sent_off, cards=(5, 0))["cards"] is None
    straight = [card(20, HOME, 7), card(60, HOME, 7, "Red Card")]
    assert len(read(straight, cards=(2, 0))["cards"]) == 2 and len(read(straight, cards=(1, 0))["cards"]) == 1


def test_a_card_without_a_player_counts_only_when_the_total_has_it():
    events = [card(20, HOME, 7), card(80, HOME)]
    assert len(read(events, cards=(1, 0))["cards"]) == 1  # a coach
    assert colours(read(events, cards=(2, 0)))[1] == (80, "yellow", None)  # a player the feed could not name


def test_a_cancelled_red_is_not_a_card():
    events = [card(30, AWAY, 9, "Red Card"), event(32, "Var", "Red card cancelled", AWAY, 9)]
    assert read(events)["cards"] == []


def test_cards_are_null_when_a_side_is_unknown_or_a_minute_is_missing():
    assert read([card(20, HOME, 7)], cards=(1, None))["cards"] is None
    assert read([card(-5, HOME, 7)], cards=(1, 0))["cards"] is None  # the feed's "not known"
    assert read([card(20, HOME, 7)], cards=(1, 0), own=(7, 0))["cards"] is None  # the player's own total says none
    assert len(read([card(20, HOME, 7)], cards=(1, 0), own=(7, 1))["cards"]) == 1


# On a small database -------------------------------------------------------------------------------------------------

NOW = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)


@pytest.fixture
def world(session_factory):
    """Alpha's league season: three finished matches (one without events), a cup match, and two to come. Keeper (100)
    plays all; the second match has two keepers. Mover (300) joined from Beta."""
    from data_platform.models import (Competition, Fixture, FixtureEvent, FixturePlayerStats, FixtureTeamStats, Player,
                                      Season, Team)

    with session_factory() as s:
        league = Competition(code="EPL", name="Premier League", api_football_id=39, competition_type="domestic_league",
                             country="England")
        cup = Competition(code="UCL", name="Champions League", api_football_id=2, competition_type="continental_cup",
                          country="World")
        s.add_all([league, cup]); s.flush()
        season, cup_season = (Season(competition_id=c.id, year=2026, label="2026/27") for c in (league, cup))
        alpha, beta, gamma = (Team(name=n, api_football_id=i) for n, i in (("Alpha", 1), ("Beta", 2), ("Gamma", 3)))
        people = {i: Player(name=f"P{i}", api_football_id=i) for i in (100, 101, 200, 300)}
        s.add_all([season, cup_season, alpha, beta, gamma, *people.values()]); s.flush()
        ids = {"alpha": alpha.id, "beta": beta.id, **{i: p.id for i, p in people.items()}}

        def match(number, day, home, away, score=None, tournament=season, referee="M. Oliver", status=None):
            f = Fixture(api_football_id=number, competition_id=tournament.competition_id, season_id=tournament.id,
                        home_team_id=home.id, away_team_id=away.id, status=status or ("FT" if score else "NS"),
                        kickoff_utc=datetime(2026, 12, day, 15, tzinfo=timezone.utc), referee=referee,
                        round="Regular Season - 1" if tournament is season else "League Stage - 1",
                        home_goals=score and score[0], away_goals=score and score[1])
            s.add(f); s.flush()
            return f

        def stats(f, host, guest, **sides):
            for team, other, at in ((host, guest, "home"), (guest, host, "away")):
                s.add(FixtureTeamStats(fixture_id=f.id, team_id=team.id, opponent_team_id=other.id, is_home=at == "home",
                                       fouls_committed=9, **sides[at]))

        def played(f, team, player, position="G", minutes=90, **counts):
            s.add(FixturePlayerStats(fixture_id=f.id, player_id=people[player].id, team_id=team.id, position=position,
                                     minutes=minutes, substitute=minutes < 60, **counts))

        def happened(f, *events):
            s.add_all([FixtureEvent(fixture_id=f.id, event_index=n, fetched_at=NOW, raw_json={}, **e)
                       for n, e in enumerate(events)])
        one, two, three = match(1, 1, alpha, beta, (1, 0)), match(2, 6, beta, alpha, (0, 0)), match(3, 13, alpha, gamma, (2, 2))
        cup_match = match(4, 18, alpha, gamma, (0, 0), cup_season)
        match(5, 21, beta, alpha); match(6, 23, alpha, gamma); match(7, 19, alpha, beta, status="PST")
        stats(one, alpha, beta, home=dict(shots_total=14, goalkeeper_saves=3, yellow_cards=1, red_cards=None),
              away=dict(shots_total=5, goalkeeper_saves=6, yellow_cards=None, red_cards=None))
        stats(two, beta, alpha, home=dict(shots_total=8, goalkeeper_saves=1), away=dict(shots_total=6, goalkeeper_saves=4))
        stats(three, alpha, gamma, home=dict(shots_total=9, goalkeeper_saves=None), away=dict(shots_total=7))
        happened(one, goal(33, 1, 200), card(70, 1, 200), card(80, 2))  # Beta's coach
        happened(two, card(10, 1, 200))  # the totals say no card
        played(one, alpha, 100); played(two, alpha, 100, minutes=45); played(two, alpha, 101, minutes=45)
        played(three, alpha, 100); played(cup_match, alpha, 100)
        played(one, alpha, 200, "F", goals=1, yellow_cards=1, shots_total=4); played(three, alpha, 200, "F")
        played(one, beta, 300, "M"); played(three, alpha, 300, "M")
        s.commit()
    ids["factory"] = session_factory
    return ids


def profile(world, kind, key):
    from data_platform.repositories.research import ResearchRepository
    from data_platform.services.research_profiles import ResearchProfileService

    return ResearchProfileService(ResearchRepository(world["factory"])).profile(kind, key, season=2026,
                                                                               **({} if kind == "referee" else
                                                                                  {"competition": "EPL"}))


def test_every_profile_kind_carries_the_events(world):
    from data_platform.services.research_profiles import raw_referee_key, referee_aliases
    from data_platform.repositories.research import ResearchRepository

    first, second, third = [m["events"] for m in profile(world, "team", world["alpha"])["match_log"]]
    assert [(g["minute"], g["side"], g["player"]) for g in first["goals"]] == [(33, "home", 200)]
    assert colours(first) == [(70, "yellow", 200)]
    assert second["goals"] == [] and second["cards"] is None and third is None
    assert [m["events"] for m in profile(world, "player", world[200])["match_log"]] == [first, None]
    with world["factory"]() as s:
        from data_platform.models import ResearchRefereeAlias
        s.add_all([ResearchRefereeAlias(**row) for row in referee_aliases(["M. Oliver"])]) ; s.commit()
    log = profile(world, "referee", raw_referee_key("M. Oliver"))["match_log"]
    assert [m["events"] for m in log][:3] == [first, second, None]


def test_goalkeepers_saves_only_when_one_keeper_played(world):
    log = profile(world, "player", world[100])["match_log"]
    assert [m["values"]["saves"] for m in log] == [3, None, 0]  # two keepers in the second; none stored in the third
    assert [m["values"]["team_shots"] for m in log] == [14, 6, 9]
    assert [m["values"]["saves"] for m in profile(world, "player", world[200])["match_log"]] == [None, None]


def test_club_matches_run_from_the_first_appearance(world):
    assert profile(world, "player", world[100])["club_matches"] == 3  # the league's three, not the cup's
    assert profile(world, "player", world[300])["club_matches"] is None  # two clubs in this competition


def test_rest_days_count_every_competition_and_matches_still_to_come(world):
    from data_platform.repositories.research import ResearchRepository
    from data_platform.services.research_next import ResearchNextService
    from data_platform.services.research_upcoming import ResearchUpcomingService

    given = dict(load_read=lambda _: None, now=lambda: NOW, outlook_hours=48)
    repo = ResearchRepository(world["factory"])
    first, second = ResearchUpcomingService(repo, **given).team(world["alpha"], limit=3)["matches"]
    assert first["event_id"] == "5" and first["rest"] == {"home": None, "away": 3}  # Beta 15 days ago; Alpha's cup night
    assert second["rest"] == {"home": 2, "away": 5}  # after the match on the 21st, which is still to come
    assert ResearchNextService(repo, **given).player(world[100])["match"]["rest"] == first["rest"]


def test_the_match_pages_last_matches_carry_the_events(world):
    from data_platform.repositories.research import ResearchRepository
    from data_platform.services.research_match import ResearchMatchService

    found = ResearchMatchService(ResearchRepository(world["factory"]), load_read=lambda _: None, now=lambda: NOW,
                                 outlook_hours=48).match("5")
    log = found["teams"]["away"]["last_matches"]
    assert [m["event_id"] for m in log] == ["1", "2", "3", "4"]
    assert [g["minute"] for g in log[0]["events"]["goals"]] == [33] and log[2]["events"] is None


def test_a_quiet_match_with_only_substitutions_has_empty_lists_not_null(world):
    from data_platform.models import Fixture, FixtureEvent
    from sqlalchemy import select

    with world["factory"]() as s:
        cup = s.scalar(select(Fixture.id).where(Fixture.api_football_id == 4))
        s.add(FixtureEvent(fixture_id=cup, event_index=0, event_type="subst", detail="Substitution 1", team_api_id=1,
                           elapsed=60, fetched_at=NOW, raw_json={}))
        s.commit()
    from data_platform.repositories.research import ResearchRepository
    from data_platform.services.research_events import log_events
    from data_platform.services.research_profiles import team_card_totals
    repo = ResearchRepository(world["factory"])
    with world["factory"]() as s:
        recent = repo.team_recent(s, world["alpha"], before=NOW, limit=1)
        found = log_events(repo, s, recent, team_card_totals)
    assert found[cup] == {"goals": [], "missed_penalties": [], "cards": None}  # no statistics: the cards stay unknown
