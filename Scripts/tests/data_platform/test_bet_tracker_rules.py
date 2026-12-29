"""D143: the bet tracker's leg rules, on API-Football /fixtures answers."""
from __future__ import annotations

import pytest


def card(minute, team, player, detail="Yellow Card", extra=None):
    return {"time": {"elapsed": minute, "extra": extra}, "team": {"id": team}, "player": {"id": player},
            "type": "Card", "detail": detail}


def row(status="2H", minute=60, goals=(1, 0), fulltime=(None, None), events=(), corners=(5, 3), stats=True):
    statistics = []
    if stats:
        statistics = [{"team": {"id": 1}, "statistics": [{"type": "Corner Kicks", "value": corners[0]}]},
                      {"team": {"id": 2}, "statistics": [{"type": "Corner Kicks", "value": corners[1]}]}]
    return {"fixture": {"id": 99, "date": "2026-12-05T15:00:00+00:00", "status": {"short": status, "elapsed": minute}},
            "league": {"id": 39},
            "teams": {"home": {"id": 1, "name": "Everton"}, "away": {"id": 2, "name": "Wolves"}},
            "goals": {"home": goals[0], "away": goals[1]},
            "score": {"fulltime": {"home": fulltime[0], "away": fulltime[1]}},
            "events": list(events), "statistics": statistics}


def leg(market, side, line=None):
    return {"market": market, "side": side, "line": line}


def test_cards_use_spix_count_yellow_1_red_2_at_most_3_per_player():
    from data_platform.services.bet_tracker_rules import match_state

    events = [card(10, 1, 7), card(30, 1, 7, "Red Card"),          # second yellow: 1 + 2 = 3
              card(40, 2, 8, "Red Card"),                            # straight red: 2
              card(50, 2, 9), card(60, 2, None),                     # no player id: counts, the team's yellows have it
              card(95, 1, 10)]                                       # extra time is not counted
    state = match_state(with_cards(row(status="ET", minute=95, events=events), home=(2, 1), away=(2, 1)))
    assert state["cards"] == (3, 4)


def with_cards(answer, home, away):
    for side, (yellow, red) in zip(answer["statistics"], (home, away)):
        side["statistics"] += [{"type": "Yellow Cards", "value": yellow}, {"type": "Red Cards", "value": red}]
    return answer


def test_a_coachs_card_does_not_count():
    """The feed gives a coach's booking no player id, and the team's own total leaves it out (Aston Villa v Brentford,
    10 Oct). A real player the feed could not name is in the total (Espanyol v Getafe, 30 Nov)."""
    from data_platform.services.bet_tracker_rules import match_state

    events = [card(20, 1, 7), card(30, 1, None), card(40, 2, None), card(50, 2, None, "Red Card")]
    assert match_state(with_cards(row(events=events), home=(1, None), away=(1, 0)))["cards"] == (1, 1)
    assert match_state(row(events=events))["cards"] == (1, 0)          # the totals are not in yet
    assert match_state(row(events=events, stats=False))["cards"] == (1, 0)


def test_an_unused_substitutes_card_does_not_count():
    from data_platform.services.bet_tracker_rules import match_state

    def player(number, minutes):
        return {"player": {"id": number}, "statistics": [{"games": {"minutes": minutes}}]}

    came_on = {"time": {"elapsed": 58}, "team": {"id": 1}, "type": "subst", "player": {"id": 7}, "assist": {"id": 12}}
    events = [card(30, 1, 7), card(50, 1, 11), came_on, card(59, 1, 12), card(59, 1, 13)]
    answer = {**row(events=events), "players": [{"team": {"id": 1}, "players": [
        player(7, 58), player(11, None), player(12, None)]}]}          # 12 has just come on; 13 is not listed
    assert match_state(answer)["cards"] == (3, 0)
    nobody = {**answer, "players": [{"team": {"id": 1}, "players": [player(7, None), player(11, None)]}]}
    assert match_state(nobody)["cards"] == (4, 0)                      # no minutes at all yet: nothing to go by


def test_stoppage_time_counts_and_a_cancelled_red_comes_off():
    from data_platform.services.bet_tracker_rules import match_state

    events = [card(90, 1, 7, extra=4), card(70, 2, 8, "Red Card"),
              {"time": {"elapsed": 72}, "team": {"id": 2}, "player": {"id": 8}, "type": "Var",
               "detail": "Red card cancelled"}]
    state = match_state(row(events=events))
    assert state["cards"] == (1, 0)


def test_goals_are_the_90_minute_score_once_extra_time_starts():
    from data_platform.services.bet_tracker_rules import match_state

    assert match_state(row(status="AET", goals=(3, 2), fulltime=(2, 2)))["goals"] == (2, 2)
    assert match_state(row(status="2H", goals=(1, 0)))["goals"] == (1, 0)
    assert match_state(row(status="NS", goals=(None, None)))["goals"] == (None, None)


def test_corners_are_unknown_without_statistics_or_after_extra_time():
    from data_platform.services.bet_tracker_rules import match_state

    assert match_state(row(corners=(6, 4)))["corners"] == (6, 4)
    assert match_state(row(stats=False))["corners"] == (None, None)
    assert match_state(row(status="AET", fulltime=(1, 0)))["corners"] == (None, None)


@pytest.mark.parametrize("side,line,goals,status,expected", [
    ("over", 2.5, (2, 1), "2H", "won"),        # decided early: no later event takes a goal away
    ("over", 2.5, (1, 1), "2H", "live"),
    ("under", 2.5, (2, 1), "2H", "lost"),
    ("under", 2.5, (1, 1), "2H", "live"),
    ("over", 2.75, (2, 1), "2H", "live"),      # half won now, a 4th goal makes it a full win
    ("over", 1.75, (2, 1), "2H", "won"),
    ("under", 2.25, (1, 1), "2H", "live"),     # half lost at 2 is not final: it is still a full win at 2
    ("over", 2.5, (1, 1), "FT", "lost"),
    ("under", 2.25, (1, 1), "FT", "half_won"),
    ("over", 2.0, (1, 1), "FT", "stake_back"),
    ("over", 2.75, (2, 1), "FT", "half_won"),
    ("over", 2.25, (1, 1), "FT", "half_lost"),
])
def test_goal_lines(side, line, goals, status, expected):
    from data_platform.services.bet_tracker_rules import evaluate, match_state

    result = evaluate(leg("goals", side, line), match_state(row(status=status, goals=goals, fulltime=goals)))
    assert result["state"] == expected
    assert result["count"] == sum(goals)


def test_needed_is_what_an_over_needs_to_win():
    from data_platform.services.bet_tracker_rules import evaluate, match_state

    state = match_state(row(events=[card(10, 1, 7), card(20, 2, 8)]))
    result = evaluate(leg("cards", "over", 3.5), state)
    assert (result["state"], result["count"], result["needed"]) == ("live", 2, 4)
    assert evaluate(leg("cards", "under", 3.5), state)["needed"] is None


def test_corners_wait_for_settled_statistics_and_say_when_they_cannot_count():
    from data_platform.services.bet_tracker_rules import evaluate, match_state

    assert evaluate(leg("corners", "over", 9.5), match_state(row(corners=(6, 4))))["state"] == "won"
    final = match_state(row(status="FT", goals=(1, 0), fulltime=(1, 0), corners=(4, 4)))
    assert evaluate(leg("corners", "over", 9.5), final, settled=False)["state"] == "live"
    assert evaluate(leg("corners", "over", 9.5), final, settled=True)["state"] == "lost"
    missing = evaluate(leg("corners", "over", 9.5), match_state(row(minute=60, stats=False)))
    assert missing["state"] == "unknown" and "can't count corners" in missing["note"]


def test_statistics_missing_early_in_a_match_are_not_yet_a_problem():
    """Real Sociedad v Real Madrid, 2 Dec: the feed's statistics arrived only about 15 minutes in."""
    from data_platform.services.bet_tracker_rules import evaluate, match_state

    early = evaluate(leg("corners", "over", 9.5), match_state(row(status="1H", minute=12, stats=False)))
    assert (early["state"], early["count"], early["note"]) == ("live", None, None)
    half_time = evaluate(leg("corners", "over", 9.5), match_state(row(status="HT", minute=45, stats=False)))
    assert half_time["state"] == "unknown"


def test_btts_result_and_handicap():
    from data_platform.services.bet_tracker_rules import evaluate, match_state

    live = match_state(row(goals=(1, 1)))
    assert evaluate(leg("btts", "yes"), live)["state"] == "won"
    assert evaluate(leg("btts", "no"), live)["state"] == "lost"
    assert evaluate(leg("btts", "no"), match_state(row(goals=(1, 0))))["state"] == "live"
    assert evaluate(leg("moneyline", "home"), match_state(row(goals=(3, 0))))["state"] == "live"  # never early
    final = match_state(row(status="FT", goals=(2, 1), fulltime=(2, 1)))
    assert evaluate(leg("moneyline", "home"), final)["state"] == "won"
    assert evaluate(leg("moneyline", "draw"), final)["state"] == "lost"
    assert evaluate(leg("spreads", "home", -1.5), final)["state"] == "lost"
    assert evaluate(leg("spreads", "home", -1.0), final)["state"] == "stake_back"
    assert evaluate(leg("spreads", "away", 1.25), final)["state"] == "half_won"
    assert evaluate(leg("spreads", "away", 0.75), final)["state"] == "half_lost"


def test_not_started_postponed_and_abandoned():
    from data_platform.services.bet_tracker_rules import evaluate, match_state

    assert evaluate(leg("goals", "over", 2.5), match_state(row(status="NS", goals=(None, None))))["state"] == "waiting"
    postponed = evaluate(leg("goals", "over", 2.5), match_state(row(status="PST", goals=(None, None))))
    assert postponed["state"] == "waiting" and "postponed" in postponed["note"].lower()
    abandoned = evaluate(leg("goals", "over", 2.5), match_state(row(status="ABD", goals=(1, 0))))
    assert abandoned["state"] == "void" and abandoned["note"] == "Called off: most bookmakers void this leg."


def test_a_won_leg_reopens_when_var_takes_the_goal_back():
    from data_platform.services.bet_tracker_rules import evaluate, match_state

    assert evaluate(leg("goals", "over", 2.5), match_state(row(goals=(2, 1))))["state"] == "won"
    assert evaluate(leg("goals", "over", 2.5), match_state(row(goals=(1, 1))))["state"] == "live"


def test_labels_and_unsupported_legs():
    from data_platform.services.bet_tracker_rules import label, supported

    assert label(leg("cards", "over", 3.5), "Everton", "Wolves") == "Cards over 3.5"
    assert label(leg("goals", "under", 2.25), "Everton", "Wolves") == "Goals under 2.25"
    assert label(leg("btts", "yes"), "Everton", "Wolves") == "Both teams to score: yes"
    assert label(leg("moneyline", "draw"), "Everton", "Wolves") == "Draw"
    assert label(leg("moneyline", "away"), "Everton", "Wolves") == "Wolves to win"
    assert label(leg("spreads", "home", -1.5), "Everton", "Wolves") == "Everton -1.5"
    assert label(leg("spreads", "away", 0.25), "Everton", "Wolves") == "Wolves +0.25"
    assert supported(leg("goals", "over", 2.5))
    assert not supported(leg("goals", "over", 2.3))
    assert not supported(leg("goals", "sideways", 2.5))
    assert not supported(leg("correct_score", "2-1"))
    assert not supported(leg("spreads", "home", None))
    assert not supported(leg("goals", "over", True))


def test_an_awarded_match_has_the_owners_note():
    from data_platform.services.bet_tracker_rules import evaluate, match_state

    awarded = evaluate(leg("goals", "over", 2.5), match_state(row(status="AWD", goals=(3, 0))))
    assert awarded["state"] == "unknown"
    assert awarded["note"] == "Awarded without a full match: Spix can't settle this leg."


def halves(status, minute, goals, halftime=None, fulltime=(None, None), corners=(5, 3)):
    """A /fixtures answer with the half-time score API-Football gives once the first half is over."""
    answer = row(status=status, minute=minute, goals=goals, fulltime=fulltime, corners=corners)
    answer["score"]["halftime"] = {"home": halftime[0], "away": halftime[1]} if halftime else \
        {"home": None, "away": None}
    return answer


def state_of(market, side, line, answer, settled=True):
    from data_platform.services.bet_tracker_rules import evaluate, match_state

    return evaluate(leg(market, side, line), match_state(answer), settled=settled)["state"]


def test_first_half_leg_settles_at_half_time():
    """D158: a first-half leg is decided at half time, and the second half never changes it."""
    assert state_of("h1_goals", "under", 1.5, halves("1H", 30, (1, 0))) == "live"
    assert state_of("h1_goals", "under", 1.5, halves("HT", 45, (1, 0), halftime=(1, 0))) == "won"
    assert state_of("h1_goals", "under", 1.5, halves("2H", 80, (3, 2), halftime=(1, 0))) == "won"
    assert state_of("h1_goals", "over", 0.5, halves("1H", 20, (0, 1))) == "won"  # an Over already won
    assert state_of("h1_moneyline", "home", None, halves("1H", 40, (1, 0))) == "live"
    assert state_of("h1_moneyline", "home", None, halves("2H", 50, (1, 1), halftime=(1, 0))) == "won"
    assert state_of("h1_btts", "yes", None, halves("FT", 90, (2, 2), halftime=(2, 0), fulltime=(2, 2))) == "lost"
    assert state_of("h1_spreads", "away", 0.5, halves("HT", 45, (0, 0), halftime=(0, 0))) == "won"
    # no half-time score yet: wait while the match runs, unknown once it ends without one
    assert state_of("h1_home_goals", "over", 0.5, halves("2H", 60, (1, 0))) == "live"
    assert state_of("h1_home_goals", "over", 0.5, halves("FT", 90, (1, 0), fulltime=(1, 0))) == "unknown"


def test_second_half_leg_ignores_first_half_goals():
    assert state_of("h2_goals", "over", 0.5, halves("HT", 45, (2, 1), halftime=(2, 1))) == "live"
    assert state_of("h2_goals", "over", 0.5, halves("2H", 70, (2, 2), halftime=(2, 1))) == "won"
    assert state_of("h2_goals", "under", 1.5, halves("2H", 70, (2, 2), halftime=(2, 1))) == "live"
    assert state_of("h2_moneyline", "away", None,
                    halves("FT", 90, (2, 2), halftime=(2, 1), fulltime=(2, 2))) == "won"
    assert state_of("h2_away_goals", "under", 0.5,
                    halves("FT", 90, (2, 1), halftime=(2, 1), fulltime=(2, 1))) == "won"
    assert state_of("h2_btts", "no", None, halves("1H", 30, (1, 1))) == "live"


def test_double_chance_settles_at_full_time():
    assert state_of("double_chance", "home_draw", None, halves("2H", 85, (1, 1), halftime=(0, 1))) == "live"
    assert state_of("double_chance", "home_draw", None,
                    halves("FT", 90, (1, 1), halftime=(0, 1), fulltime=(1, 1))) == "won"
    assert state_of("double_chance", "home_away", None,
                    halves("FT", 90, (1, 1), halftime=(0, 1), fulltime=(1, 1))) == "lost"


def test_team_over_decided_early():
    assert state_of("away_goals", "over", 1.5, halves("2H", 60, (0, 2), halftime=(0, 1))) == "won"
    assert state_of("home_goals", "under", 0.5, halves("1H", 10, (1, 0))) == "lost"
    assert state_of("home_goals", "under", 0.5, halves("2H", 80, (0, 3), halftime=(0, 1))) == "live"
    assert state_of("home_corners", "over", 4.5, halves("2H", 60, (0, 0), halftime=(0, 0), corners=(5, 1))) == "won"
    assert state_of("corners_spreads", "away", 1.5,
                    halves("FT", 90, (0, 0), halftime=(0, 0), fulltime=(0, 0), corners=(5, 4)), settled=False) == "live"
    assert state_of("corners_spreads", "away", 1.5,
                    halves("FT", 90, (0, 0), halftime=(0, 0), fulltime=(0, 0), corners=(5, 4))) == "won"


def test_highest_half_waits_for_full_time():
    assert state_of("highest_half", "second", None, halves("2H", 88, (1, 3), halftime=(1, 0))) == "live"
    assert state_of("highest_half", "second", None,
                    halves("FT", 90, (1, 3), halftime=(1, 0), fulltime=(1, 3))) == "won"
    assert state_of("highest_half", "equal", None,
                    halves("FT", 90, (1, 1), halftime=(1, 0), fulltime=(1, 1))) == "won"


def test_new_markets_supported_and_labelled():
    from data_platform import new_markets
    from data_platform.services.bet_tracker_rules import label, supported

    for market, spec in new_markets.MARKETS.items():
        line = 1.5 if spec["has_line"] else None
        assert supported(leg(market, spec["sides"][0], line)), market
    assert not supported(leg("h1_goals", "over", None)) and not supported(leg("double_chance", "home", None))
    assert label(leg("h1_goals", "over", 1.5), "Everton", "Wolves") == "Over 1.5 goals in the first half"
    assert label(leg("double_chance", "home_draw", None), "Everton", "Wolves") == "Everton or draw"


def test_replay_agrees_with_grader(tmp_path):
    """The replay feeds a match minute by minute through the real tracker; every new-market leg ends as
    ``market_results.grade`` settles it on the same match."""
    from Scripts.ops import bet_tracker_replay as replay
    from Scripts.tests.test_bet_tracker_replay import match

    result = replay.replay(match(), own_goal_for_event_team=True, folder=tmp_path)
    new = [c for c in result["checks"] if c.get("new_market")]
    assert len(new) == len(replay.NEW_LEGS) and all(c["agrees"] is True for c in new)
    assert all(c["agrees"] is not False for c in result["checks"])


# The owner's list of 21 Dec (D158): card handicap (81) and team cards (82, 83), counted as bet 80 is.
def test_team_cards_over_decided_early_under_waits_for_full_time():
    two_home = [card(20, 1, 3), card(70, 1, 4)]
    assert state_of("home_cards", "over", 1.5, row(minute=70, events=two_home)) == "won"
    assert state_of("away_cards", "over", 0.5, row(minute=70, events=two_home)) == "live"  # the other team's cards
    # a late red can still come: an Under is live until full time, even with a quiet 88 minutes
    assert state_of("home_cards", "under", 2.5, row(minute=88, events=two_home)) == "live"
    assert state_of("home_cards", "under", 2.5, row(minute=90, events=two_home + [card(89, 1, 5, "Red Card")])) \
        == "lost"
    assert state_of("away_cards", "under", 1.5, row(status="FT", minute=90, fulltime=(1, 0), events=two_home)) == "won"


def test_card_handicap_settles_at_full_time_on_the_card_difference():
    events = [card(20, 1, 3), card(70, 1, 4), card(75, 2, 8)]  # home 2, away 1
    assert state_of("cards_spreads", "away", 1.5, row(minute=80, events=events)) == "live"
    assert state_of("cards_spreads", "away", 1.5, row(status="FT", minute=90, fulltime=(1, 0), events=events)) \
        == "won"
    assert state_of("cards_spreads", "home", -1.0, row(status="FT", minute=90, fulltime=(1, 0), events=events)) \
        == "stake_back"
    assert state_of("cards_spreads", "home", -0.5, row(status="FT", minute=90, fulltime=(1, 0),
                                                       events=events + [card(85, 2, 9, "Red Card")])) == "lost"


def test_card_legs_never_settle_on_goals():
    """Goals with no cards: a team cards Over is still open and the handicap level, whatever the score."""
    assert state_of("home_cards", "over", 0.5, row(minute=60, goals=(3, 0))) == "live"
    assert state_of("cards_spreads", "home", -0.5, row(status="FT", minute=90, goals=(3, 0), fulltime=(3, 0))) \
        == "lost"
