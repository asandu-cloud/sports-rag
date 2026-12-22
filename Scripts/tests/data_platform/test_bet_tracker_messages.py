"""D143: what the bet tracker says, to whom and when."""
from __future__ import annotations

import re
from datetime import datetime, timezone

NOW = datetime(2026, 12, 5, 16, 58, tzinfo=timezone.utc)


def leg(id=1, market="cards", side="over", line=3.5, label="Cards over 3.5", state="live", count=2, needed=4,
        minute=58, status="2H", score=(1, 0), event="99", home="Everton", away="Wolves",
        kickoff="2026-12-05T15:00:00+00:00", note=None, cards=None):
    return {"id": id, "event_id": event, "home_team": home, "away_team": away, "kickoff": kickoff, "market": market,
            "side": side, "line": line, "label": label, "state": state, "count": count, "needed": needed,
            "minute": minute, "match_status": status, "score": {"home": score[0], "away": score[1]}, "note": note,
            **({"cards": list(cards)} if cards is not None else {})}


def bet(*legs, name="Saturday cards"):
    return {"id": 7, "name": name, "legs": list(legs)}


def kinds(messages):
    return [message["kind"] for message in messages]


def test_a_count_moving_is_news_only_for_every_update():
    from data_platform.services.bet_tracker_messages import compose

    before, after = bet(leg(count=2)), bet(leg(count=3, minute=61))
    assert compose(before, after, mode="decisions") == []
    [message] = compose(before, after, mode="every")
    assert message["kind"] == "progress" and message["level"] == "progress"
    assert "3 of 4" in message["text"] and "61'" in message["text"] and "Everton v Wolves" in message["text"]


def test_an_early_win_is_a_decision():
    from data_platform.services.bet_tracker_messages import compose

    [message] = compose(bet(leg(count=3)), bet(leg(count=4, state="won", minute=74)), mode="decisions")
    assert message["kind"] == "won"
    assert "Leg won" in message["text"] and "whatever happens next" in message["text"]
    assert "Spix's count" in message["text"]  # cards say whose count it is


def test_full_time_lists_the_match_and_the_bet_finishing_follows():
    from data_platform.services.bet_tracker_messages import compose

    before = bet(leg(count=4, state="won"), leg(id=2, market="goals", side="under", label="Goals under 3.5",
                                                     count=1, needed=None))
    after = bet(leg(count=5, state="won", status="FT", minute=90),
                leg(id=2, market="goals", side="under", label="Goals under 3.5", count=1, needed=None,
                    state="won", status="FT", minute=90))
    messages = compose(before, after, mode="decisions", finished=True)
    assert kinds(messages) == ["full_time", "finished"]
    assert "Full time" in messages[0]["text"] and "1–0" in messages[0]["text"]
    assert "Goals under 3.5" in messages[0]["text"]
    assert "2 of 2 legs won" in messages[1]["text"]


def test_a_reopened_leg_brings_a_correction():
    from data_platform.services.bet_tracker_messages import compose

    [message] = compose(bet(leg(market="goals", side="over", line=2.5, label="Goals over 2.5", count=3,
                                state="won", needed=3, score=(2, 1))),
                        bet(leg(market="goals", side="over", line=2.5, label="Goals over 2.5", count=2,
                                needed=3, score=(1, 1))), mode="decisions")
    assert message["kind"] == "correction" and "Correction" in message["text"]


def test_a_count_going_down_is_corrected_for_every_update_only():
    from data_platform.services.bet_tracker_messages import compose

    assert compose(bet(leg(count=3)), bet(leg(count=2)), mode="decisions") == []
    assert kinds(compose(bet(leg(count=3)), bet(leg(count=2)), mode="every")) == ["correction"]


def test_cant_follow_is_said_once():
    from data_platform.services.bet_tracker_messages import compose

    note = "Spix can't count corners for this match."
    before = bet(leg(market="corners", label="Corners over 9.5", state="waiting", count=None))
    after = bet(leg(market="corners", label="Corners over 9.5", state="unknown", count=None, note=note))
    [message] = compose(before, after, mode="decisions")
    assert message["kind"] == "cant_follow" and note in message["text"]
    assert compose(after, after, mode="decisions") == []


def test_messages_never_carry_money_or_another_bet():
    from data_platform.services.bet_tracker_messages import compose, live_text

    before = bet(leg(count=3), leg(id=2, market="moneyline", side="home", label="Everton to win", count=1,
                                   needed=None))
    after = bet(leg(count=4, state="won", status="FT"), leg(id=2, market="moneyline", side="home",
                                                           label="Everton to win", count=1, needed=None,
                                                           state="won", status="FT"))
    texts = [m["text"] for m in compose(before, after, mode="every", finished=True)] + [live_text(after, now=NOW)]
    for text in texts:
        assert not re.search(r"odds|price|cash.?out|bookmaker|unlucky|so close|bet again|[€$£]", text, re.I), text


def test_the_live_message_lists_every_leg():
    from data_platform.services.bet_tracker_messages import live_text

    text = live_text(bet(leg(count=2), leg(id=2, market="goals", side="under", label="Goals under 3.5", count=1,
                                           needed=None, state="won"),
                         leg(id=3, market="corners", label="Corners over 9.5", state="waiting", count=None,
                             minute=None, status="NS", event="100", home="Fulham", away="Brentford",
                             kickoff="2026-12-05T17:30:00+00:00")), now=NOW)
    lines = text.splitlines()
    assert lines[0] == "Saturday cards · live"
    assert "Cards over 3.5 · Everton v Wolves · 2 of 4 · 58'" in lines[1]
    assert lines[2].startswith("✓") and "Goals under 3.5" in lines[2]
    assert "Fulham v Brentford · 17:30" in lines[3]  # kickoff in London time
    assert lines[-1] == "Updated 16:58"


def test_hold_and_summary():
    from data_platform.services.bet_tracker_messages import quiet_now, summary_text

    settings = {"mode": "decisions", "quiet_from": "23:00", "quiet_to": "08:00", "paused_until": None}
    assert quiet_now(settings, datetime(2026, 12, 5, 23, 30, tzinfo=timezone.utc))
    assert not quiet_now(settings, datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc))
    paused = {**settings, "quiet_from": None, "paused_until": "2026-12-05T18:00:00+00:00"}
    assert quiet_now(paused, NOW) and not quiet_now(paused, datetime(2026, 12, 5, 18, 1, tzinfo=timezone.utc))
    text = summary_text([{"kind": "won"}, {"kind": "won"}, {"kind": "lost"}, {"kind": "full_time"}])
    assert "2 legs won" in text and "1 lost" in text and "/bets" in text


def test_a_handicap_or_result_moving_against_the_side_is_not_a_correction():
    from data_platform.services.bet_tracker_messages import compose

    away = dict(market="spreads", side="away", line=0.25, label="Wolves +0.25", needed=None)
    messages = compose(bet(leg(**away, count=0, score=(0, 0))), bet(leg(**away, count=-1, score=(1, 0))),
                       mode="every")
    assert [m["kind"] for m in messages] == ["progress"]


def test_total_cards_messages_are_unchanged():
    from data_platform.services.bet_tracker_messages import compose

    [progress] = compose(bet(leg(count=2)), bet(leg(count=3, minute=61)), mode="every")
    assert progress["text"] == "Cards over 3.5 · Everton v Wolves, 61'\n3 of 4 on Spix's count. 1 more needed."
    [won] = compose(bet(leg(count=3)), bet(leg(count=4, state="won", minute=74)), mode="decisions")
    assert won["text"] == ("✓ Leg won · Everton v Wolves, 74'\n"
                           "Cards over 3.5: 4 cards on Spix's count. This leg is won whatever happens next.")


def test_team_cards_say_the_team_its_count_and_what_is_still_needed():
    from data_platform.services.bet_tracker_messages import compose

    home = dict(market="home_cards", side="over", line=2.5, label="Everton over 2.5 cards", needed=3)
    [progress] = compose(bet(leg(**home, count=1)), bet(leg(**home, count=2, minute=61)), mode="every")
    assert progress["text"] == "Everton over 2.5 cards · Everton v Wolves, 61'\nEverton 2 cards on Spix's count. 1 more needed."
    away = dict(market="away_cards", side="under", line=1.5, label="Wolves under 1.5 cards", needed=None)
    [lost] = compose(bet(leg(**away, count=1)), bet(leg(**away, count=2, state="lost", minute=70)), mode="decisions")
    assert lost["kind"] == "lost"
    assert "Wolves under 1.5 cards: Wolves 2 cards on Spix's count. This leg is lost" in lost["text"]
    [down] = compose(bet(leg(**away, count=1)), bet(leg(**away, count=0)), mode="every")
    assert down["kind"] == "correction" and "Wolves 0 cards on Spix's count" in down["text"]


def test_the_cards_handicap_shows_both_teams_counts_and_nothing_needed():
    from data_platform.services.bet_tracker_messages import compose, live_text

    spread = dict(market="cards_spreads", side="home", line=-0.5, label="Everton −0.5 cards", needed=None)
    [progress] = compose(bet(leg(**spread, count=0, cards=(2, 2))), bet(leg(**spread, count=1, cards=(3, 2))),
                         mode="every")
    assert progress["text"] == "Everton −0.5 cards · Everton v Wolves, 58'\nEverton 3, Wolves 2 cards on Spix's count."
    assert "needed" not in progress["text"]
    # the other team's card moves the count against the side: news, not a correction
    [against] = compose(bet(leg(**spread, count=1, cards=(3, 2))), bet(leg(**spread, count=0, cards=(3, 3))),
                        mode="every")
    assert against["kind"] == "progress" and "Everton 3, Wolves 3 cards on Spix's count." in against["text"]
    [taken_back] = compose(bet(leg(**spread, count=1, cards=(3, 2))), bet(leg(**spread, count=0, cards=(2, 2))),
                           mode="every")
    assert taken_back["kind"] == "correction" and "back to Everton 2, Wolves 2 cards" in taken_back["text"]
    finished = dict(spread, state="won", status="FT", minute=90)
    messages = compose(bet(leg(**spread, count=1, cards=(3, 2))), bet(leg(**finished, count=1, cards=(3, 2))),
                       mode="decisions")
    assert "✓ Everton −0.5 cards (3–2)" in messages[0]["text"]
    assert "Everton 3, Wolves 2 cards" in live_text(bet(leg(**spread, count=1, cards=(3, 2))), now=NOW)
    assert "Everton 3, Wolves 2 cards" in live_text(bet(leg(**finished, count=1, cards=(3, 2))), now=NOW)
