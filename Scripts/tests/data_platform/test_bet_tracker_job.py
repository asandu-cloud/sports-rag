"""D143: the tracker job follows saved bets' matches and fills the outbox."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

KICKOFF = datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc)


def answer(event_id="99", status="2H", minute=60, goals=(0, 0), cards=0, corners=(3, 3), fulltime=None, stats=True):
    events = [{"time": {"elapsed": 10 + i}, "team": {"id": 1}, "player": {"id": 100 + i}, "type": "Card",
               "detail": "Yellow Card"} for i in range(cards)]
    statistics = [{"team": {"id": 1}, "statistics": [{"type": "Corner Kicks", "value": corners[0]}]},
                  {"team": {"id": 2}, "statistics": [{"type": "Corner Kicks", "value": corners[1]}]}] if stats else []
    return {"fixture": {"id": int(event_id), "date": KICKOFF.isoformat(), "status": {"short": status, "elapsed": minute}},
            "teams": {"home": {"id": 1, "name": "Everton"}, "away": {"id": 2, "name": "Wolves"}},
            "goals": {"home": goals[0], "away": goals[1]},
            "score": {"fulltime": {"home": (fulltime or goals)[0], "away": (fulltime or goals)[1]}},
            "events": events, "statistics": statistics}


class Feed:
    def __init__(self):
        self.rows, self.calls = {}, []

    def __call__(self, ids):
        self.calls.append(list(ids))
        return [self.rows[i] for i in ids if i in self.rows]


@pytest.fixture
def setup(tmp_path):
    from data_platform.services.bet_tracker import Tracker
    from data_platform.services.bet_tracker_store import Store

    store = Store(tmp_path / "bt.db")
    feed, alerts = Feed(), []
    tracker = Tracker(store, fetch=feed, alert=alerts.append, cap=10)
    common = {"league": "EPL", "home_team": "Everton", "away_team": "Wolves", "kickoff": KICKOFF.isoformat(),
              "event_id": "99"}
    bet_id = store.add_bet("42", "Saturday", [
        {**common, "market": "cards", "side": "over", "line": 1.5, "label": "Cards over 1.5"},
        {**common, "market": "goals", "side": "under", "line": 2.5, "label": "Goals under 2.5"}],
        now=KICKOFF - timedelta(hours=2))
    yield store, feed, tracker, alerts, bet_id
    store.close()


def pings(store):
    return [m for m in store.pending_messages(100) if not m["live"]]


def test_nothing_is_asked_before_five_minutes_to_kickoff(setup):
    store, feed, tracker, _, _ = setup
    tracker.cycle(KICKOFF - timedelta(minutes=6))
    assert feed.calls == []
    feed.rows["99"] = answer(status="NS", minute=None, goals=(None, None))
    tracker.cycle(KICKOFF - timedelta(minutes=4))
    assert feed.calls == [["99"]]


def test_a_match_is_asked_at_most_once_a_minute(setup):
    store, feed, tracker, _, _ = setup
    feed.rows["99"] = answer(minute=20)
    tracker.cycle(KICKOFF + timedelta(minutes=20))
    tracker.cycle(KICKOFF + timedelta(minutes=20, seconds=30))
    tracker.cycle(KICKOFF + timedelta(minutes=21))
    assert len(feed.calls) == 2


def test_an_early_win_is_queued_once_and_the_live_message_follows(setup):
    store, feed, tracker, _, bet_id = setup
    feed.rows["99"] = answer(minute=30, cards=1)
    tracker.cycle(KICKOFF + timedelta(minutes=30))
    assert pings(store) == []  # decisions only: one card is not news
    feed.rows["99"] = answer(minute=40, cards=2)
    tracker.cycle(KICKOFF + timedelta(minutes=40))
    tracker.cycle(KICKOFF + timedelta(minutes=41))  # the same answer again sends nothing new
    [won] = pings(store)
    assert won["kind"] == "won" and "Cards over 1.5" in won["text"]
    live = [m for m in store.pending_messages(100) if m["live"]]
    assert len(live) == 1 and "Saturday · live" in live[0]["text"]
    leg = store.get_bet("42", bet_id)["legs"][0]
    assert leg["state"] == "won" and leg["count"] == 2 and leg["decided_at"]


def test_full_time_finishes_the_bet_and_stops_polling(setup):
    store, feed, tracker, _, bet_id = setup
    feed.rows["99"] = answer(status="FT", minute=90, goals=(1, 0), cards=3)
    tracker.cycle(KICKOFF + timedelta(minutes=115))
    bet = store.get_bet("42", bet_id)
    assert bet["status"] == "finished" and bet["summary"]["won"] == 2
    assert [m["kind"] for m in pings(store)] == ["finished"]  # one notification carrying full time and the end
    assert "Full time" in pings(store)[0]["text"]
    calls = len(feed.calls)
    tracker.cycle(KICKOFF + timedelta(minutes=130))
    assert len(feed.calls) == calls


def test_corners_wait_for_two_agreeing_polls_after_full_time(setup):
    store, feed, tracker, _, _ = setup
    store.add_bet("42", None, [{"event_id": "99", "league": "EPL", "home_team": "Everton", "away_team": "Wolves",
                                "kickoff": KICKOFF.isoformat(), "market": "corners", "side": "over", "line": 9.5,
                                "label": "Corners over 9.5"}], now=KICKOFF)
    feed.rows["99"] = answer(status="FT", minute=90, corners=(4, 4))
    tracker.cycle(KICKOFF + timedelta(minutes=110))
    corners = lambda: [leg for leg in store.open_legs() if leg["market"] == "corners"]
    assert corners() and corners()[0]["state"] == "live"
    tracker.cycle(KICKOFF + timedelta(minutes=111))
    assert corners() == []  # graded: lost, and the bet is finished


def test_the_daily_cap_stops_requests_and_alerts_the_owner(setup):
    store, feed, tracker, alerts, _ = setup
    feed.rows["99"] = answer(minute=1)
    for minute in range(12):
        tracker.cycle(KICKOFF + timedelta(minutes=minute + 1))
    assert len(feed.calls) == 10
    assert len(alerts) == 2 and "80%" in alerts[0] and "cap" in alerts[1]


def test_batches_of_twenty(tmp_path):
    from data_platform.services.bet_tracker import Tracker
    from data_platform.services.bet_tracker_store import Store

    store, feed = Store(tmp_path / "bt.db"), Feed()
    store.add_bet("1", None, [{"event_id": str(1000 + i), "kickoff": KICKOFF.isoformat(), "market": "goals",
                               "side": "over", "line": 2.5, "label": "Goals over 2.5"} for i in range(45)], now=KICKOFF)
    Tracker(store, fetch=feed, alert=lambda m: None).cycle(KICKOFF + timedelta(minutes=10))
    assert [len(ids) for ids in feed.calls] == [20, 20, 5]
    store.close()


def test_a_failing_feed_is_logged_by_type_only(setup, caplog):
    store, _, _, _, _ = setup
    from data_platform.services.bet_tracker import Tracker

    def broken(ids):
        raise RuntimeError("https://v3.football.api-sports.io/fixtures?apiKey=SECRET")
    Tracker(store, fetch=broken, alert=lambda m: None).cycle(KICKOFF + timedelta(minutes=10))
    assert "RuntimeError" in caplog.text and "SECRET" not in caplog.text


def test_quiet_hours_hold_pings_and_a_summary_follows(setup):
    store, feed, tracker, _, _ = setup
    store.set_settings("42", quiet_from="14:00", quiet_to="16:00")  # London; 5 Dec is GMT
    feed.rows["99"] = answer(minute=40, cards=2)
    tracker.cycle(KICKOFF + timedelta(minutes=40))
    assert pings(store) == [] and store.held_messages("42")
    tracker.cycle(datetime(2026, 12, 5, 16, 1, tzinfo=timezone.utc))
    [summary] = pings(store)
    assert summary["kind"] == "summary" and "1 leg won" in summary["text"]


def test_a_muted_bet_or_a_blocked_bot_gets_no_pings(setup):
    store, feed, tracker, _, bet_id = setup
    store.set_muted("42", bet_id, True)
    feed.rows["99"] = answer(minute=40, cards=2)
    tracker.cycle(KICKOFF + timedelta(minutes=40))
    assert pings(store) == [] and store.held_messages("42") == []
    store.stop_delivery("42")
    feed.rows["99"] = answer(status="FT", minute=90, cards=2)
    tracker.cycle(KICKOFF + timedelta(minutes=120))
    assert store.pending_messages(100) == []


def test_a_match_lost_track_of_is_closed(setup):
    store, feed, tracker, _, bet_id = setup
    tracker.cycle(KICKOFF + timedelta(hours=7))  # no answer ever came
    bet = store.get_bet("42", bet_id)
    assert bet["status"] == "finished" and all(leg["state"] == "unknown" for leg in bet["legs"])
    assert "lost track" in bet["legs"][0]["note"]


def test_switch():
    from data_platform.services import bet_tracker

    assert bet_tracker.enabled() is False  # the tests pin it off


def test_the_live_message_starts_at_the_first_kickoff(setup):
    store, feed, tracker, _, _ = setup
    tracker.cycle(KICKOFF - timedelta(minutes=30))
    assert store.pending_messages(100) == []
    feed.rows["99"] = answer(status="1H", minute=1)
    tracker.cycle(KICKOFF + timedelta(minutes=1))
    assert [m["kind"] for m in store.pending_messages(100)] == ["live"]


def test_an_early_corners_decision_waits_for_two_agreeing_answers(setup):
    """Man City v Leeds, 2 Dec: the feed's corners went 8 -> 7 and 7 -> 6 during the match."""
    store, feed, tracker, _, _ = setup
    store.add_bet("42", None, [{"event_id": "99", "league": "EPL", "home_team": "Everton", "away_team": "Wolves",
                                "kickoff": KICKOFF.isoformat(), "market": "corners", "side": "over", "line": 9.5,
                                "label": "Corners over 9.5"}], now=KICKOFF)
    corners = lambda: next(leg for leg in store.list_bets("42")[0]["legs"] if leg["market"] == "corners")
    feed.rows["99"] = answer(minute=70, corners=(6, 3))
    tracker.cycle(KICKOFF + timedelta(minutes=85))
    feed.rows["99"] = answer(minute=71, corners=(6, 4))  # 10: a win, if it holds
    tracker.cycle(KICKOFF + timedelta(minutes=86))
    assert corners()["state"] == "live" and corners()["count"] == 10
    feed.rows["99"] = answer(minute=72, corners=(6, 3))  # the feed takes it back: no won, no correction
    tracker.cycle(KICKOFF + timedelta(minutes=87))
    assert corners()["state"] == "live"
    assert not [m for m in pings(store) if m["kind"] in ("won", "correction")]
    feed.rows["99"] = answer(minute=73, corners=(6, 4))
    tracker.cycle(KICKOFF + timedelta(minutes=88))
    feed.rows["99"] = answer(minute=74, corners=(6, 4))  # the same 10 twice: won
    tracker.cycle(KICKOFF + timedelta(minutes=89))
    assert corners()["state"] == "won"


def test_a_team_corners_leg_waits_for_two_agreeing_answers_too(setup):
    """D158: a team's corners over decided early waits like the match total (the feed can take a corner back)."""
    store, feed, tracker, _, _ = setup
    store.add_bet("42", None, [{"event_id": "99", "league": "EPL", "home_team": "Everton", "away_team": "Wolves",
                                "kickoff": KICKOFF.isoformat(), "market": "home_corners", "side": "over", "line": 5.5,
                                "label": "Everton over 5.5 corners"}], now=KICKOFF)
    leg = lambda: store.list_bets("42")[0]["legs"][0]
    feed.rows["99"] = answer(minute=70, corners=(5, 3))
    tracker.cycle(KICKOFF + timedelta(minutes=85))
    feed.rows["99"] = answer(minute=71, corners=(6, 3))  # 6: a win, if it holds
    tracker.cycle(KICKOFF + timedelta(minutes=86))
    assert leg()["state"] == "live"
    feed.rows["99"] = answer(minute=72, corners=(5, 3))  # taken back
    tracker.cycle(KICKOFF + timedelta(minutes=87))
    assert leg()["state"] == "live" and not [m for m in pings(store) if m["kind"] in ("won", "correction")]
    feed.rows["99"] = answer(minute=73, corners=(6, 3))
    tracker.cycle(KICKOFF + timedelta(minutes=88))
    feed.rows["99"] = answer(minute=74, corners=(6, 3))
    tracker.cycle(KICKOFF + timedelta(minutes=89))
    assert leg()["state"] == "won"


def test_a_saved_new_market_bet_still_settles_while_the_switch_is_off(setup):
    """D158: the switch decides what can be tracked, never whether a bet already saved is followed."""
    from data_platform import new_markets

    store, feed, tracker, _, _ = setup
    assert not new_markets.enabled()
    bet_id = store.add_bet("42", None, [{"event_id": "99", "league": "EPL", "home_team": "Everton",
                                         "away_team": "Wolves", "kickoff": KICKOFF.isoformat(),
                                         "market": "cards_spreads", "side": "home", "line": -0.5,
                                         "label": "Everton −0.5 cards"}], now=KICKOFF)
    feed.rows["99"] = answer(status="FT", minute=90, goals=(1, 0), cards=3)
    tracker.cycle(KICKOFF + timedelta(minutes=115))
    assert store.get_bet("42", bet_id)["legs"][0]["state"] == "won"
    assert any("✓ Everton −0.5 cards (3–0)" in m["text"] for m in pings(store))
