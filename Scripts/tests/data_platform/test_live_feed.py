"""D144: one live poller for the Fixtures tab, shared with the bet tracker and the board's live status."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

KICKOFF = datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc)


def answer(event_id, status="1H", minute=10, goals=(0, 0), lineups=False, extra=None):
    eleven = [{"player": {"id": i, "name": f"P{i}"}} for i in range(11)]
    return {"fixture": {"id": int(event_id), "date": KICKOFF.isoformat(),
                        "status": {"short": status, "elapsed": minute, "extra": extra}},
            "league": {"id": 39}, "teams": {"home": {"id": 1, "name": "Everton"}, "away": {"id": 2, "name": "Wolves"}},
            "goals": {"home": goals[0], "away": goals[1]}, "score": {"fulltime": {"home": None, "away": None}},
            "events": [{"time": {"elapsed": 5}, "team": {"id": 1}, "type": "Card", "detail": "Red Card",
                        "player": {"name": "X"}}],
            "statistics": [{"team": {"id": 1}, "statistics": [{"type": "Corner Kicks", "value": 2}]}],
            "lineups": [{"team": {"id": 1}, "startXI": eleven}, {"team": {"id": 2}, "startXI": eleven}] if lineups else [],
            "players": [{"huge": "x" * 100}]}


class Feedback:
    def __init__(self):
        self.rows, self.calls = {}, []

    def __call__(self, ids):
        self.calls.append(list(ids))
        return [self.rows[i] for i in ids if i in self.rows]


@pytest.fixture
def setup(tmp_path):
    from data_platform.services.live_feed import Feed, Poller

    feed, fetch, alerts = Feed(tmp_path / "live.db"), Feedback(), []
    games = [{"event_id": str(100 + i), "kickoff": KICKOFF.isoformat(), "status": "NS"} for i in range(3)]
    poller = Poller(feed, schedule=lambda now: games, fetch=fetch, alert=alerts.append, cap=10)
    yield feed, fetch, poller, alerts, games
    feed.close()


def test_an_answer_is_trimmed_and_knows_whether_the_elevens_are_named():
    from data_platform.services.live_feed import trim

    row = trim(answer("100", lineups=True, extra=3))
    assert "players" not in row and "lineups" not in row and row["lineups_confirmed"] is True
    assert row["fixture"]["status"]["extra"] == 3 and row["events"] and row["statistics"]
    assert trim(answer("100"))["lineups_confirmed"] is False


def test_answers_are_kept_on_disk(tmp_path):
    from data_platform.services.live_feed import Feed

    feed = Feed(tmp_path / "live.db")
    feed.save([answer("100", goals=(1, 0))], KICKOFF)
    feed.close()
    again = Feed(tmp_path / "live.db")
    kept = again.latest(["100", "999"])
    assert list(kept) == ["100"] and kept["100"]["row"]["goals"]["home"] == 1
    assert kept["100"]["polled_at"] == KICKOFF.isoformat()
    again.prune(KICKOFF + timedelta(days=11))
    assert again.latest(["100"]) == {}
    again.close()


def test_nothing_is_asked_before_an_hour_to_kickoff(setup):
    _, fetch, poller, _, _ = setup
    poller.cycle(KICKOFF - timedelta(minutes=61))
    assert fetch.calls == []
    poller.cycle(KICKOFF - timedelta(minutes=59))
    assert fetch.calls == [["100", "101", "102"]]


def test_before_kickoff_every_five_minutes_until_the_elevens_are_named(setup):
    _, fetch, poller, _, _ = setup
    fetch.rows = {"100": answer("100", "NS", None, lineups=True), "101": answer("101", "NS", None)}
    poller.cycle(KICKOFF - timedelta(minutes=40))
    poller.cycle(KICKOFF - timedelta(minutes=38))
    assert len(fetch.calls) == 1
    poller.cycle(KICKOFF - timedelta(minutes=35))
    assert fetch.calls[-1] == ["101", "102"]  # 100's elevens are named: nothing more until kickoff


def test_live_every_minute_and_never_after_a_final_status(setup):
    _, fetch, poller, _, _ = setup
    fetch.rows = {"100": answer("100", "2H", 80), "101": answer("101", "FT", 90), "102": answer("102", "HT", 45)}
    poller.cycle(KICKOFF + timedelta(minutes=95))
    poller.cycle(KICKOFF + timedelta(minutes=95, seconds=30))
    poller.cycle(KICKOFF + timedelta(minutes=96))
    assert fetch.calls == [["100", "101", "102"], ["100", "102"]]


def test_a_match_the_refresh_stored_as_finished_or_six_hours_old_is_not_asked(setup):
    _, fetch, poller, _, games = setup
    games[0]["status"] = "FT"
    poller.cycle(KICKOFF + timedelta(minutes=30))
    assert fetch.calls == [["101", "102"]]
    poller.cycle(KICKOFF + timedelta(hours=6, minutes=1))
    assert len(fetch.calls) == 1


def test_batches_of_twenty(tmp_path):
    from data_platform.services.live_feed import Feed, Poller

    games = [{"event_id": str(1000 + i), "kickoff": KICKOFF.isoformat(), "status": "NS"} for i in range(45)]
    fetch = Feedback()
    feed = Feed(tmp_path / "live.db")
    Poller(feed, schedule=lambda now: games, fetch=fetch, alert=lambda m: None).cycle(KICKOFF + timedelta(minutes=5))
    assert [len(ids) for ids in fetch.calls] == [20, 20, 5]
    assert feed.requests_on(KICKOFF.date().isoformat()) == 3
    feed.close()


def test_the_daily_cap_stops_requests_and_alerts_the_owner(setup):
    _, fetch, poller, alerts, _ = setup
    for minute in range(12):
        poller.cycle(KICKOFF + timedelta(minutes=minute + 1))
    assert len(fetch.calls) == 10
    assert len(alerts) == 2 and "80%" in alerts[0] and "cap" in alerts[1]


def test_the_cap_is_a_setting(monkeypatch):
    from data_platform.services import live_feed

    assert live_feed.daily_cap() == 1000
    monkeypatch.setenv("SPIX_FIXTURES_LIVE_DAILY_CAP", "1500")
    assert live_feed.daily_cap() == 1500


def test_a_failing_feed_is_logged_by_type_only(setup, caplog):
    feed, _, _, _, games = setup
    from data_platform.services.live_feed import Poller

    def broken(ids):
        raise RuntimeError("https://v3.football.api-sports.io/fixtures?apiKey=SECRET")
    Poller(feed, schedule=lambda now: games, fetch=broken, alert=lambda m: None).cycle(KICKOFF)
    assert "RuntimeError" in caplog.text and "SECRET" not in caplog.text


def test_a_schedule_that_cannot_be_read_keeps_the_last_one(setup):
    feed, fetch, _, _, games = setup
    from data_platform.services.live_feed import Poller
    from data_platform.services.refresh_coordination import RefreshBusy

    calls = {"n": 0}

    def schedule(now):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RefreshBusy("refresh")
        return games
    poller = Poller(feed, schedule=schedule, fetch=fetch, alert=lambda m: None, schedule_every=timedelta(0))
    poller.cycle(KICKOFF + timedelta(minutes=1))
    poller.cycle(KICKOFF + timedelta(minutes=2))
    assert len(fetch.calls) == 2


def test_the_tracker_reads_fresh_answers_without_a_request(tmp_path):
    from data_platform.services.bet_tracker import Tracker
    from data_platform.services.bet_tracker_store import Store
    from data_platform.services.live_feed import Feed, SharedFetch

    feed, fetch = Feed(tmp_path / "live.db"), Feedback()
    store = Store(tmp_path / "bt.db")
    for event_id in ("100", "200"):
        store.add_bet("42", None, [{"event_id": event_id, "kickoff": KICKOFF.isoformat(), "market": "goals",
                                    "side": "over", "line": 2.5, "label": "Goals over 2.5"}], now=KICKOFF)
    now = KICKOFF + timedelta(minutes=10)
    feed.save([answer("100")], now - timedelta(seconds=20))
    fetch.rows["200"] = answer("200")
    Tracker(store, fetch=SharedFetch(feed, fetch), alert=lambda m: None).cycle(now)
    assert fetch.calls == [["200"]]  # 100 came from the poller's answer
    assert store.requests_on(now.date().isoformat()) == 1
    assert "200" in feed.latest(["200"])  # the tracker's own answer feeds the tab too
    store.close()
    feed.close()


def test_the_board_takes_a_fresh_answer_from_the_feed(tmp_path):
    from data_platform.services.live_feed import Feed
    from data_platform.services.live_status import LiveStatuses

    feed, asked = Feed(tmp_path / "live.db"), []
    now = KICKOFF + timedelta(minutes=30)
    feed.save([answer("100", "1H", 29)], now - timedelta(seconds=40))
    statuses = LiveStatuses(lambda ids: asked.append(ids) or [], feed=lambda ids, at: feed.fresh(ids, at, timedelta(minutes=5)))
    found = statuses.lookup([{"event_id": "100", "kickoff": KICKOFF.isoformat()},
                             {"event_id": "101", "kickoff": KICKOFF.isoformat()}], now=now)
    assert found["100"] == {"short": "1H", "elapsed": 29} and asked == [["101"]]
    feed.close()


def test_switch_and_job(monkeypatch, tmp_path):
    from data_platform.services import live_feed

    assert live_feed.enabled() is False  # the tests pin it off
    assert live_feed.run(once=True) == 0  # off: does nothing
    assert live_feed.board_feed(["1"], KICKOFF) == {}  # off: the board asks as before, and no file is made
    assert not live_feed.default_path().exists()


def test_the_job_runs_the_poller_then_the_tracker(monkeypatch, tmp_path):
    from data_platform.services import bet_tracker, live_feed
    from data_platform.services.live_feed import Feed

    feed, fetch, order = Feed(tmp_path / "live.db"), Feedback(), []
    monkeypatch.setattr(live_feed.Poller, "cycle", lambda self, now: order.append("poller") or {"due": 0})
    monkeypatch.setattr(bet_tracker.Tracker, "cycle", lambda self, now: order.append("tracker") or {})
    monkeypatch.setenv("SPIX_BET_TRACKER", "on")
    assert live_feed.run(once=True, feed=feed, clock=lambda: KICKOFF) == 0
    assert order == ["poller", "tracker"]
    feed.close()


LOOP = timedelta(seconds=30.7)  # the job sleeps 30 s after each loop, and a loop takes a little time


def test_overlapping_kickoffs_are_asked_in_one_request_a_minute(tmp_path):
    """D154: matches that first landed on alternate loops used to cost a request each a minute."""
    from data_platform.services.live_feed import Feed, Poller

    late = KICKOFF + 31 * LOOP - timedelta(seconds=5)  # first asked on an odd loop, the early match on even ones
    games = [{"event_id": "100", "kickoff": KICKOFF.isoformat(), "status": "NS"},
             {"event_id": "200", "kickoff": late.isoformat(), "status": "NS"}]
    feed, fetch = Feed(tmp_path / "live.db"), Feedback()
    feed.save([answer("200", "NS", None, lineups=True)], KICKOFF - timedelta(minutes=30))  # nothing more until kickoff
    fetch.rows = {"100": answer("100", "1H", 20), "200": answer("200", "1H", 5)}
    poller = Poller(feed, schedule=lambda now: games, fetch=fetch, alert=lambda m: None)
    asked = []
    for k in range(121):
        before = len(fetch.calls)
        poller.cycle(KICKOFF + k * LOOP)
        asked += [(k, ids) for ids in fetch.calls[before:]]
    window = [(k, ids) for k, ids in asked if 40 <= k < 100]  # 60 loops, about 31 minutes, both matches live
    assert len(window) == 30 and all(sorted(ids) == ["100", "200"] for _, ids in window)
    feed.close()


def test_a_match_still_not_started_half_an_hour_after_kickoff_is_asked_every_five_minutes(tmp_path):
    """D154: a delayed or quietly postponed match was asked every minute for six hours."""
    from data_platform.services.live_feed import Feed, Poller

    games = [{"event_id": "100", "kickoff": KICKOFF.isoformat(), "status": "NS"},
             {"event_id": "300", "kickoff": KICKOFF.isoformat(), "status": "NS"}]
    feed, fetch = Feed(tmp_path / "live.db"), Feedback()
    fetch.rows = {"100": answer("100", "1H", 20), "300": answer("300", "NS", None)}
    poller = Poller(feed, schedule=lambda now: games, fetch=fetch, alert=lambda m: None)
    stalled, live = [], 0
    for k in range(118):  # 15:00 to 16:00
        before, now = len(fetch.calls), KICKOFF + k * LOOP
        poller.cycle(now)
        for ids in fetch.calls[before:]:
            live += "100" in ids
            if "300" in ids:
                stalled.append(now)
    assert len([at for at in stalled if at < KICKOFF + timedelta(minutes=30)]) >= 29  # a late start is still caught
    later = [at for at in stalled if at >= KICKOFF + timedelta(minutes=31)]
    assert 5 <= len(later) <= 6 and all(b - a >= timedelta(minutes=5) for a, b in zip(later, later[1:]))
    assert live >= 58  # the live match beside it is still asked every minute
    feed.close()
