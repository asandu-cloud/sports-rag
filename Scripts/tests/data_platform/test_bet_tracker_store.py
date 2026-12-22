"""D143: the bet tracker's own database file and the interface the bot (cyber) and the routes read."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

NOW = datetime(2026, 12, 5, 14, 0, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path):
    from data_platform.services.bet_tracker_store import Store

    opened = Store(tmp_path / "bet_tracker.db")
    yield opened
    opened.close()


def legs():
    common = {"league": "EPL", "home_team": "Everton", "away_team": "Wolves", "kickoff": "2026-12-05T15:00:00+00:00"}
    return [{**common, "event_id": "99", "market": "cards", "side": "over", "line": 3.5, "label": "Cards over 3.5"},
            {**common, "event_id": "99", "market": "goals", "side": "under", "line": 3.5, "label": "Goals under 3.5"}]


def test_a_saved_bet_reads_back_as_bet_tracker_v1(store):
    bet_id = store.add_bet("42", "Saturday cards", legs(), now=NOW)
    bet = store.get_bet("42", bet_id)
    assert bet["version"] == "bet-tracker.v1" and bet["name"] == "Saturday cards" and bet["status"] == "tracking"
    assert bet["summary"] == {"legs": 2, "won": 0, "lost": 0, "void": 0, "open": 2}
    first = bet["legs"][0]
    assert {key: first[key] for key in ("event_id", "market", "side", "line", "label", "state", "home_team")} == {
        "event_id": "99", "market": "cards", "side": "over", "line": 3.5, "label": "Cards over 3.5",
        "state": "waiting", "home_team": "Everton"}
    assert first["score"] == {"home": None, "away": None}
    assert store.get_bet("43", bet_id) is None  # another account never sees it


def test_listing_muting_renaming_and_stopping_are_per_account(store):
    bet_id = store.add_bet("42", None, legs(), now=NOW)
    store.add_bet("43", None, legs(), now=NOW)
    assert [bet["id"] for bet in store.list_bets("42")] == [bet_id]
    assert store.count_tracking("42") == 1
    assert store.set_muted("42", bet_id, True) and store.get_bet("42", bet_id)["muted"] is True
    assert store.rename("42", bet_id, "Cards") and store.get_bet("42", bet_id)["name"] == "Cards"
    assert not store.set_muted("43", bet_id, True)
    assert store.stop_bet("42", bet_id, now=NOW)
    assert store.get_bet("42", bet_id)["status"] == "stopped" and store.count_tracking("42") == 0
    assert store.list_bets("42", status="tracking") == []
    assert store.open_legs() and all(leg["user_id"] == "43" for leg in store.open_legs())


def test_settings_default_to_decisions_only(store):
    assert store.get_settings("42") == {"mode": "decisions", "quiet_from": None, "quiet_to": None,
                                         "paused_until": None, "delivery": True}
    store.set_settings("42", mode="every", quiet_from="23:00", quiet_to="08:00")
    assert store.get_settings("42")["mode"] == "every"
    with pytest.raises(ValueError):
        store.set_settings("42", mode="loud")
    with pytest.raises(ValueError):
        store.set_settings("42", quiet_from="25:00")
    store.stop_delivery("42")
    assert store.get_settings("42")["delivery"] is False


def test_the_outbox_sends_each_message_once(store):
    bet_id = store.add_bet("42", None, legs(), now=NOW)
    assert store.queue("42", bet_id, "won", "Leg won", key="b1:l1:won", now=NOW)
    assert not store.queue("42", bet_id, "won", "Leg won", key="b1:l1:won", now=NOW)  # the same change twice
    store.queue("42", bet_id, "live", "live text 1", key="b1:live:1", live=True, now=NOW)
    store.queue("42", bet_id, "live", "live text 2", key="b1:live:2", live=True, now=NOW)
    pending = store.pending_messages(10)
    # only the newest live message per bet is worth sending
    assert [(row["kind"], row["text"], row["live"]) for row in pending] == [
        ("won", "Leg won", False), ("live", "live text 2", True)]
    store.mark_sent(pending[0]["id"], telegram_message_id=555, now=NOW)
    store.mark_failed(pending[1]["id"], "blocked", now=NOW)
    assert store.pending_messages(10) == []
    with pytest.raises(ValueError):
        store.mark_failed(pending[1]["id"], "a long error text with spaces")


def test_held_messages_are_kept_for_one_summary(store):
    bet_id = store.add_bet("42", None, legs(), now=NOW)
    store.queue("42", bet_id, "won", "Leg won", key="k1", held=True, now=NOW)
    store.queue("42", bet_id, "lost", "Leg lost", key="k2", held=True, now=NOW)
    assert store.pending_messages(10) == []
    held = store.held_messages("42")
    assert [row["kind"] for row in held] == ["won", "lost"]
    store.release_held([row["id"] for row in held])
    assert store.held_messages("42") == []


def test_legs_and_followed_matches_are_updated_by_the_tracker(store):
    bet_id = store.add_bet("42", None, legs(), now=NOW)
    leg_id = store.get_bet("42", bet_id)["legs"][0]["id"]
    store.update_leg(leg_id, state="won", count=4, needed=4, minute=74, match_status="2H", score_home=1,
                     score_away=0, decided_at=NOW.isoformat(), now=NOW)
    shown = store.get_bet("42", bet_id)
    assert shown["legs"][0]["state"] == "won" and shown["legs"][0]["count"] == 4
    assert shown["summary"]["won"] == 1 and shown["summary"]["open"] == 1
    store.save_match("99", {"status": "2H", "corners": [5, 3]}, polled_at=NOW, answer_hash="abc")
    assert store.match("99")["state"]["corners"] == [5, 3] and store.match("99")["answer_hash"] == "abc"
    store.finish_bet(bet_id, now=NOW)
    assert store.get_bet("42", bet_id)["status"] == "finished"


def test_requests_are_counted_per_day(store):
    assert store.requests_on("2026-12-05") == 0
    assert store.add_request("2026-12-05") == 1 and store.add_request("2026-12-05") == 2
    assert store.requests_on("2026-12-06") == 0


def test_the_file_uses_wal(store):
    assert store.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_default_path_comes_from_the_environment(monkeypatch, tmp_path):
    from data_platform.services import bet_tracker_store

    monkeypatch.setenv("SPIX_BET_TRACKER_DB", str(tmp_path / "x.db"))
    assert bet_tracker_store.default_path() == tmp_path / "x.db"


def test_the_tracker_reads_a_cards_handicap_leg_with_both_teams_cards(store):
    common = {"league": "EPL", "home_team": "Everton", "away_team": "Wolves", "kickoff": "2026-12-05T15:00:00+00:00",
              "event_id": "99"}
    bet_id = store.add_bet("42", None, [
        {**common, "market": "cards_spreads", "side": "home", "line": -0.5, "label": "Everton −0.5 cards"},
        {**common, "market": "cards", "side": "over", "line": 3.5, "label": "Cards over 3.5"}], now=NOW)
    assert store.bet_by_id(bet_id)["legs"][0]["cards"] == [None, None]  # not followed yet
    store.save_match("99", {"status": "2H", "cards": [3, 2]}, polled_at=NOW, answer_hash="abc")
    handicap, total = store.bet_by_id(bet_id)["legs"]
    assert handicap["cards"] == [3, 2] and "cards" not in total
    assert "cards" not in store.get_bet("42", bet_id)["legs"][0]  # the members' view is unchanged
