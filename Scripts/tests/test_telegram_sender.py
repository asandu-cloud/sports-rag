"""The SpixTracker bot's sender (tracker D143 phase 3): the tracker's outbox to Telegram chats."""
from datetime import datetime, timezone

import pytest

from data_platform.services.bet_tracker_store import Store
from web_app.telegram_bot.client import TelegramError
from web_app.telegram_bot.sender import Sender
from web_app.telegram_links import LinkStore

NOW = datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc)
LEG = {"event_id": "1557493", "home_team": "Everton", "away_team": "Wolves", "kickoff": "2026-12-05T15:00:00+00:00",
       "market": "cards", "side": "over", "line": 3.5, "label": "Cards over 3.5"}


class FakeClient:
    def __init__(self):
        self.calls, self.fail, self.next_id = [], {}, 500

    def _maybe_fail(self, what):
        error = self.fail.pop(what, None)
        if error is not None:
            raise error

    def send_message(self, chat_id, text, *, silent=False, buttons=None):
        self._maybe_fail("send")
        self.next_id += 1
        self.calls.append(("send", chat_id, text, silent, buttons, self.next_id))
        return self.next_id

    def edit_message(self, chat_id, message_id, text, *, buttons=None):
        self._maybe_fail("edit")
        self.calls.append(("edit", chat_id, text, message_id, buttons))


class Clock:
    def __init__(self):
        self.t, self.slept = 1000.0, []

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.slept.append(round(seconds, 3))
        self.t += seconds


@pytest.fixture()
def parts(tmp_path):
    links, store, client, clock = LinkStore(tmp_path / "tg.db"), Store(tmp_path / "bt.db"), FakeClient(), Clock()
    links.redeem(links.new_code("7", now=NOW), 555, now=NOW)
    sender = Sender(client, links, store, clock=clock, sleep=clock.sleep)
    yield sender, client, links, store, clock
    links.close()
    store.close()


def status(store, message_id):
    return store.conn.execute("SELECT status, error, telegram_message_id FROM outbox WHERE id = ?",
                              (message_id,)).fetchone()


def queued(store, user="7", bet=None, kind="won", text="Leg won", key=None, live=False):
    store.queue(user, bet, kind, text, key=key or f"{user}-{kind}-{text}", live=live, now=NOW)
    return store.conn.execute("SELECT MAX(id) FROM outbox").fetchone()[0]


def test_a_ping_is_sent_with_sound(parts):
    sender, client, _, store, _ = parts
    first = queued(store)
    report = sender.send_round()
    assert client.calls == [("send", 555, "Leg won", False, None, 501)]
    assert tuple(status(store, first)) == ("sent", None, 501) and report["sent"] == 1


def test_the_live_message_is_sent_silently_once_then_edited(parts):
    sender, client, links, store, _ = parts
    bet = store.add_bet("7", None, [LEG], now=NOW)
    first = queued(store, bet=bet, kind="live", text="live v1", live=True)
    sender.send_round()
    assert client.calls[-1][:4] == ("send", 555, "live v1", True)
    assert client.calls[-1][4] == [[("Mute this bet", f"mute:{bet}:1")]]
    assert links.live_message("7", bet) == 501 and status(store, first)["telegram_message_id"] == 501
    second = queued(store, bet=bet, kind="live", text="live v2", live=True)
    sender.send_round()
    assert client.calls[-1][:4] == ("edit", 555, "live v2", 501)
    assert tuple(status(store, second)) == ("sent", None, 501)


def test_a_muted_bet_offers_unmute(parts):
    sender, client, _, store, _ = parts
    bet = store.add_bet("7", None, [LEG], now=NOW)
    store.set_muted("7", bet, True)
    queued(store, bet=bet, kind="live", text="live", live=True)
    sender.send_round()
    assert client.calls[-1][4] == [[("Unmute", f"mute:{bet}:0")]]


def test_an_unchanged_edit_counts_as_sent_and_a_lost_message_is_sent_again(parts):
    sender, client, links, store, _ = parts
    bet = store.add_bet("7", None, [LEG], now=NOW)
    links.set_live_message("7", bet, 555, 42)
    client.fail["edit"] = TelegramError("not_modified")
    same = queued(store, bet=bet, kind="live", text="same", live=True)
    sender.send_round()
    assert status(store, same)["status"] == "sent"
    client.fail["edit"] = TelegramError("message_gone")
    gone = queued(store, bet=bet, kind="live", text="again", live=True)
    sender.send_round()
    assert client.calls[-1][:4] == ("send", 555, "again", True)
    assert links.live_message("7", bet) == 501 and status(store, gone)["status"] == "sent"


def test_an_account_without_a_chat_is_marked_not_linked(parts):
    sender, client, _, store, _ = parts
    orphan = queued(store, user="8")
    sender.send_round()
    assert client.calls == [] and tuple(status(store, orphan))[:2] == ("failed", "not_linked")


@pytest.mark.parametrize("kind", ["blocked", "chat_gone"])
def test_a_blocked_bot_unlinks_and_stops_delivery(parts, kind):
    sender, client, links, store, _ = parts
    first, later = queued(store, text="one"), queued(store, text="two")
    client.fail["send"] = TelegramError(kind)
    sender.send_round()
    assert tuple(status(store, first))[:2] == ("failed", "blocked")
    assert status(store, later)["status"] == "dropped"
    assert links.chat_for("7") is None and store.get_settings("7")["delivery"] is False


@pytest.mark.parametrize("kind", ["rate_limited", "network", "server", "unauthorized"])
def test_trouble_on_telegrams_side_keeps_the_message_queued(parts, kind):
    sender, client, _, store, _ = parts
    first, later = queued(store, text="one"), queued(store, text="two")
    client.fail["send"] = TelegramError(kind, retry_after=7 if kind == "rate_limited" else None)
    report = sender.send_round()
    assert report["stopped"] == kind and report["retry_after"] == (7 if kind == "rate_limited" else None)
    assert status(store, first)["status"] == "queued" and status(store, later)["status"] == "queued"
    sender.send_round()
    assert status(store, first)["status"] == "sent" and status(store, later)["status"] == "sent"


def test_a_refused_message_is_failed_and_the_round_goes_on(parts):
    sender, client, _, store, _ = parts
    bad, good = queued(store, text="too long"), queued(store, text="fine")
    client.fail["send"] = TelegramError("bad_request")
    sender.send_round()
    assert tuple(status(store, bad))[:2] == ("failed", "bad_request") and status(store, good)["status"] == "sent"


def test_pacing_per_chat_and_overall(parts):
    sender, client, links, store, clock = parts
    links.redeem(links.new_code("8", now=NOW), 666, now=NOW)
    queued(store, text="a"), queued(store, text="b"), queued(store, user="8", text="c")
    sender.send_round()
    assert [call[1] for call in client.calls] == [555, 555, 666]
    assert clock.slept == [1.1, 0.05]
    assert sender.per_second == 20
