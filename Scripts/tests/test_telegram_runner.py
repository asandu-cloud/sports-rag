"""The SpixTracker bot job (tracker D143 phase 3): off switch, missing token, one cycle, trouble."""
from datetime import datetime, timezone

import pytest

from data_platform.services.bet_tracker_store import Store
from web_app.telegram_bot import runner
from web_app.telegram_bot.client import TelegramError
from web_app.telegram_links import LinkStore

NOW = datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc)


class FakeClient:
    def __init__(self, updates=None, fail=None):
        self.updates, self.fail, self.sent, self.offsets = list(updates or []), fail, [], []

    def get_updates(self, *, offset, timeout):
        self.offsets.append((offset, timeout))
        if self.fail is not None:
            raise self.fail
        out, self.updates = [u for u in self.updates if u["update_id"] >= offset], []
        return out

    def send_message(self, chat_id, text, *, silent=False, buttons=None):
        self.sent.append((chat_id, text))
        return len(self.sent)

    def answer_callback(self, callback_id, text=None):
        pass

    def close(self):
        pass


@pytest.fixture()
def stores(tmp_path):
    links, store = LinkStore(tmp_path / "tg.db"), Store(tmp_path / "bt.db")
    yield links, store
    links.close()
    store.close()


def msg(update_id, text, chat=555):
    return {"update_id": update_id, "message": {"message_id": update_id, "chat": {"id": chat, "type": "private"},
                                                "text": text}}


def test_off_does_nothing(monkeypatch):
    monkeypatch.setenv("SPIX_TELEGRAM_BOT", "")
    made = []
    monkeypatch.setattr(runner, "TelegramClient", lambda *a, **k: made.append(1))
    assert runner.run(once=True) == 0 and made == []


def test_no_token_stops_without_a_value(monkeypatch, caplog):
    monkeypatch.setenv("SPIX_TELEGRAM_BOT", "on")
    monkeypatch.setenv("SPIX_TELEGRAM_BOT_TOKEN", "")
    assert runner.run(once=True) == 2
    assert "SPIX_TELEGRAM_BOT_TOKEN is not set" in caplog.text


def test_one_cycle_answers_commands_and_sends_the_outbox(monkeypatch, stores):
    monkeypatch.setenv("SPIX_TELEGRAM_BOT", "on")
    links, store = stores
    code = links.new_code("7")
    client = FakeClient([msg(10, f"/start {code}"), msg(11, "/help")])
    store.queue("7", None, "won", "Leg won", key="k1", now=NOW)
    assert runner.run(once=True, client=client, links=links, store=store) == 0
    assert client.offsets == [(0, 0)] and links.offset() == 12
    assert [text.split(".")[0] for _, text in client.sent] == ["Connected", "Spix follows the bets you track on Spix and tells you here how each leg stands", "Leg won"]


def test_a_failing_update_is_skipped_not_repeated(monkeypatch, stores):
    monkeypatch.setenv("SPIX_TELEGRAM_BOT", "on")
    links, store = stores
    client = FakeClient([{"update_id": 20, "message": {"chat": {"id": "not a number", "type": "private"},
                                                       "text": "/bets"}}, msg(21, "/help")])
    runner.run(once=True, client=client, links=links, store=store)
    assert links.offset() == 22 and len(client.sent) == 1


def test_a_refused_token_stops_the_job(monkeypatch, stores):
    monkeypatch.setenv("SPIX_TELEGRAM_BOT", "on")
    links, store = stores
    client = FakeClient(fail=TelegramError("unauthorized"))
    assert runner.run(once=False, client=client, links=links, store=store, sleep=lambda s: None) == 3


def test_trouble_backs_off_then_carries_on(monkeypatch, stores):
    monkeypatch.setenv("SPIX_TELEGRAM_BOT", "on")
    links, store = stores
    waits = []
    client = FakeClient(fail=TelegramError("rate_limited", retry_after=9))

    def sleep(seconds):
        waits.append(seconds)
        if len(waits) == 1:
            client.fail = TelegramError("network")
        elif len(waits) == 2:
            client.fail = None
            client.updates = [msg(30, "/stop-the-test")]

    runner.run(once=False, client=client, links=links, store=store, sleep=sleep, cycles=3)
    assert waits == [9, 2] and links.offset() == 31


def test_the_command_line_is_off_by_default(monkeypatch):
    from web_app.telegram_bot import __main__ as entry

    monkeypatch.setattr(entry, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("SPIX_TELEGRAM_BOT", "")
    assert entry.main(["--once"]) == 0


def test_check_without_a_token(monkeypatch, capsys):
    monkeypatch.setenv("SPIX_TELEGRAM_BOT_TOKEN", "")
    assert runner.check() == 2 and "not set" in capsys.readouterr().out
