"""The SpixTracker bot's commands and buttons (tracker D143 phase 3), against a stand-in Telegram client."""
from datetime import datetime, timezone

import pytest

from data_platform.services.bet_tracker_store import Store
from web_app.telegram_bot.commands import Bot
from web_app.telegram_links import LinkStore

NOW = datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc)
CHAT = 555
LEG = {"event_id": "1557493", "league": "EPL", "home_team": "Everton", "away_team": "Wolves",
       "kickoff": "2026-12-05T15:00:00+00:00", "market": "cards", "side": "over", "line": 3.5,
       "label": "Cards over 3.5"}
BANNED = ("odds", "price", "cash", "bookmaker", "unlucky", "so close", "bet365")


class FakeClient:
    def __init__(self):
        self.sent, self.answers, self.next_id = [], [], 100

    def send_message(self, chat_id, text, *, silent=False, buttons=None):
        self.next_id += 1
        self.sent.append({"chat": chat_id, "text": text, "silent": silent, "buttons": buttons})
        return self.next_id

    def answer_callback(self, callback_id, text=None):
        self.answers.append(text)


@pytest.fixture()
def bot(tmp_path):
    links, store, client = LinkStore(tmp_path / "tg.db"), Store(tmp_path / "bt.db"), FakeClient()
    yield Bot(client, links, store, now=lambda: NOW), client, links, store
    links.close()
    store.close()


def message(text, chat=CHAT, kind="private"):
    return {"update_id": 1, "message": {"message_id": 1, "chat": {"id": chat, "type": kind}, "text": text}}


def press(data, chat=CHAT):
    return {"update_id": 2, "callback_query": {"id": "cb", "data": data,
                                               "message": {"message_id": 9, "chat": {"id": chat, "type": "private"}}}}


def linked(bot_parts, user="7"):
    bot, client, links, store = bot_parts
    store.stop_delivery(user)
    bot.handle(message(f"/start {links.new_code(user, now=NOW)}"))
    client.sent.clear()


def test_start_with_a_code_links_and_starts_delivery(bot):
    the_bot, client, links, store = bot
    store.stop_delivery("7")
    the_bot.handle(message(f"/start {links.new_code('7', now=NOW)}"))
    assert links.chat_for("7") == CHAT and store.get_settings("7")["delivery"] is True
    assert "Connected" in client.sent[-1]["text"]


@pytest.mark.parametrize("reason,words", [("expired", "expired"), ("unknown", "doesn't work")])
def test_a_bad_code_says_why(bot, reason, words, monkeypatch):
    the_bot, client, links, _ = bot
    code = "x" * 30
    if reason == "expired":
        code = links.new_code("7", now=datetime(2026, 12, 1, tzinfo=timezone.utc))
    the_bot.handle(message(f"/start {code}"))
    assert words in client.sent[-1]["text"] and links.user_for(CHAT) is None


def test_a_chat_on_another_account_is_told_to_unlink_first(bot):
    linked(bot, "7")
    the_bot, client, links, _ = bot
    the_bot.handle(message(f"/start {links.new_code('8', now=NOW)}"))
    assert "/unlink" in client.sent[-1]["text"] and links.user_for(CHAT) == "7"


def test_an_unlinked_chat_gets_one_line_pointing_to_the_website(bot):
    the_bot, client, _, _ = bot
    for text in ("/start", "/bets", "hello"):
        the_bot.handle(message(text))
    assert len({m["text"] for m in client.sent}) == 1 and "My bets" in client.sent[0]["text"]


def test_group_chats_are_refused(bot):
    the_bot, client, links, _ = bot
    the_bot.handle(message(f"/start {links.new_code('7', now=NOW)}", chat=-100, kind="group"))
    assert links.user_for(-100) is None and "private chat" in client.sent[-1]["text"]
    the_bot.handle(message("just chatting", chat=-100, kind="group"))
    assert len(client.sent) == 1


def test_help_has_the_safety_lines(bot):
    the_bot, client, _, _ = bot
    the_bot.handle(message("/help"))
    text = client.sent[-1]["text"]
    assert "18+" in text and "GamCare 0808 8020 133" in text and "/unlink" in text and "deletes it" in text


def test_bets_lists_tracked_bets_with_a_mute_button(bot):
    linked(bot)
    the_bot, client, _, store = bot
    the_bot.handle(message("/bets"))
    assert "aren't following" in client.sent[-1]["text"]
    bet_id = store.add_bet("7", "Saturday cards", [LEG], now=NOW)
    store.add_bet("8", "Someone else's", [LEG], now=NOW)
    the_bot.handle(message("/bets@SpixTrackerBot"))
    reply = client.sent[-1]
    assert "Saturday cards" in reply["text"] and "Cards over 3.5" in reply["text"]
    assert "Someone else's" not in reply["text"]
    assert reply["buttons"] == [[("Mute this bet", f"mute:{bet_id}:1")]]


def test_mute_button_acts_only_on_your_own_bet(bot):
    linked(bot)
    the_bot, client, _, store = bot
    mine, theirs = store.add_bet("7", None, [LEG], now=NOW), store.add_bet("8", None, [LEG], now=NOW)
    the_bot.handle(press(f"mute:{mine}:1"))
    assert store.get_bet("7", mine)["muted"] is True and client.answers[-1] == "Muted"
    the_bot.handle(press(f"mute:{theirs}:1"))
    assert store.get_bet("8", theirs)["muted"] is False and client.answers[-1] == "That bet isn't here any more."
    the_bot.handle(press(f"mute:{mine}:0"))
    assert store.get_bet("7", mine)["muted"] is False


def test_buttons_from_an_unlinked_chat_do_nothing(bot):
    the_bot, client, _, store = bot
    bet_id = store.add_bet("7", None, [LEG], now=NOW)
    the_bot.handle(press(f"mute:{bet_id}:1"))
    assert store.get_bet("7", bet_id)["muted"] is False and "Spix" in client.answers[-1]


def test_settings_buttons(bot):
    linked(bot)
    the_bot, client, _, store = bot
    the_bot.handle(message("/settings"))
    assert "Decisions only" in client.sent[-1]["text"]
    the_bot.handle(press("set:mode:every"))
    the_bot.handle(press("set:quiet:on"))
    settings = store.get_settings("7")
    assert (settings["mode"], settings["quiet_from"], settings["quiet_to"]) == ("every", "23:00", "08:00")
    the_bot.handle(press("set:quiet:off"))
    the_bot.handle(press("set:mode:nonsense"))
    assert store.get_settings("7")["quiet_from"] is None and store.get_settings("7")["mode"] == "every"


def test_pause_and_resume(bot):
    linked(bot)
    the_bot, client, _, store = bot
    the_bot.handle(message("/pause"))
    assert [label for label, _ in client.sent[-1]["buttons"][0]] == ["2 hours", "Until 08:00", "Until I resume"]
    the_bot.handle(press("pause:2h"))
    assert store.get_settings("7")["paused_until"] == "2026-12-05T17:00:00+00:00"
    the_bot.handle(press("pause:morning"))
    assert store.get_settings("7")["paused_until"] == "2026-12-06T08:00:00+00:00"
    the_bot.handle(message("/resume"))
    assert store.get_settings("7")["paused_until"] is None


def test_unlink_deletes_the_link_and_stops_delivery(bot):
    linked(bot)
    the_bot, client, links, store = bot
    the_bot.handle(message("/unlink"))
    assert links.chat_for("7") is None and store.get_settings("7")["delivery"] is False
    assert "Disconnected" in client.sent[-1]["text"]


def test_no_reply_mentions_money_or_another_bet(bot):
    linked(bot)
    the_bot, client, _, store = bot
    store.add_bet("7", None, [LEG], now=NOW)
    for text in ("/help", "/bets", "/settings", "/pause", "/resume", "/whatever", "/unlink", "/start"):
        the_bot.handle(message(text))
    for sent in client.sent:
        assert not any(word in sent["text"].lower() for word in BANNED), sent["text"]


def test_updates_without_text_are_ignored(bot):
    the_bot, client, _, _ = bot
    the_bot.handle({"update_id": 3, "message": {"message_id": 1, "chat": {"id": CHAT, "type": "private"}}})
    the_bot.handle({"update_id": 4, "edited_message": {}})
    assert client.sent == []
