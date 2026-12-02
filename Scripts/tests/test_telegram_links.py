"""The bot's link store (tracker D143 phase 3): one-time codes, chat links and live-message ids in their own file."""
import hashlib
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from web_app.telegram_links import CODE_TTL, LinkStore, default_path

NOW = datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc)


@pytest.fixture()
def links(tmp_path):
    store = LinkStore(tmp_path / "tg.db")
    yield store
    store.close()


def test_default_path_follows_the_setting(monkeypatch, tmp_path):
    monkeypatch.setenv("SPIX_TELEGRAM_BOT_DB", str(tmp_path / "x.db"))
    assert default_path() == tmp_path / "x.db"


def test_a_code_links_a_chat_once(links):
    code = links.new_code("7", now=NOW)
    assert 20 <= len(code) <= 64 and code.replace("-", "").replace("_", "").isalnum()
    assert links.redeem(code, 555, now=NOW + timedelta(minutes=1)) == ("linked", "7")
    assert links.chat_for("7") == 555 and links.user_for(555) == "7"
    assert links.redeem(code, 555, now=NOW + timedelta(minutes=2)) == ("used", None)


def test_only_the_hash_is_stored(links, tmp_path):
    code = links.new_code("7", now=NOW)
    rows = sqlite3.connect(str(tmp_path / "tg.db")).execute("SELECT code_hash FROM link_codes").fetchall()
    assert rows == [(hashlib.sha256(code.encode()).hexdigest(),)]


def test_expired_and_unknown_codes(links):
    code = links.new_code("7", now=NOW)
    assert links.redeem(code, 555, now=NOW + CODE_TTL + timedelta(seconds=1)) == ("expired", None)
    assert links.redeem("nope", 555, now=NOW) == ("unknown", None)
    assert links.redeem("", 555, now=NOW) == ("unknown", None)
    assert links.chat_for("7") is None


def test_a_new_code_cancels_the_old_one(links):
    first = links.new_code("7", now=NOW)
    second = links.new_code("7", now=NOW + timedelta(seconds=5))
    assert links.redeem(first, 555, now=NOW + timedelta(seconds=6)) == ("used", None)
    assert links.redeem(second, 555, now=NOW + timedelta(seconds=7)) == ("linked", "7")


def test_codes_per_hour_are_capped(links):
    for i in range(5):
        links.new_code("7", now=NOW + timedelta(minutes=i))
    with pytest.raises(LinkStore.TooMany):
        links.new_code("7", now=NOW + timedelta(minutes=10))
    assert links.new_code("7", now=NOW + timedelta(minutes=61))


def test_a_chat_linked_to_another_account_is_refused(links):
    links.redeem(links.new_code("7", now=NOW), 555, now=NOW)
    assert links.redeem(links.new_code("8", now=NOW), 555, now=NOW) == ("chat_taken", None)
    assert links.user_for(555) == "7"


def test_relinking_from_a_new_chat_moves_the_link(links):
    links.redeem(links.new_code("7", now=NOW), 555, now=NOW)
    links.set_live_message("7", 3, 555, 9001)
    assert links.redeem(links.new_code("7", now=NOW), 666, now=NOW) == ("linked", "7")
    assert links.chat_for("7") == 666 and links.user_for(555) is None
    assert links.live_message("7", 3) is None


def test_unlink_deletes_the_chat_and_its_live_messages(links):
    links.redeem(links.new_code("7", now=NOW), 555, now=NOW)
    links.set_live_message("7", 3, 555, 9001)
    assert links.live_message("7", 3) == 9001
    assert links.unlink_user("7") == 555
    assert links.chat_for("7") is None and links.live_message("7", 3) is None
    assert links.unlink_user("7") is None


def test_linked_at_and_offset(links):
    links.redeem(links.new_code("7", now=NOW), 555, now=NOW)
    assert links.link("7")["linked_at"] == NOW.isoformat()
    assert links.offset() == 0
    links.set_offset(42)
    assert links.offset() == 42
