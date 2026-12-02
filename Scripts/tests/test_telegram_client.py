"""The SpixTracker bot's Telegram client (tracker D143 phase 3): errors sorted into kinds, the token never in text."""
import json
import logging

import httpx
import pytest

from web_app.telegram_bot.client import TelegramClient, TelegramError, redact

TOKEN = "123456:SECRET-token_value"


def client_answering(status, body, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(request)
        return httpx.Response(status, json=body)
    return TelegramClient(TOKEN, transport=httpx.MockTransport(handler))


def error(status, description, **parameters):
    body = {"ok": False, "error_code": status, "description": description}
    if parameters:
        body["parameters"] = parameters
    with pytest.raises(TelegramError) as caught:
        client_answering(status, body).send_message(1, "hi")
    assert TOKEN not in str(caught.value) and "SECRET" not in repr(caught.value)
    return caught.value


def test_send_message_posts_plain_text_without_previews():
    seen = []
    client = client_answering(200, {"ok": True, "result": {"message_id": 77}}, seen)
    assert client.send_message(5, "Leg won", silent=True, buttons=[[("Mute this bet", "mute:3")]]) == 77
    sent = json.loads(seen[0].content)
    assert seen[0].url.path.endswith("/sendMessage")
    assert sent["chat_id"] == 5 and sent["text"] == "Leg won" and sent["disable_notification"] is True
    assert sent["link_preview_options"] == {"is_disabled": True} and "parse_mode" not in sent
    assert sent["reply_markup"] == {"inline_keyboard": [[{"text": "Mute this bet", "callback_data": "mute:3"}]]}


def test_edit_get_updates_and_callbacks():
    seen = []
    client = client_answering(200, {"ok": True, "result": True}, seen)
    client.edit_message(5, 77, "live")
    client.answer_callback("abc", "Muted")
    assert [r.url.path.rsplit("/", 1)[1] for r in seen] == ["editMessageText", "answerCallbackQuery"]
    updates = client_answering(200, {"ok": True, "result": [{"update_id": 9}]})
    assert updates.get_updates(offset=9, timeout=0) == [{"update_id": 9}]


def test_errors_are_sorted_into_kinds():
    assert error(403, "Forbidden: bot was blocked by the user").kind == "blocked"
    assert error(403, "Forbidden: user is deactivated").kind == "blocked"
    assert error(400, "Bad Request: chat not found").kind == "chat_gone"
    assert error(400, "Bad Request: message is not modified: specified new message content").kind == "not_modified"
    assert error(400, "Bad Request: message to edit not found").kind == "message_gone"
    assert error(400, "Bad Request: message can't be edited").kind == "message_gone"
    assert error(400, "Bad Request: message is too long").kind == "bad_request"
    limited = error(429, "Too Many Requests: retry after 7", retry_after=7)
    assert limited.kind == "rate_limited" and limited.retry_after == 7
    assert error(502, "Bad Gateway").kind == "server"
    assert error(401, "Unauthorized").kind == "unauthorized"


def test_network_trouble_never_shows_the_url():
    def handler(request):
        raise httpx.ConnectError(f"cannot reach {request.url}")
    client = TelegramClient(TOKEN, transport=httpx.MockTransport(handler))
    with pytest.raises(TelegramError) as caught:
        client.send_message(1, "hi")
    assert caught.value.kind == "network"
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert TOKEN not in str(caught.value)


def test_redact():
    assert redact(f"https://api.telegram.org/bot{TOKEN}/sendMessage failed", TOKEN) == \
        "https://api.telegram.org/bot<token>/sendMessage failed"
    assert redact("bot987:abc/getMe", None) == "bot<token>/getMe"


def test_an_empty_token_is_refused():
    with pytest.raises(ValueError):
        TelegramClient("")


def test_no_log_line_carries_the_token(caplog):
    caplog.set_level(logging.DEBUG)
    client_answering(200, {"ok": True, "result": {"message_id": 1}}).send_message(1, "hi")
    with pytest.raises(TelegramError):
        client_answering(403, {"ok": False, "error_code": 403, "description": "Forbidden"}).send_message(1, "hi")
    assert all(TOKEN not in record.getMessage() for record in caplog.records)
