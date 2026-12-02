"""The website's Telegram link routes (tracker D143 phase 3), behind ``SPIX_TELEGRAM_BOT``."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from data_platform.services.bet_tracker_store import Store
from web_app.routers import telegram
from web_app.telegram_links import LinkStore

MEMBER = {"id": 7, "tier": "free", "status": "active"}


@pytest.fixture()
def site(tmp_path, monkeypatch):
    monkeypatch.setenv("SPIX_TELEGRAM_BOT", "on")
    monkeypatch.setenv("SPIX_TELEGRAM_BOT_DB", str(tmp_path / "tg.db"))
    monkeypatch.setenv("SPIX_BET_TRACKER_DB", str(tmp_path / "bt.db"))
    app = FastAPI()
    app.include_router(telegram.router)
    who = {"user": MEMBER}
    app.dependency_overrides[telegram.get_current_user] = lambda: who["user"]
    return TestClient(app), who, tmp_path


def test_off_is_a_404(site, monkeypatch):
    client, _, _ = site
    monkeypatch.setenv("SPIX_TELEGRAM_BOT", "")
    assert client.get("/api/telegram").status_code == 404
    assert client.post("/api/telegram/link").status_code == 404
    assert client.delete("/api/telegram/link").status_code == 404


def test_signing_in_is_required(site):
    client, who, _ = site
    who["user"] = None
    assert client.get("/api/telegram").status_code == 401
    assert client.post("/api/telegram/link").status_code == 401


def test_a_link_is_a_deep_link_with_the_privacy_line(site, monkeypatch):
    client, _, tmp_path = site
    monkeypatch.setenv("SPIX_TELEGRAM_BOT_USERNAME", "SpixTrackerBot")
    body = client.post("/api/telegram/link").json()
    assert body["url"].startswith("https://t.me/SpixTrackerBot?start=")
    assert body["expires_in"] == 600 and "deletes it" in body["privacy"]
    code = body["url"].split("start=")[1]
    with LinkStore(tmp_path / "tg.db") as links:
        assert links.redeem(code, 555) == ("linked", "7")
    status = client.get("/api/telegram").json()
    assert status["linked"] is True and status["bot"] == "SpixTrackerBot" and status["linked_at"]
    assert "chat_id" not in status


def test_status_before_linking(site):
    client, _, _ = site
    assert client.get("/api/telegram").json() == {"linked": False, "linked_at": None, "bot": "SpixTrackerBot"}


def test_too_many_codes(site):
    client, _, _ = site
    for _ in range(5):
        assert client.post("/api/telegram/link").status_code == 200
    answer = client.post("/api/telegram/link")
    assert answer.status_code == 429 and answer.json()["detail"]["kind"] == "too_many"


def test_unlink_deletes_the_link_and_stops_delivery(site):
    client, _, tmp_path = site
    code = client.post("/api/telegram/link").json()["url"].split("start=")[1]
    with LinkStore(tmp_path / "tg.db") as links:
        links.redeem(code, 555)
    assert client.delete("/api/telegram/link").json() == {"linked": False}
    with LinkStore(tmp_path / "tg.db") as links:
        assert links.chat_for("7") is None
    with Store(tmp_path / "bt.db") as store:
        assert store.get_settings("7")["delivery"] is False
