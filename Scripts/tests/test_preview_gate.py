"""The preview password (tracker D147): off by default, the page and the 401, the cookie, throttling, the Stripe
webhook let through, the visitor's address behind Tailscale Funnel, and the security headers."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Scripts" / "rag_ingest"))
sys.path.insert(0, str(ROOT / "Scripts"))

from web_app import preview_gate as gate  # noqa: E402

PW = "friends-only-2026"


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def build(throttle=None):
    app = FastAPI()

    @app.get("/")
    def home():
        return {"page": "home"}

    @app.get("/api/thing")
    def thing():
        return {"thing": 1}

    @app.post("/webhooks/stripe")
    def stripe():
        return {"received": True}

    app.add_middleware(gate.PreviewGate, throttle=throttle)
    return app


@pytest.fixture()
def on(monkeypatch):
    monkeypatch.setenv("SPIX_PREVIEW_PASSWORD", PW)
    monkeypatch.setenv("JWT_SECRET", "test-secret")


def https(app):
    return TestClient(app, base_url="https://testserver", follow_redirects=False)


def sign_in(client, password=PW, next_path="/"):
    return client.post("/preview-gate", data={"password": password, "next": next_path})


def test_off_by_default_changes_nothing_but_the_headers():
    response = TestClient(build()).get("/api/thing")
    assert response.status_code == 200 and response.json() == {"thing": 1}
    assert response.headers["x-frame-options"] == "DENY" and response.headers["x-content-type-options"] == "nosniff"
    assert "strict-transport-security" not in response.headers


def test_pages_get_the_password_page_and_apis_a_401(on):
    client = https(build())
    page = client.get("/app?tab=live")
    assert page.status_code == 401 and "private preview" in page.text and "18+" in page.text
    assert "GamCare" in page.text and 'value="/app?tab=live"' in page.text and "home" not in page.text
    assert page.headers["cache-control"] == "no-store" and page.headers["x-robots-tag"] == "noindex"
    api = client.get("/api/thing")
    assert api.status_code == 401 and api.json() == {"detail": "preview_password_required"}
    assert client.get("/static/app.js").status_code == 401
    assert client.get("/robots.txt").text == "User-agent: *\nDisallow: /\n"


def test_the_right_password_sets_a_signed_cookie_and_opens_everything(on):
    client = https(build())
    answer = sign_in(client, next_path="/app?tab=live")
    assert answer.status_code == 303 and answer.headers["location"] == "/app?tab=live"
    cookie = answer.headers["set-cookie"]
    for part in ("HttpOnly", "Secure", "SameSite=Lax", "Path=/", f"Max-Age={30 * 86400}"):
        assert part in cookie
    assert client.get("/api/thing").json() == {"thing": 1}
    assert client.get("/").json() == {"page": "home"}
    assert client.get("/preview-gate").status_code == 303


def test_plain_http_on_the_tailnet_gets_a_cookie_without_secure(on):
    client = TestClient(build(), follow_redirects=False)
    assert "Secure" not in sign_in(client).headers["set-cookie"]
    assert client.get("/api/thing").status_code == 200


def test_a_wrong_password_says_so(on):
    answer = sign_in(https(build()), password="guess")
    assert answer.status_code == 401 and "is not right" in answer.text and "set-cookie" not in answer.headers


def test_cookie_is_refused_when_forged_expired_or_the_password_changes(on, monkeypatch):
    good = gate.make_cookie(PW)
    assert gate.cookie_ok(good, PW)
    expires, mac = good.split(".")
    assert not gate.cookie_ok(f"{int(expires) + 999}.{mac}", PW)
    assert not gate.cookie_ok(f"{expires}.{'0' * 64}", PW)
    assert not gate.cookie_ok(good, "new-password")
    assert not gate.cookie_ok(gate.make_cookie(PW, now=0), PW)
    assert not gate.cookie_ok("rubbish", PW) and not gate.cookie_ok(None, PW)
    monkeypatch.setenv("JWT_SECRET", "rotated")
    assert not gate.cookie_ok(good, PW)


def test_changing_the_password_signs_everyone_out(on, monkeypatch):
    client = https(build())
    sign_in(client)
    assert client.get("/api/thing").status_code == 200
    monkeypatch.setenv("SPIX_PREVIEW_PASSWORD", "next-password")
    assert client.get("/api/thing").status_code == 401


def test_wrong_passwords_are_throttled_per_client(on):
    clock = Clock()
    client = https(build(gate.Throttle(clock=clock)))
    for _ in range(5):
        assert sign_in(client, password="nope").status_code == 401
    blocked = sign_in(client)  # even the right password waits
    assert blocked.status_code == 429 and "Try again in a minute" in blocked.text and blocked.headers["retry-after"] == "60"
    clock.t += 61
    assert sign_in(client).status_code == 303


def test_throttle_counts_each_forwarded_visitor_and_the_whole_site():
    clock = Clock()
    throttle = gate.Throttle(per_client=2, overall=3, clock=clock)
    throttle.wrong("1.1.1.1"), throttle.wrong("1.1.1.1")
    assert throttle.blocked("1.1.1.1") and not throttle.blocked("2.2.2.2")
    throttle.wrong("2.2.2.2")
    assert throttle.blocked("3.3.3.3")  # the site-wide limit
    clock.t += 61
    assert not throttle.blocked("1.1.1.1") and not throttle.blocked("3.3.3.3")


def test_funnel_visitors_are_told_apart(on):
    funnel = TestClient(build(gate.Throttle(clock=Clock())), base_url="https://testserver", follow_redirects=False,
                        client=("127.0.0.1", 50000))
    for _ in range(5):
        funnel.post("/preview-gate", data={"password": "nope"}, headers={"X-Forwarded-For": "203.0.113.7"})
    assert funnel.post("/preview-gate", data={"password": PW},
                       headers={"X-Forwarded-For": "203.0.113.7"}).status_code == 429
    assert funnel.post("/preview-gate", data={"password": PW},
                       headers={"X-Forwarded-For": "198.51.100.4"}).status_code == 303


@pytest.mark.parametrize("peer, forwarded, expected", [
    ("127.0.0.1", "203.0.113.7", "203.0.113.7"),
    ("::1", "203.0.113.7", "203.0.113.7"),
    ("127.0.0.1", "6.6.6.6, 203.0.113.7", "203.0.113.7"),  # only the last entry, the one tailscaled wrote
    ("127.0.0.1", None, "127.0.0.1"),
    ("100.101.102.103", "6.6.6.6", "100.101.102.103"),  # a tailnet device reaching port 8000 directly
    ("203.0.113.9", "6.6.6.6", "203.0.113.9"),
])
def test_forwarded_address_is_believed_only_from_loopback(peer, forwarded, expected):
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded else []
    assert gate.client_ip({"client": (peer, 5000), "headers": headers}) == expected


def test_https_is_read_from_the_proxy_only_from_loopback():
    proto = [(b"x-forwarded-proto", b"https")]
    assert gate.is_https({"client": ("127.0.0.1", 1), "headers": proto, "scheme": "http"})
    assert not gate.is_https({"client": ("100.64.0.9", 1), "headers": proto, "scheme": "http"})
    assert gate.is_https({"client": ("100.64.0.9", 1), "headers": [], "scheme": "https"})


def test_the_stripe_webhook_is_let_through_and_nothing_else(on):
    client = https(build())
    assert client.post("/webhooks/stripe").json() == {"received": True}
    assert client.get("/webhooks/stripe").status_code == 401


def test_next_cannot_leave_the_site(on):
    for target in ("https://evil.example", "//evil.example", "/\\evil.example", "javascript:alert(1)"):
        assert sign_in(https(build()), next_path=target).headers["location"] == "/"


def test_hsts_only_on_https():
    assert https(build()).get("/").headers["strict-transport-security"] == "max-age=15552000"


def test_neither_password_nor_cookie_is_logged(on, caplog):
    caplog.set_level(logging.DEBUG)
    clock = Clock()
    client = https(build(gate.Throttle(per_client=1, clock=clock)))
    sign_in(client, password="wrong-guess-123")
    sign_in(client)
    clock.t += 61
    cookie = sign_in(client).headers["set-cookie"].split(";")[0].split("=", 1)[1]
    for secret in (PW, "wrong-guess-123", cookie):
        assert secret not in caplog.text


def test_the_real_app_is_gated_when_on(on):
    from web_app import api

    client = https(api.app)
    assert client.get("/api/health/platform").status_code == 401
    assert client.get("/").status_code == 401
    sign_in(client)
    assert client.get("/").status_code == 200


def test_a_second_site_on_the_same_host_keeps_its_own_cookie(on, monkeypatch):
    # Cookies are per host, not per port: staging on 8001 must not overwrite production's cookie on 8000 (D149).
    client = https(build())
    assert sign_in(client).headers["set-cookie"].startswith("spix_preview=")
    monkeypatch.setenv("SPIX_PREVIEW_COOKIE", "spix_preview_staging")
    assert client.get("/api/thing").status_code == 401  # production's cookie is not read here
    assert sign_in(client).headers["set-cookie"].startswith("spix_preview_staging=")
    assert client.get("/api/thing").status_code == 200


@pytest.mark.parametrize("bad", ["", "  ", "a;b", "a=b", "x" * 41, "spix preview"])
def test_a_bad_cookie_name_falls_back_to_the_default(monkeypatch, bad):
    monkeypatch.setenv("SPIX_PREVIEW_COOKIE", bad)
    assert gate.cookie_name() == "spix_preview"
