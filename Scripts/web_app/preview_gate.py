"""A password in front of the whole website while it is a preview for friends (tracker D147).

Off unless ``SPIX_PREVIEW_PASSWORD`` is set. On, every route answers with a small password page (an API route with a
401 JSON) until the visitor enters the password. The answer is a signed cookie: an expiry and an HMAC of it under a
key made from ``JWT_SECRET`` and the password, so changing either ends every visitor's cookie. Wrong passwords are
throttled per client and across the site. The password and the cookie are never logged.

The only route let through is Stripe's webhook, which Stripe calls server to server and which checks its own
signature. ``/robots.txt`` is answered by the gate itself, asking every crawler to stay out. ``SPIX_PREVIEW_COOKIE``
names the cookie for a second site on the same host (staging, D149).

Behind Tailscale Funnel every request reaches the website from 127.0.0.1. tailscaled replaces X-Forwarded-For with the
visitor's address and sets X-Forwarded-Proto to https, so those two headers are believed only when the direct peer is
loopback, and then only their last entry. The same middleware adds the usual security headers to every answer, gate
on or off.
"""
from __future__ import annotations

import hashlib
import hmac
import html
import json
import logging
import os
import re
import secrets
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Tuple
from urllib.parse import parse_qs

logger = logging.getLogger("web_app.preview_gate")

# SPIX_PREVIEW_COOKIE renames it: cookies are per host, not per port, so staging on 8001 needs its own name.
COOKIE = "spix_preview"
COOKIE_DAYS = 30
FORM_PATH = "/preview-gate"
EXEMPT = {("POST", "/webhooks/stripe")}  # Stripe calls it server to server; it checks its own signature
API_PREFIXES = ("/api/", "/auth/", "/webhooks/")
PER_CLIENT, GLOBAL, WINDOW = 5, 30, 60.0  # wrong passwords allowed per WINDOW seconds
MAX_FORM = 4096
LOOPBACK = {"127.0.0.1", "::1"}
_PROCESS_KEY = secrets.token_bytes(32)  # only when JWT_SECRET is missing: cookies then last until a restart


def password() -> str:
    return os.environ.get("SPIX_PREVIEW_PASSWORD", "")


def cookie_name() -> str:
    """Another site on the same host (staging, D149) needs its own name, or the two sign each other out."""
    name = os.environ.get("SPIX_PREVIEW_COOKIE", "").strip()
    return name if re.fullmatch(r"[A-Za-z0-9_]{1,40}", name) else COOKIE


def _key(pw: str) -> bytes:
    base = os.environ.get("JWT_SECRET", "").encode() or _PROCESS_KEY
    return hmac.new(base, b"spix-preview-gate\x00" + pw.encode(), hashlib.sha256).digest()


def make_cookie(pw: str, now: Optional[float] = None) -> str:
    expires = int((now if now is not None else time.time()) + COOKIE_DAYS * 86400)
    mac = hmac.new(_key(pw), f"v1|{expires}".encode(), hashlib.sha256).hexdigest()
    return f"{expires}.{mac}"


def cookie_ok(value: Optional[str], pw: str, now: Optional[float] = None) -> bool:
    if not value or "." not in value:
        return False
    expires, _, mac = value.partition(".")
    if not expires.isdigit() or int(expires) < (now if now is not None else time.time()):
        return False
    good = hmac.new(_key(pw), f"v1|{expires}".encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(mac.encode(), good.encode())


def password_ok(given: str, pw: str) -> bool:
    return hmac.compare_digest(hashlib.sha256(given.encode()).digest(), hashlib.sha256(pw.encode()).digest())


# The visitor's address and scheme --------------------------------------------------------------------------------

def _header(scope: Dict[str, Any], name: bytes) -> Optional[str]:
    for key, value in scope.get("headers") or []:
        if key.lower() == name:
            return value.decode("latin1")
    return None


def _behind_proxy(scope: Dict[str, Any]) -> bool:
    client = scope.get("client")
    return bool(client) and client[0] in LOOPBACK


def client_ip(scope: Dict[str, Any]) -> str:
    """The direct peer, or the last X-Forwarded-For entry when the peer is loopback (tailscaled's Funnel proxy)."""
    client = scope.get("client")
    host = client[0] if client else "unknown"
    if host in LOOPBACK:
        forwarded = [part.strip() for part in (_header(scope, b"x-forwarded-for") or "").split(",") if part.strip()]
        if forwarded:
            return forwarded[-1]
    return host


def is_https(scope: Dict[str, Any]) -> bool:
    if scope.get("scheme") == "https":
        return True
    proto = (_header(scope, b"x-forwarded-proto") or "").split(",")[-1].strip().lower()
    return _behind_proxy(scope) and proto == "https"


# Throttle -------------------------------------------------------------------------------------------------------

class Throttle:
    def __init__(self, per_client: int = PER_CLIENT, overall: int = GLOBAL, window: float = WINDOW,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.per_client, self.overall, self.window, self.clock = per_client, overall, window, clock
        self._clients: Dict[str, Deque[float]] = {}
        self._all: Deque[float] = deque()
        self._lock = threading.Lock()

    def _trim(self, times: Deque[float], now: float) -> None:
        while times and times[0] <= now - self.window:
            times.popleft()

    def blocked(self, ip: str) -> bool:
        with self._lock:
            now = self.clock()
            self._trim(self._all, now)
            times = self._clients.get(ip)
            if times is not None:
                self._trim(times, now)
                if not times:
                    del self._clients[ip]
                    times = None
            return len(self._all) >= self.overall or (times is not None and len(times) >= self.per_client)

    def wrong(self, ip: str) -> None:
        with self._lock:
            now = self.clock()
            self._all.append(now)
            self._clients.setdefault(ip, deque()).append(now)
            if len(self._clients) > 10_000:  # a flood of addresses: forget the quietest instead of growing
                for stale in [k for k, v in self._clients.items() if not v or v[-1] <= now - self.window]:
                    del self._clients[stale]


# The page -------------------------------------------------------------------------------------------------------

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow"><title>Spix preview</title>
<style>
:root{{--bg:#F2FFFA;--ink:#0E1B2C;--muted:#4A5A6A;--accent:#0246A4;--on-accent:#F2FFFA;--line:#C9D8E6;--warn:#8A2B12}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111316;--ink:#F2FFFA;--muted:#A9B4BF;--accent:#88B4F2;
--on-accent:#111316;--line:#2A3038;--warn:#F2A48C}}}}
*{{box-sizing:border-box}}
body{{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);color:var(--ink);
font:16px/1.5 Archivo,system-ui,-apple-system,"Segoe UI",sans-serif;padding:24px 16px}}
main{{width:100%;max-width:360px}}
h1{{font-size:28px;margin:0 0 4px;color:var(--accent);letter-spacing:-0.01em}}
p{{margin:0 0 20px;color:var(--muted)}}
label{{display:block;font-weight:600;margin-bottom:6px}}
input{{width:100%;font:inherit;padding:12px;border:1px solid var(--line);border-radius:4px;background:transparent;
color:var(--ink)}}
input:focus{{outline:2px solid var(--accent);outline-offset:1px}}
button{{margin-top:12px;width:100%;font:inherit;font-weight:600;padding:12px;border:0;border-radius:4px;
background:var(--accent);color:var(--on-accent);cursor:pointer}}
.note{{color:var(--warn);margin:12px 0 0}}
footer{{margin-top:32px;font-size:13px;color:var(--muted)}}
</style></head>
<body><main>
<h1>Spix</h1><p>This is a private preview. Enter the password to continue.</p>
<form method="post" action="{action}">
<label for="pw">Password</label>
<input id="pw" name="password" type="password" autocomplete="current-password" required autofocus>
<input type="hidden" name="next" value="{next}">
<button type="submit">Continue</button>
</form>{note}
<footer>18+. Gambling can be addictive: GamCare 0808 8020 133, begambleaware.org.</footer>
</main></body></html>"""

NOTES = {"wrong": "That password is not right.", "throttled": "Too many tries. Try again in a minute."}
ROBOTS = b"User-agent: *\nDisallow: /\n"


def _safe_next(target: str) -> str:
    """Only a path on this site: no other host, no scheme, no backslash tricks."""
    if not target.startswith("/") or target.startswith("//") or "\\" in target or any(ord(c) < 32 for c in target):
        return "/"
    return target[:2000]


def page(next_path: str, note: Optional[str] = None) -> bytes:
    note_html = f'<p class="note" role="alert">{html.escape(NOTES[note])}</p>' if note else ""
    return PAGE.format(action=FORM_PATH, next=html.escape(_safe_next(next_path), quote=True),
                       note=note_html).encode()


# The middleware -------------------------------------------------------------------------------------------------

def security_headers(scope: Dict[str, Any]) -> List[Tuple[bytes, bytes]]:
    headers = [(b"x-content-type-options", b"nosniff"), (b"x-frame-options", b"DENY"),
               (b"content-security-policy", b"frame-ancestors 'none'"),
               (b"referrer-policy", b"strict-origin-when-cross-origin")]
    if is_https(scope):
        headers.append((b"strict-transport-security", b"max-age=15552000"))
    return headers


class PreviewGate:
    """Pure ASGI, so the live event stream passes through untouched."""

    def __init__(self, app: Any, throttle: Optional[Throttle] = None) -> None:
        self.app, self.throttle = app, throttle or Throttle()

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "websocket" and password() and not cookie_ok(_cookie(scope), password()):
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        extra = security_headers(scope)

        async def send_with_headers(message: Dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                names = {k.lower() for k, _ in message.get("headers") or []}
                message = {**message, "headers": [*(message.get("headers") or []),
                                                  *[(k, v) for k, v in extra if k not in names]]}
            await send(message)

        pw = password()
        method, path = scope.get("method", "GET"), scope.get("path", "/")
        if not pw or (method, path) in EXEMPT or cookie_ok(_cookie(scope), pw):
            if pw and path == FORM_PATH and method == "GET":
                await _respond(send_with_headers, 303, b"", [(b"location", b"/")])
                return
            await self.app(scope, receive, send_with_headers)
            return
        if path == "/robots.txt":
            await _respond(send_with_headers, 200, ROBOTS, [(b"content-type", b"text/plain; charset=utf-8")])
            return
        if path == FORM_PATH and method == "POST":
            await self._submit(scope, receive, send_with_headers, pw)
            return
        if path.startswith(API_PREFIXES):
            body = json.dumps({"detail": "preview_password_required"}).encode()
            await _respond(send_with_headers, 401, body, [(b"content-type", b"application/json")])
            return
        query = scope.get("query_string", b"").decode("latin1")
        await _html(send_with_headers, 401, page(path + (f"?{query}" if query else "")))

    async def _submit(self, scope: Dict[str, Any], receive: Any, send: Any, pw: str) -> None:
        form = parse_qs((await _read_body(receive)).decode("utf-8", "replace"))
        given, next_path = (form.get("password") or [""])[0], _safe_next((form.get("next") or ["/"])[0])
        ip = client_ip(scope)
        if self.throttle.blocked(ip):
            logger.warning("Preview gate: too many wrong passwords; waiting a minute")
            await _html(send, 429, page(next_path, "throttled"), [(b"retry-after", b"60")])
            return
        if not password_ok(given, pw):
            self.throttle.wrong(ip)
            await _html(send, 401, page(next_path, "wrong"))
            return
        cookie = f"{cookie_name()}={make_cookie(pw)}; Max-Age={COOKIE_DAYS * 86400}; Path=/; HttpOnly; SameSite=Lax"
        if is_https(scope):
            cookie += "; Secure"
        await _respond(send, 303, b"", [(b"location", next_path.encode("latin1", "replace")),
                                         (b"set-cookie", cookie.encode()), (b"cache-control", b"no-store")])


def _cookie(scope: Dict[str, Any]) -> Optional[str]:
    raw = _header(scope, b"cookie") or ""
    for part in raw.split(";"):
        name, _, value = part.strip().partition("=")
        if name == cookie_name():
            return value
    return None


async def _read_body(receive: Any) -> bytes:
    body = b""
    while True:
        message = await receive()
        body += message.get("body", b"")
        if len(body) > MAX_FORM:
            return b""
        if not message.get("more_body"):
            return body


async def _respond(send: Any, status: int, body: bytes, headers: Iterable[Tuple[bytes, bytes]] = ()) -> None:
    await send({"type": "http.response.start", "status": status,
                "headers": [*headers, (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


async def _html(send: Any, status: int, body: bytes, headers: Iterable[Tuple[bytes, bytes]] = ()) -> None:
    await _respond(send, status, body, [(b"content-type", b"text/html; charset=utf-8"),
                                        (b"cache-control", b"no-store"), (b"x-robots-tag", b"noindex"), *headers])
