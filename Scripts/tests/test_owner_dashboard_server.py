"""The owner dashboard's server (tracker D67): routes, "Update now", and a localhost-only bind."""
import http.client
import threading
from datetime import datetime, timezone

import pytest

from Scripts.data_platform.services.refresh_coordination import RefreshBusy
from Scripts.ops.owner_dashboard import __main__ as server, store, sync


@pytest.fixture
def conn(tmp_path):
    connection = store.connect(tmp_path / "owner_dashboard.db")
    yield connection
    connection.close()


def meta(conn, key):
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def test_routes_serve_both_pages_the_stylesheet_and_404(conn):
    status, kind, body = server.route(conn, "/", {"kind": "value"})
    assert (status, kind) == (200, "text/html; charset=utf-8") and b"No settled Value picks yet" in body
    status, kind, body = server.route(conn, "/history", {"day": "2026-11-03"})
    assert status == 200 and b"No played matches with picks yet" in body
    status, kind, body = server.route(conn, "/dashboard.css", {})
    assert (status, kind) == (200, "text/css; charset=utf-8") and b"--chart-1: #0A6D37" in body
    for path in ("/nope", "/fonts/../../.env", "/fonts/other.woff2", "/static/style.css"):
        assert server.route(conn, path, {})[0] == 404


def test_the_report_route_opens_a_league(conn):
    conn.execute("INSERT INTO matches (fixture_api_id, league, kickoff, status) VALUES ('1', 'EPL', "
                 "'2026-11-07T15:00:00Z', 'FT')")
    conn.execute("INSERT INTO most_likely (fixture_api_id, position, market, side, line, label, chance, version, "
                 "outcome) VALUES ('1', 0, 'goals', 'over', 1.5, 'Over 1.5 goals', 0.8, 'recommendations.v1', 'hit')")
    body = server.route(conn, "/", {"league": "EPL"})[2].decode()
    assert "· All markets · Premier League</span>" in body


def test_update_now_runs_one_update_and_a_busy_refresh_is_reported_not_raised(conn, monkeypatch):
    calls, busy = [], {"value": False}
    monkeypatch.setattr(sync, "log_most_likely", lambda c, p, *, now, gate: calls.append("most_likely") or
                        {"logged": 2, "picks": 5, "skipped_busy": False})

    def log_value(c, *, load_rows, today):
        calls.append("value")
        if busy["value"]:
            raise RefreshBusy("refresh running")
        return {"picks": 1}

    monkeypatch.setattr(sync, "log_value", log_value)
    monkeypatch.setattr(sync, "grade", lambda c, p, *, now, gate: calls.append("grade") or
                        {"graded": 5, "pending": 0, "skipped_busy": False})
    first = datetime(2026, 11, 4, 14, 0, tzinfo=timezone.utc)
    result = server.update(conn, "platform.db", now=first)
    assert calls == ["most_likely", "value", "grade"] and result["busy"] is False
    assert meta(conn, "updated_at") == "2026-11-04T14:00:00Z"
    busy["value"] = True
    result = server.update(conn, "platform.db", now=datetime(2026, 11, 4, 15, 0, tzinfo=timezone.utc))
    assert result["busy"] is True and result["value"]["skipped_busy"] is True
    assert calls[3:] == ["most_likely", "value", "grade"]  # the rest of the update still runs, gated
    assert meta(conn, "updated_at") == "2026-11-04T14:00:00Z" and meta(conn, "skipped_at") == "2026-11-04T15:00:00Z"
    page = server.route(conn, "/", {})[2].decode()
    assert "skipped" in page and "daily refresh" in page
    busy["value"] = False
    server.update(conn, "platform.db", now=datetime(2026, 11, 4, 16, 0, tzinfo=timezone.utc))
    assert "skipped" not in server.route(conn, "/", {})[2].decode()


def request(port, method, path, headers=None, body=None):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    client.request(method, path, body=body, headers=headers or {})
    response = client.getresponse()
    out = response.status, response.getheader("Location"), response.read()
    client.close()
    return out


def test_the_server_binds_localhost_only_and_refuses_other_sites(conn):
    updates, seen = [], {}
    httpd = server.make_server(conn, 0, run_update=lambda: updates.append(1))
    host, port = httpd.server_address[:2]
    form = {"Content-Type": "application/x-www-form-urlencoded"}

    def visit():  # the requests run beside the server; the server keeps the test's thread, as it does in main()
        try:
            seen["page"] = request(port, "GET", "/")[0]
            seen["rebinding"] = request(port, "GET", "/", {"Host": "evil.example"})[0]
            seen["other site"] = request(port, "POST", "/update", dict(form, Origin="https://evil.example"),
                                         "back=/")[0]
            seen["updates before"] = list(updates)
            seen["update"] = request(port, "POST", "/update", dict(form, Origin=f"http://127.0.0.1:{port}"),
                                     "back=%2Fhistory%3Fday%3D2026-11-03")[:2]
            seen["off-site back"] = request(port, "POST", "/update", form, "back=https://evil.example")[1]
        finally:
            httpd.shutdown()

    worker = threading.Thread(target=visit)
    worker.start()
    httpd.serve_forever()
    httpd.server_close()
    worker.join(timeout=5)
    assert host == "127.0.0.1" and not worker.is_alive()
    assert seen == {"page": 200, "rebinding": 403, "other site": 403, "updates before": [],
                    "update": (303, "/history?day=2026-11-03"), "off-site back": "/"}
    assert updates == [1, 1]


def test_a_tailnet_bind_answers_only_to_this_machine_s_own_names():
    here = lambda header: server.addressed_here(header, "100.101.102.103", 8300, machines=("spix-1",))  # noqa: E731
    for name in ("100.101.102.103:8300", "spix-1:8300", "spix-1.tail1234.ts.net:8300", "127.0.0.1:8300",
                 "localhost:8300"):
        assert here(name), name
    for name in (None, "", "evil.example:8300", "spix-1.evil.example:8300", "other.tail1234.ts.net:8300",
                 "100.101.102.104:8300", "spix-1:8000", "100.101.102.103"):
        assert not here(name), name
    loopback = lambda header: server.addressed_here(header, "127.0.0.1", 8300, machines=("spix-1",))  # noqa: E731
    assert loopback("127.0.0.1:8300") and not loopback("spix-1:8300")  # on the Mac, as before


def test_the_tailscale_name_counts_where_it_differs_from_the_machine_s_own_name():
    # The server (7 Dec): hostname vps-f4ce9903, Tailscale name spix-server; http://spix-server:8300/ answered 403
    here = lambda header: server.addressed_here(  # noqa: E731
        header, "100.71.152.16", 8300, machines=("vps-f4ce9903", "spix-server"))
    for name in ("spix-server:8300", "spix-server.tail1234.ts.net:8300", "vps-f4ce9903:8300", "100.71.152.16:8300"):
        assert here(name), name
    for name in ("spix-server.evil.example:8300", "evil.tail1234.ts.net:8300", "spix-server:8000"):
        assert not here(name), name


STATUS = b"""{"Self": {"HostName": "vps-f4ce9903", "DNSName": "spix-server.tail1234.ts.net.",
                       "TailscaleIPs": ["100.71.152.16"]}, "Peer": {"x": {"DNSName": "mac.tail1234.ts.net."}}}"""


def ran(stdout=b"", returncode=0, error=None):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if error:
            raise error
        return type("Done", (), {"stdout": stdout, "returncode": returncode})

    return run, calls


def test_the_machine_s_names_are_its_own_name_and_its_tailscale_names():
    run, calls = ran(STATUS)
    assert server.machine_names("100.71.152.16", hostname="vps-f4ce9903.local", run=run) == (
        "vps-f4ce9903", "spix-server")
    assert calls == [["tailscale", "status", "--json"]]
    run, calls = ran(STATUS)
    assert server.machine_names("127.0.0.1", hostname="mac", run=run) == ("mac",) and calls == []  # the Mac


@pytest.mark.parametrize("outcome", [
    {"error": FileNotFoundError("tailscale")}, {"error": __import__("subprocess").TimeoutExpired("tailscale", 5)},
    {"returncode": 1}, {"stdout": b"not json"}, {"stdout": b"{}"}, {"stdout": b'{"Self": {"DNSName": ""}}'},
    {"stdout": b"[]"}, {"stdout": b'{"Self": "x"}'}])
def test_without_a_readable_tailscale_status_only_the_machine_s_own_name_counts(outcome):
    run, _ = ran(**outcome)
    assert server.machine_names("100.71.152.16", hostname="vps-f4ce9903", run=run) == ("vps-f4ce9903",)


def test_an_empty_bind_address_is_refused_before_anything_starts(tmp_path, capsys):
    # On the server the unit passes `tailscale ip -4`; empty while Tailscale is down, so the service fails and retries
    with pytest.raises(SystemExit) as stop:
        server.main(["--host", "", "--no-update", "--db", str(tmp_path / "d.db")])
    assert stop.value.code == 2 and not (tmp_path / "d.db").exists()
    assert "no address to listen on" in capsys.readouterr().err
