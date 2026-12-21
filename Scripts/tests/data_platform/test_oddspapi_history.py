"""OddsPapi history backfill (D158, plan 2026-12-18-oddspapi-history-backfill): a match's price history becomes
the price table's rows, in API-Football's bet ids and words. No network: bodies are built here in OddsPapi's shape."""
from __future__ import annotations

import pytest

from datetime import datetime, timezone

from data_platform import new_markets
from data_platform.services import oddspapi_history as oh

KICKOFF = datetime(2026, 3, 14, 15, 0, tzinfo=timezone.utc)

# A slice of OddsPapi's /v4/markets catalogue, in its own shape.
CATALOGUE = [
    {"marketId": 10224, "sportId": 10, "playerProp": False, "period": "fulltime", "marketType": "teamtotals-team1",
     "handicap": 0.5, "outcomes": [{"outcomeName": "Over", "outcomeId": 10224}, {"outcomeName": "Under", "outcomeId": 10225}]},
    {"marketId": 101902, "sportId": 10, "playerProp": False, "period": "fulltime", "marketType": "doublechance",
     "handicap": 0.0, "outcomes": [{"outcomeName": "1X", "outcomeId": 101902}, {"outcomeName": "12", "outcomeId": 101903},
                                   {"outcomeName": "2X", "outcomeId": 101904}]},
    {"marketId": 102041, "sportId": 10, "playerProp": False, "period": "fulltime", "marketType": "highestscoringh",
     "handicap": 0.0, "outcomes": [{"outcomeName": "1st", "outcomeId": 102041}, {"outcomeName": "X", "outcomeId": 102042},
                                   {"outcomeName": "2nd", "outcomeId": 102043}]},
    {"marketId": 1028, "sportId": 10, "playerProp": False, "period": "fulltime", "marketType": "spreads",
     "handicap": -1.5, "outcomes": [{"outcomeName": "1", "outcomeId": 1028}, {"outcomeName": "2", "outcomeId": 1029}]},
    {"marketId": 5020, "sportId": 10, "playerProp": False, "period": "p1", "marketType": "totals",
     "handicap": 1.5, "outcomes": [{"outcomeName": "Over", "outcomeId": 5020}, {"outcomeName": "Under", "outcomeId": 5021}]},
    {"marketId": 9000, "sportId": 10, "playerProp": False, "period": "fulltime", "marketType": "oddeven",
     "handicap": 0.0, "outcomes": [{"outcomeName": "Odd", "outcomeId": 9000}, {"outcomeName": "Even", "outcomeId": 9001}]},
    {"marketId": 9100, "sportId": 10, "playerProp": True, "period": "fulltime", "marketType": "totals",
     "handicap": 0.5, "outcomes": [{"outcomeName": "Over", "outcomeId": 9100}]},
]


def entry(minutes_before, price, active=True):
    when = KICKOFF.timestamp() - minutes_before * 60
    stamp = datetime.fromtimestamp(when, timezone.utc).isoformat().replace("+00:00", "Z")
    return {"createdAt": stamp, "price": price, "active": active}


def body(slug, markets):
    return {"bookmakers": {slug: {"markets": {str(mid): {"outcomes": {str(oid): {"players": {"0": entries}}
                                                                    for oid, entries in outcomes.items()}}
                                              for mid, outcomes in markets.items()}}}}


def test_market_map_covers_every_new_market_bet():
    reached = set(oh.MARKETS.values())
    # the card handicap and team cards (81–83, 21 Dec) are not in OddsPapi: their history is the price table's
    assert (new_markets.BET_IDS - {81, 82, 83}) | {1, 4, 5, 8, 45} <= reached
    assert oh.MARKETS[("totals-bookings", "fulltime")] == 80
    assert oh.MARKETS[("teamtotals-team2", "p2")] == 108
    assert oh.MARKETS[("spreads", "p1")] == 19
    assert ("drawnobet", "fulltime") not in oh.MARKETS


def test_last_active_price_before_kickoff():
    cat = oh.catalogue(CATALOGUE)
    bodies = {"pinnacle": body("pinnacle", {10224: {
        10224: [entry(300, 1.30), entry(30, 1.25), entry(-5, 1.10)],       # moved after kickoff: 1.25 counts
        10225: [entry(300, 3.40), entry(20, 3.60, active=False)]}})}         # suspended last: no price
    rows = oh.rows(bodies, cat, KICKOFF)
    assert rows == [("Pinnacle", 16, "Over", 0.5, 1.25, entry(30, 0)["createdAt"].replace("Z", "+00:00"))]


def test_spreads_stored_as_api_football_does():
    cat = oh.catalogue(CATALOGUE)
    bodies = {"bet365.es": body("bet365.es", {1028: {1028: [entry(60, 2.10)], 1029: [entry(60, 1.75)]}})}
    rows = {(r[2], r[3], r[4]) for r in oh.rows(bodies, cat, KICKOFF)}
    assert rows == {("Home", -1.5, 2.10), ("Away", -1.5, 1.75)}  # API-Football's "Away -1.5": away gets +1.5


def test_double_chance_and_highest_half_selections():
    cat = oh.catalogue(CATALOGUE)
    bodies = {"pinnacle": body("pinnacle", {
        101902: {101902: [entry(10, 1.30)], 101903: [entry(10, 1.33)], 101904: [entry(10, 2.40)]},
        102041: {102041: [entry(10, 3.10)], 102042: [entry(10, 3.40)], 102043: [entry(10, 2.05)]}})}
    found = {(r[1], r[2], r[3]) for r in oh.rows(bodies, cat, KICKOFF)}
    assert found == {(12, "Home/Draw", None), (12, "Home/Away", None), (12, "Draw/Away", None),
                     (11, "1st Half", None), (11, "Draw", None), (11, "2nd Half", None)}
    # the highest-scoring half left the list on 21 Dec: its stored rows are no longer read as an option
    assert {new_markets.side_of(b, s) for b, s, _ in found} == {"home_draw", "home_away", "draw_away", None}


def test_unknown_market_ignored():
    cat = oh.catalogue(CATALOGUE)
    assert "9000" not in cat and "9100" not in cat
    assert cat["5020"][0] == 6 and cat["5020"][2] == 1.5
    bodies = {"pinnacle": body("pinnacle", {9000: {9000: [entry(10, 1.9)]}, 77777: {1: [entry(10, 2.0)]}})}
    assert oh.rows(bodies, cat, KICKOFF) == []


# Task 2: the file and the match list. A fake client stands in for OddsPapi; nothing reaches the network.
import sqlite3
from datetime import timedelta

from data_platform import oddspapi


class FakeClient:
    def __init__(self, theirs=None, *, fail=()):
        self.theirs, self.fail, self.calls, self.cache = theirs or {}, set(fail), [], set()

    def cached(self, path, **params):
        return (path, tuple(sorted(params.items()))) in self.cache

    def get(self, path, **params):
        key = (path, tuple(sorted(params.items())))
        if key not in self.cache:
            self.calls.append(params)
        if params["tournamentId"] in self.fail:
            raise oddspapi.OddsPapiError(path, 500, None)
        self.cache.add(key)
        return [t for t in self.theirs.get(params["tournamentId"], [])
                if params["from"] <= t["startTime"] <= params["to"]]


def ours(fixture_id, league, day, home, away, hour=15):
    return {"fixture_id": fixture_id, "league": league, "kickoff": datetime(2026, 1, day, hour, tzinfo=timezone.utc),
            "home": home, "away": away}


def theirs(odds_id, day, home, away, hour=15):
    return {"fixtureId": odds_id, "startTime": f"2026-01-{day:02d}T{hour:02d}:00:00Z", "participant1Name": home,
            "participant2Name": away}


def store():
    conn = sqlite3.connect(":memory:")
    conn.executescript(oh.SCHEMA)
    return conn


NOW = datetime(2026, 12, 20, 10, tzinfo=timezone.utc)


def test_one_list_per_league_and_window():
    fixtures = [ours(1, "EPL", 3, "Arsenal", "Chelsea"), ours(2, "EPL", 4, "Everton", "Fulham"),
                ours(3, "EPL", 17, "Leeds", "Wolves"), ours(4, "LaLiga", 3, "Getafe", "Sevilla")]
    client = FakeClient({17: [theirs("a", 3, "Arsenal FC", "Chelsea FC"), theirs("b", 4, "Everton", "Fulham"),
                              theirs("c", 17, "Leeds United", "Wolverhampton")],
                         8: [theirs("d", 3, "Getafe CF", "Sevilla FC")]})
    conn = store()
    out = oh.match(conn, client, fixtures, cap=100, window_days=7, now=NOW)
    assert len(client.calls) == 3 and {c["tournamentId"] for c in client.calls} == {17, 8}
    assert out == {"listed": 3, "matched": 4, "unmatched": 0, "failed": 0, "waiting": 0, "stopped_at_cap": False}
    assert dict(conn.execute("SELECT fixture_id, oddspapi_id FROM matches")) == {1: "a", 2: "b", 3: "c", 4: "d"}
    assert conn.execute("SELECT used FROM billable WHERE month = '2026-12'").fetchone() == (3,)


def test_cap_stops_before_the_next_billable_call():
    fixtures = [ours(i, "EPL", day, f"H{i}", f"A{i}") for i, day in enumerate((3, 10, 17), 1)]
    conn = store()
    conn.execute("INSERT INTO billable VALUES ('2026-12', 1)")
    client = FakeClient()
    out = oh.match(conn, client, fixtures, cap=3, window_days=7, now=NOW)
    assert len(client.calls) == 2 and out["stopped_at_cap"] is True and out["listed"] == 2
    assert conn.execute("SELECT used FROM billable WHERE month = '2026-12'").fetchone() == (3,)
    later = oh.match(conn, FakeClient(), fixtures, cap=3, window_days=7, now=NOW + timedelta(days=12))
    assert later["listed"] == 1 and later["stopped_at_cap"] is False  # January's quota carries on


def test_unmatched_fixture_is_counted_not_guessed():
    fixtures = [ours(1, "EPL", 3, "Wolves", "Spurs")]
    client = FakeClient({17: [theirs("x", 3, "Wolverhampton", "Brentford"), theirs("y", 3, "Leeds", "Tottenham")]})
    conn = store()
    out = oh.match(conn, client, fixtures, cap=100, window_days=7, now=NOW)
    assert out["matched"] == 0 and out["unmatched"] == 1
    assert conn.execute("SELECT count(*) FROM matches").fetchone() == (0,)


def test_listed_window_not_asked_again():
    fixtures = [ours(1, "EPL", 3, "Arsenal", "Chelsea")]
    conn = store()
    oh.match(conn, FakeClient({17: [theirs("a", 3, "Arsenal", "Chelsea")]}), fixtures, cap=100, window_days=7, now=NOW)
    again = FakeClient()
    out = oh.match(conn, again, fixtures, cap=100, window_days=7, now=NOW)
    assert again.calls == [] and out["listed"] == 0 and out["matched"] == 0
    assert conn.execute("SELECT used FROM billable").fetchone() == (1,)


def test_failed_list_is_not_recorded_as_listed():
    fixtures = [ours(1, "EPL", 3, "Arsenal", "Chelsea")]
    conn = store()
    out = oh.match(conn, FakeClient(fail={17}), fixtures, cap=100, window_days=7, now=NOW)
    assert out["failed"] == 1 and conn.execute("SELECT count(*) FROM windows").fetchone() == (0,)


def test_our_fixtures_reads_inside_the_gate(session_factory):
    from contextlib import contextmanager

    from data_platform.models import Competition, Fixture, Season, Team

    with session_factory() as s:
        epl = Competition(code="EPL", name="Premier League", api_football_id=39, competition_type="domestic_league")
        other = Competition(code="MLS", name="MLS", api_football_id=253, competition_type="domestic_league")
        s.add_all([epl, other]); s.flush()
        season = Season(competition_id=epl.id, year=2025, label="2025/26")
        mls = Season(competition_id=other.id, year=2026, label="2026")
        a, b = Team(name="Arsenal", api_football_id=42), Team(name="Chelsea", api_football_id=49)
        s.add_all([season, mls, a, b]); s.flush()
        for api_id, comp, seas, day, status in ((10, epl, season, 3, "FT"), (11, epl, season, 4, "PST"),
                                                (12, other, mls, 3, "FT"), (13, epl, season, 30, "FT")):
            s.add(Fixture(api_football_id=api_id, competition_id=comp.id, season_id=seas.id, home_team_id=a.id,
                          away_team_id=b.id, status=status, kickoff_utc=datetime(2026, 1, day, 15, tzinfo=timezone.utc)))
        s.commit()
    entered = []

    @contextmanager
    def gate():
        entered.append(True)
        yield

    found = oh.our_fixtures("2026-01-01", "2026-01-20", gate=gate, session_factory=session_factory)
    assert entered == [True]
    assert [(f["fixture_id"], f["league"], f["home"], f["away"]) for f in found] == [(10, "EPL", "Arsenal", "Chelsea")]
    assert found[0]["kickoff"] == datetime(2026, 1, 3, 15, tzinfo=timezone.utc)


# Task 3: the run. Histories come from ``fresh`` (never cached); a rerun repeats nothing.
class HistoryClient(FakeClient):
    def __init__(self, theirs=None, histories=None, *, missing=(), broken=()):
        super().__init__(theirs)
        self.histories, self.missing, self.broken = histories or {}, set(missing), set(broken)
        self.fresh_calls, self.cached_history = [], False

    def get(self, path, **params):
        if path == "/v4/historical-odds":
            self.cached_history = True
        return super().get(path, **params)

    def fresh(self, path, **params):
        assert path == "/v4/historical-odds"
        self.fresh_calls.append(params)
        fid = params["fixtureId"]
        if fid in self.missing:
            raise oddspapi.OddsPapiError(path, 404, {"error": {"code": "NOT_FOUND"}})
        if fid in self.broken:
            raise oddspapi.OddsPapiError(path, 403, {"error": {"code": "RESTRICTED_ACCESS"}})
        slugs = params["bookmakers"].split(",")
        return {"bookmakers": {s: b["bookmakers"][s] for s, b in self.histories.get(fid, {}).items() if s in slugs}}


def _jan(day, hour=15):
    return datetime(2026, 1, day, hour, tzinfo=timezone.utc)


def _history(day):
    before = (_jan(day) - timedelta(minutes=30)).isoformat().replace("+00:00", "Z")
    return {"pinnacle": body("pinnacle", {5020: {5020: [{"createdAt": before, "price": 2.0, "active": True}],
                                                  5021: [{"createdAt": before, "price": 1.8, "active": True}]}})}


def _run_setup(**client_kw):
    fixtures = [ours(1, "EPL", 3, "Arsenal", "Chelsea"), ours(2, "EPL", 4, "Everton", "Fulham")]
    client = HistoryClient({17: [theirs("a", 3, "Arsenal", "Chelsea"), theirs("b", 4, "Everton", "Fulham")]},
                           {"a": _history(3), "b": _history(4)}, **client_kw)
    return fixtures, client


def test_rerun_repeats_no_billable_call():
    fixtures, client = _run_setup()
    conn, lines = store(), []
    first = oh.run(conn, client, fixtures, oh.catalogue(CATALOGUE), cap=10, now=NOW, log=lines.append)
    assert first["priced"] == 2 and first["rows"] == 4 and first["billable_used"] == 1
    assert len(client.fresh_calls) == 8  # Pinnacle alone, then the other 7 three a call: 4 calls a match
    again = HistoryClient()
    second = oh.run(conn, again, fixtures, oh.catalogue(CATALOGUE), cap=10, now=NOW, log=lines.append)
    assert again.calls == [] and again.fresh_calls == [] and second["priced"] == 0
    assert conn.execute("SELECT count(*) FROM prices").fetchone() == (4,)
    assert dict(conn.execute("SELECT fixture_id, rows FROM done")) == {1: 2, 2: 2}


def test_histories_never_cached():
    fixtures, client = _run_setup()
    oh.run(store(), client, fixtures, oh.catalogue(CATALOGUE), cap=10, books="four", now=NOW, log=lambda _: None)
    assert client.cached_history is False
    assert [c["bookmakers"] for c in client.fresh_calls[:2]] == ["pinnacle", "bet365.es,1xbet,williamhill"]


def test_no_history_is_recorded_not_fatal():
    fixtures, client = _run_setup(missing={"a"})
    conn = store()
    out = oh.run(conn, client, fixtures, oh.catalogue(CATALOGUE), cap=10, now=NOW, log=lambda _: None)
    assert out["no_history"] == 1 and out["priced"] == 1
    assert dict(conn.execute("SELECT fixture_id, status FROM done")) == {1: "no_history", 2: "priced"}


def test_other_error_stops_the_run_after_saving_what_is_done():
    fixtures, client = _run_setup(broken={"b"})
    conn = store()
    with pytest.raises(oddspapi.OddsPapiError):
        oh.run(conn, client, fixtures, oh.catalogue(CATALOGUE), cap=10, now=NOW, log=lambda _: None)
    assert dict(conn.execute("SELECT fixture_id, status FROM done")) == {1: "priced"}


def test_output_has_no_key(monkeypatch, tmp_path, capsys):
    from data_platform import cli

    secret = "sk-test-0123456789abcdef"
    monkeypatch.setenv("ODDSPAPI_API_KEY", secret)
    fixtures, client = _run_setup(broken={"b"})
    seen = {}

    def make_client(key, cap):
        seen["key"] = key
        return client

    monkeypatch.setattr(oh, "make_client", make_client)
    monkeypatch.setattr(oh, "load_catalogue", lambda: oh.catalogue(CATALOGUE))
    monkeypatch.setattr(oh, "our_fixtures", lambda since, until, **kw: fixtures)
    monkeypatch.setattr(oh, "NOW", lambda: NOW)
    code = cli.main(["oddspapi-history", "--since", "2026-01-01", "--until", "2026-01-31", "--cap", "5",
                     "--out", str(tmp_path / "h.sqlite3")])
    out = capsys.readouterr()
    assert seen["key"] == secret and code == 1
    assert secret not in out.out + out.err and "apiKey" not in out.out + out.err


def test_window_not_ended_waits():
    """A window still running is not listed (its later matches would never be matched); it is listed once over."""
    fixtures = [ours(1, "EPL", 3, "Arsenal", "Chelsea"), ours(2, "EPL", 17, "Leeds", "Wolves")]
    client = FakeClient({17: [theirs("a", 3, "Arsenal", "Chelsea"), theirs("c", 17, "Leeds", "Wolves")]})
    conn = store()
    out = oh.match(conn, client, fixtures, cap=100, window_days=7, now=datetime(2026, 1, 17, 20, tzinfo=timezone.utc))
    assert out["listed"] == 1 and out["waiting"] == 1 and len(client.calls) == 1
    later = oh.match(conn, client, fixtures, cap=100, window_days=7, now=datetime(2026, 1, 24, tzinfo=timezone.utc))
    assert later["listed"] == 1 and later["waiting"] == 0
    assert dict(conn.execute("SELECT fixture_id, oddspapi_id FROM matches")) == {1: "a", 2: "c"}


def test_answering_books_take_two_calls_a_match():
    """Bet365 (ES) and Marathonbet returned nothing on the first 488 priced matches: the six that answer, three a
    call, Pinnacle in the first (the backfill caches no history, so Pinnacle need not go alone)."""
    fixtures, client = _run_setup()
    out = oh.run(store(), client, fixtures, oh.catalogue(CATALOGUE), cap=10, books="answering", now=NOW,
                 log=lambda _: None)
    assert out["priced"] == 2 and out["rows"] == 4
    assert [c["bookmakers"] for c in client.fresh_calls] == ["pinnacle,1xbet,williamhill", "sbobet,dafabet,betano"] * 2


def test_leagues_limit_the_run_and_its_lists():
    fixtures, client = _run_setup()
    fixtures.append(ours(3, "UCL", 5, "Inter", "Porto"))
    conn = store()
    out = oh.run(conn, client, fixtures, oh.catalogue(CATALOGUE), cap=10, leagues=("EPL",), now=NOW,
                 log=lambda _: None)
    assert out["priced"] == 2
    assert {c["tournamentId"] for c in client.calls} == {17}  # no UCL list asked
    assert dict(conn.execute("SELECT fixture_id, status FROM done")) == {1: "priced", 2: "priced"}
