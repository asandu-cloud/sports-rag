"""A player's next match and the main page's last-10 counts (D167), on a private database."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event, select, update

from data_platform.models import (Competition, Fixture, FixturePlayerStats, FixtureTeamStats, Player,
                                  ResearchRefereeAlias, Season, Team)
from data_platform.repositories.research import ResearchRepository
from data_platform.services import research_runs
from data_platform.services.refresh_coordination import RefreshBusy
from data_platform.services.research_home import ResearchHomeService
from data_platform.services.research_next import ResearchNextService
from data_platform.services.research_profiles import raw_referee_key

NOW = datetime(2026, 12, 28, 12, tzinfo=timezone.utc)
OLIVER = "Michael Oliver, England"
KEY = raw_referee_key(OLIVER)
PICK = {"label": "Over 2.5 goals", "market": "goals", "chance": 0.6, "typical_price": 1.6}
SHOTS_ON = [0, 1, 1, 2, 1, 1, 0, 1, 3, 1]  # Striker's last 10, oldest first: 8 with one or more


@pytest.fixture()
def data(session_factory):
    """Alpha's 10 league matches and one in the cup, all against Beta; Alpha hosts Gamma next, Beta plays in the cup."""
    with session_factory() as s:
        epl = Competition(code="EPL", name="Premier League", api_football_id=39, competition_type="domestic_league")
        ucl = Competition(code="UCL", name="Champions League", api_football_id=2, competition_type="continental_cup")
        s.add_all([epl, ucl]); s.flush()
        seasons = {c.code: Season(competition_id=c.id, year=2026, label="2026/27") for c in (epl, ucl)}
        old = Season(competition_id=epl.id, year=2023, label="2023/24")
        teams = {n: Team(name=n, api_football_id=100 + i, short_code=n[:3].upper(), logo_url=f"https://media.example/{n}.png")
                 for i, n in enumerate(("Alpha", "Beta", "Gamma", "Delta"))}
        people = {n: Player(name=n, api_football_id=500 + i)
                  for i, n in enumerate(("Striker", "Sub", "Rival", "Short", "Keeper", "Retired", "Unused", "Gamma's own"))}
        s.add_all([*seasons.values(), old, *teams.values(), *people.values()]); s.flush()
        number = iter(range(1000, 9999))

        def match(code, home, away, when, status="FT", score=(None, None), referee=None, season=None, stats=True):
            f = Fixture(api_football_id=next(number), competition_id={"EPL": epl, "UCL": ucl}[code].id,
                        season_id=(season or seasons[code]).id, home_team_id=teams[home].id,
                        away_team_id=teams[away].id, kickoff_utc=when, status=status, home_goals=score[0],
                        away_goals=score[1], referee=referee,
                        round="Regular Season - 1" if code == "EPL" else "League Stage - 1")
            s.add(f); s.flush()
            if status == "FT" and stats:
                for side, other in ((home, away), (away, home)):
                    s.add(FixtureTeamStats(fixture_id=f.id, team_id=teams[side].id, opponent_team_id=teams[other].id,
                                           is_home=side == home, corners=6 if side == "Alpha" else 4, shots_on=4,
                                           yellow_cards=2))
            return f

        def played(f, name, team, minutes=90, substitute=False, position="F", **numbers):
            s.add(FixturePlayerStats(fixture_id=f.id, player_id=people[name].id, team_id=teams[team].id,
                                     minutes=minutes, substitute=substitute, position=position, **numbers))

        for i, on in enumerate([5, *SHOTS_ON]):  # the first is older than the last 10
            f = match("UCL" if i == 4 else "EPL", "Alpha", "Beta", NOW - timedelta(days=3 + 5 * (10 - i)),
                      score=(2, 1) if i % 2 else (1, 0), referee=OLIVER if i else "M. Oliver")
            played(f, "Striker", "Alpha", shots_on=on, shots_total=on + 1, goals=None, yellow_cards=1 if i == 10 else None)
            played(f, "Sub", "Alpha", minutes=20, substitute=True, shots_on=1)
            played(f, "Unused", "Alpha", minutes=0)
        # Gamma's season: a start of 80 minutes, a start cut at 44, a substitute, and a defender.
        g = match("EPL", "Gamma", "Delta", NOW - timedelta(days=9), score=(0, 1))
        played(g, "Rival", "Delta", minutes=80, shots_total=3, shots_on=2, goals=1, fouls_committed=2, red_cards=1)
        played(g, "Short", "Delta", minutes=44)
        played(g, "Sub", "Delta", minutes=60, substitute=True)
        played(g, "Keeper", "Delta", position="G")
        g2 = match("UCL", "Delta", "Gamma", NOW - timedelta(days=2), score=(0, 0))
        played(g2, "Rival", "Delta", minutes=45)
        played(g2, "Gamma's own", "Gamma")
        r = match("EPL", "Alpha", "Delta", NOW - timedelta(days=1000), season=old, score=(1, 1))
        played(r, "Retired", "Alpha")
        nxt = match("EPL", "Alpha", "Gamma", NOW + timedelta(days=2), status="NS", referee=OLIVER)
        cup = match("UCL", "Delta", "Beta", NOW + timedelta(days=3), status="NS", referee="New Name")
        match("EPL", "Gamma", "Beta", NOW + timedelta(days=8), status="NS")
        s.add(ResearchRefereeAlias(raw_name=OLIVER, name="Michael Oliver", referee_key=KEY))
        ids = {n: t.id for n, t in teams.items()} | {n: p.id for n, p in people.items()}
        ids.update(next=str(nxt.api_football_id), cup=str(cup.api_football_id))
    return ids


def next_service(session_factory, read=None):
    return ResearchNextService(ResearchRepository(session_factory), load_read=lambda _: read, now=lambda: NOW,
                               outlook_hours=96)


def home_service(session_factory, **options):
    return ResearchHomeService(ResearchRepository(session_factory), clock=lambda: NOW, cache_seconds=0, **options)


def read(picks):
    card = {"timing": {}, "created_at": "2026-12-28T09:00:00+00:00", "recommendations": {"most_likely": picks}}
    return card, []


# ----- the player page's next match -----
def test_next_gives_the_clubs_match_its_picks_and_the_referee(session_factory, data):
    out = next_service(session_factory, read([PICK])).player(data["Striker"])
    assert out["schema_version"] == "research-player-next.v1"
    assert out["match"]["event_id"] == data["next"] and out["match"]["venue"] == "home"
    assert out["match"]["read"]["status"] == "ready"
    assert out["picks"] == [PICK]
    referee = out["referee"]
    assert (referee["name"], referee["referee_key"]) == ("Michael Oliver", KEY)
    assert len(referee["last"]) == 10 and {m["cards"] for m in referee["last"]} == {4}
    assert referee["last"] == sorted(referee["last"], key=lambda m: m["date"])


def test_next_starts_are_the_same_position_started_and_45_minutes_or_more(session_factory, data):
    opponent = next_service(session_factory).player(data["Striker"])["opponent"]
    assert {k: opponent[k] for k in ("id", "name", "position", "position_label", "matches")} == {
        "id": data["Gamma"], "name": "Gamma", "position": "F", "position_label": "Forward", "matches": 2}
    assert [(s["name"], s["minutes"]) for s in opponent["starts"]] == [("Rival", 45), ("Rival", 80)]  # newest first
    assert opponent["starts"][1] == {
        "player_id": data["Rival"], "name": "Rival", "photo_url": "https://media.api-sports.io/football/players/502.png",
        "team": "Delta", "date": (NOW - timedelta(days=9)).isoformat(), "minutes": 80, "shots": 3,
        "shots_on_target": 2, "goals": 1, "assists": 0, "fouls_committed": 2, "fouls_drawn": 0, "tackles": 0, "cards": 1}


def test_next_has_no_picks_before_the_read_or_without_a_picks_block(session_factory, data):
    out = next_service(session_factory).player(data["Striker"])
    assert out["picks"] == [] and out["match"]["read"]["status"] == "waiting"
    assert next_service(session_factory, ({"timing": {}}, [])).player(data["Striker"])["picks"] == []


@pytest.mark.parametrize("name", ["Unused", "Retired"])  # no minutes at any club; last seen three seasons ago
def test_next_is_empty_without_a_club_today(session_factory, data, name):
    out = next_service(session_factory, read([PICK])).player(data[name])
    assert out == {"schema_version": "research-player-next.v1", "match": None, "picks": [], "opponent": None,
                   "referee": None}


def test_next_is_empty_without_a_next_match_and_null_without_a_referee(session_factory, data):
    with session_factory() as s:
        s.execute(update(Fixture).where(Fixture.api_football_id == int(data["next"])).values(referee=None))
    assert next_service(session_factory).player(data["Striker"])["referee"] is None
    with session_factory() as s:
        s.execute(update(Fixture).where(Fixture.status == "NS").values(status="PST"))
    assert next_service(session_factory).player(data["Striker"])["match"] is None


def test_next_route_404_422_and_503_while_the_gate_is_shut(session_factory, data, monkeypatch):
    from web_app.routers import research as router_module
    monkeypatch.setattr(router_module, "_get_next_service", lambda: next_service(session_factory))
    app = FastAPI(); app.include_router(router_module.router)
    client = TestClient(app)
    assert client.get(f"/api/research/players/{data['Striker']}/next").json()["match"]["event_id"] == data["next"]
    assert client.get("/api/research/players/99999/next").status_code == 404
    assert client.get("/api/research/players/0/next").status_code == 422
    monkeypatch.setattr(router_module, "_gate", shut)
    assert client.get(f"/api/research/players/{data['Striker']}/next").status_code == 503


@contextmanager
def shut():
    raise RefreshBusy("refresh running")
    yield


# ----- the main page -----
def test_home_top_adds_the_champions_league_and_top5_stays(session_factory, data):
    service = home_service(session_factory)
    top, top5 = service.home("players", league="top"), service.home("players")
    assert top["league"]["codes"] == ["EPL", "UCL"] and top5["league"]["codes"] == ["EPL"]
    assert [f["event_id"] for f in top["weekend"]["fixtures"]] == [data["next"], data["cup"]]
    assert [f["event_id"] for f in top5["weekend"]["fixtures"]] == [data["next"]]


def test_home_player_runs_count_every_competition_and_only_regular_starters(session_factory, data):
    out = home_service(session_factory).home("players", league="top")
    runs = out["runs"]["players"]
    assert set(runs) == {"on_target", "shots", "goals", "fouls", "booked"}
    assert runs["on_target"] == [{
        "id": data["Striker"], "name": "Striker", "image_url": "https://media.api-sports.io/football/players/500.png",
        "scope": "EPL-2026", "team": "Alpha", "hits": 8, "of": 10, "line": 1, "values": SHOTS_ON,
        "next": {"event_id": data["next"], "kickoff": (NOW + timedelta(days=2)).isoformat(), "opponent": "Gamma",
                 "venue": "home"}}]  # Sub came off the bench; Rival has two matches
    assert [r["hits"] for r in runs["shots"]] == [2]
    assert runs["goals"] == [] and [r["values"][-1] for r in runs["booked"]] == [1]
    side = out["weekend"]["fixtures"][0]
    assert side["home"]["on_target"] == {
        "player_id": data["Striker"], "name": "Striker", "scope": "EPL-2026", "hits": 8, "of": 10,
        "photo_url": "https://media.api-sports.io/football/players/500.png"}
    assert side["away"]["on_target"] is None
    assert side["home"]["top_scorer"]["shots_on_target"] == sum([5, *SHOTS_ON]) - SHOTS_ON[3]  # league only, as before


def test_the_season_read_keeps_only_the_asked_players_without_naming_them_in_sql(session_factory, data):
    # Thousands of ids in the query cost SQLite more than reading the whole season (D167).
    asked, sent = {data["Striker"], *range(10_000, 12_000)}, []
    with session_factory() as s:
        event.listen(s.get_bind(), "before_cursor_execute", lambda *args: sent.append(args[3]))
        rows = ResearchRepository(session_factory).season_player_rows(s, asked, year=2026)
    assert {r["player_id"] for r in rows} == {data["Striker"]} and [r["shots_on"] for r in rows] == [5, *SHOTS_ON]
    assert {r["competition"] for r in rows} == {"EPL", "UCL"} and rows[0]["name"] == "Striker"
    assert len(sent) == 1 and len(sent[0]) < 50


def test_home_team_runs_and_over_2_5(session_factory, data):
    out = home_service(session_factory).home("teams", league="top")
    runs = out["runs"]["teams"]
    assert set(runs) == {"over_2_5", "corners", "cards", "scored"}
    assert [(r["name"], r["hits"]) for r in runs["over_2_5"]] == [("Alpha", 5), ("Beta", 5)]
    assert runs["over_2_5"][0]["values"] == [3, 1] * 5 and runs["over_2_5"][0]["line"] == 3
    assert [r["name"] for r in runs["corners"]] == ["Alpha"] and "team" not in runs["corners"][0]
    assert runs["corners"][0]["image_url"] == "https://media.example/Alpha.png"
    home, away = (out["weekend"]["fixtures"][0][side]["over_2_5"] for side in ("home", "away"))
    assert home == {"hits": 5, "of": 10} and away == {"hits": 0, "of": 2}


def test_home_a_team_with_an_unknown_number_leaves_only_that_run(session_factory, data):
    with session_factory() as s:
        last = s.scalar(select(Fixture.id).where(Fixture.home_team_id == data["Alpha"], Fixture.status == "FT")
                        .order_by(Fixture.kickoff_utc.desc()).limit(1))
        s.query(FixtureTeamStats).filter_by(fixture_id=last).delete()
    runs = home_service(session_factory).home("teams", league="top")["runs"]["teams"]
    assert runs["corners"] == [] and [r["name"] for r in runs["scored"]] == ["Alpha", "Beta"]


def test_home_referees_carry_their_last_card_totals_and_no_runs(session_factory, data):
    out = home_service(session_factory).home("referees", league="top")
    assert out["runs"] is None
    first, second = (f["referee"] for f in out["weekend"]["fixtures"])
    assert first["last"] == [4] * 10 and second["last"] == []


def test_home_without_matches_in_the_next_week_has_empty_runs(session_factory, data):
    with session_factory() as s:
        s.execute(update(Fixture).where(Fixture.status == "NS").values(status="PST"))
    out = home_service(session_factory).home("players", league="top")
    assert set(out["runs"]["players"]) == set(research_runs.PLAYER_RUNS) and not any(out["runs"]["players"].values())


def test_home_lists_every_match_of_the_first_three_days_with_one(session_factory, data):
    days = [2, 2, 2, 3, 3, 5, 5, 6]  # matches already on days 2 and 3; day 6 is the fourth with a match
    with session_factory() as s:
        cup = s.scalar(select(Fixture).where(Fixture.api_football_id == int(data["cup"])))
        for i, day in enumerate(days * 2):
            s.add(Fixture(api_football_id=20000 + i, competition_id=cup.competition_id, season_id=cup.season_id,
                          home_team_id=cup.home_team_id, away_team_id=cup.away_team_id, status="NS",
                          kickoff_utc=NOW + timedelta(days=day, minutes=i), referee="New Name" if day > 2 else None))

    def shown(kind):
        fixtures = home_service(session_factory).home(kind, league="top")["weekend"]["fixtures"]
        return [(datetime.fromisoformat(f["kickoff"]) - NOW).days for f in fixtures]
    assert shown("players") == shown("teams") == [2] * 7 + [3] * 5 + [5] * 4  # 16 matches, past the old 12
    assert shown("referees") == [2] + [3] * 5 + [5] * 4  # only days and matches with a named referee
    with session_factory() as s:
        cup = s.scalar(select(Fixture).where(Fixture.api_football_id == int(data["cup"])))
        for i in range(60):
            s.add(Fixture(api_football_id=30000 + i, competition_id=cup.competition_id, season_id=cup.season_id,
                          home_team_id=cup.home_team_id, away_team_id=cup.away_team_id, status="NS",
                          kickoff_utc=NOW + timedelta(days=3, minutes=i)))
    assert len(shown("teams")) == 40


def test_home_still_answers_while_the_refresh_writes_without_the_last_10(session_factory, data):
    out = home_service(session_factory, gate=shut).home("players", league="top")
    assert out["runs"] is None and "on_target" not in out["weekend"]["fixtures"][0]["home"]
    assert out["weekend"]["fixtures"][0]["event_id"] == data["next"]


def test_a_club_back_from_a_break_keeps_its_regulars(session_factory, data):
    def played(team, days):
        return {"home_team_id": team, "away_team_id": 9, "kickoff_utc": NOW - timedelta(days=days)}
    assert research_runs.active_since([played(1, 3), played(1, 30), played(2, 40), played(2, 18)], {1, 2, 3}, NOW) == {
        1: NOW - timedelta(days=10), 2: NOW - timedelta(days=18)}
    with session_factory() as s:  # every finished match two weeks earlier: a winter break
        for f in s.scalars(select(Fixture).where(Fixture.status == "FT")):
            f.kickoff_utc -= timedelta(days=14)
    runs = home_service(session_factory).home("players", league="top")["runs"]["players"]
    assert [r["name"] for r in runs["on_target"]] == ["Striker"]


def test_runs_order_by_hits_then_the_last_five_then_the_total():
    def subject(name, values):
        return {"id": name, "name": name, "rows": [{"v": v} for v in values]}
    pool = [subject("early", [1] * 5 + [0] * 5), subject("late", [0] * 5 + [1] * 5),
            subject("big", [0] * 5 + [2] * 5), subject("most", [1] * 6 + [0] * 4), subject("none", [0] * 10)]
    assert [e["subject"]["name"] for e in research_runs.ranked(pool, 1, lambda r: r["v"])] == [
        "most", "big", "late", "early"]
