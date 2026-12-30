"""The mixed parlays' own file (D171): one morning run a day, later odds and results, shown nowhere."""
from __future__ import annotations

import gzip
import hashlib
import json
import sqlite3
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone

import pytest

from data_platform.services import mixed_parlays as rules
from data_platform.services import mixed_parlays_store as store
from data_platform.services import mixed_parlays_v2 as second
from data_platform.services.mixed_parlays import Bet

NINE = datetime(2026, 12, 26, 9, 5, tzinfo=timezone.utc)  # 11:05 in Bucharest
KICKOFF = datetime(2026, 12, 26, 15, tzinfo=timezone.utc)
ARCHIVE = """
    CREATE TABLE raw_bodies(sha256 TEXT PRIMARY KEY, body_gzip BLOB NOT NULL);
    CREATE TABLE requests(id TEXT PRIMARY KEY, requested_at TEXT NOT NULL, raw_sha256 TEXT);
    CREATE TABLE fixture_snapshots(request_id TEXT NOT NULL, ordinal INTEGER NOT NULL, fixture_id INTEGER,
        kickoff_utc TEXT, source_updated_at TEXT, quote_count INTEGER NOT NULL, PRIMARY KEY(request_id, ordinal));"""


def bookings(over, line=3.5):
    return {"id": 80, "name": "Cards Over/Under", "values": [{"value": f"Over {line}", "odd": str(over)},
                                                             {"value": f"Under {line}", "odd": "2.00"}]}


def goals(over, under, line=2.5):
    return {"id": 5, "name": "Goals Over/Under", "values": [{"value": f"Over {line}", "odd": str(over)},
                                                            {"value": f"Under {line}", "odd": str(under)}]}


def archived(path, snapshots):
    """``snapshots``: (when, {fixture id: [bets]}); every bet from two bookmakers."""
    with sqlite3.connect(path) as db:
        db.executescript(ARCHIVE)
        for number, (when, fixtures) in enumerate(snapshots):
            body = json.dumps({"response": [{"fixture": {"id": i}, "bookmakers": [
                {"id": n, "name": name, "bets": bets} for n, name in ((8, "Bet365"), (32, "Betano"))]}
                for i, bets in fixtures.items()]}).encode()
            sha = hashlib.sha256(body).hexdigest()
            db.execute("INSERT OR IGNORE INTO raw_bodies VALUES (?, ?)", (sha, gzip.compress(body)))
            db.execute("INSERT INTO requests VALUES (?, ?, ?)", (f"r{number}", when.isoformat(), sha))
            db.executemany("INSERT INTO fixture_snapshots VALUES (?, ?, ?, ?, ?, 9)",
                           [(f"r{number}", n, i, KICKOFF.isoformat(), when.isoformat())
                            for n, i in enumerate(fixtures)])
    return path


@pytest.fixture
def played(session_factory):
    """Two matches today (501 with a referee, 502 without), one tomorrow night by Romanian time, one finished."""
    from data_platform.models import Competition, Fixture, FixtureTeamStats, Season, Team

    with session_factory() as s:
        league = Competition(code="EPL", name="Premier League", api_football_id=39, competition_type="domestic_league",
                             country="England")
        s.add(league); s.flush()
        season = Season(competition_id=league.id, year=2026, label="2026/27")
        teams = [Team(name=name, api_football_id=n) for n, name in enumerate(("Alpha", "Beta", "Gamma", "Delta"), 1)]
        s.add_all([season, *teams]); s.flush()
        a, b, c, d = teams

        def match(number, home, away, kickoff, status="NS", referee=None, score=(None, None)):
            row = Fixture(api_football_id=number, competition_id=league.id, season_id=season.id, home_team_id=home.id,
                          away_team_id=away.id, status=status, kickoff_utc=kickoff, referee=referee,
                          home_goals=score[0], away_goals=score[1])
            s.add(row); s.flush()
            return row

        done = match(400, a, b, KICKOFF - timedelta(days=7), "FT", "M. Oliver, England", (2, 1))
        s.add_all([FixtureTeamStats(fixture_id=done.id, team_id=a.id, opponent_team_id=b.id, is_home=True, goals=2,
                                    shots_on=5, yellow_cards=2, red_cards=1),
                   FixtureTeamStats(fixture_id=done.id, team_id=b.id, opponent_team_id=a.id, is_home=False, goals=1,
                                    shots_on=3, yellow_cards=1, red_cards=None)])
        match(501, a, b, KICKOFF, referee="Michael Oliver")
        match(502, c, d, KICKOFF + timedelta(hours=2))
        match(503, c, a, datetime(2026, 12, 26, 22, 30, tzinfo=timezone.utc))
        s.commit()
    return session_factory


def bet(number, pool, chance=0.70, typical=1.50):
    return Bet(number, pool, 80 if pool == "card" else 5, "Over" if pool == "card" else "Under",
               3.5 if pool == "card" else 2.5, 0.6, chance, typical, 2, {"kind": "x"})


@pytest.fixture
def picks(monkeypatch):
    """A card bet on 501 and an other bet on 502, whatever the odds say, and version 1 alone."""
    monkeypatch.setattr(store, "RULES", (rules,))
    monkeypatch.setattr(rules, "card_bet", lambda f, quotes, form: bet(501, "card") if f.fixture_id == 501 and quotes else None)
    monkeypatch.setattr(rules, "other_bet", lambda f, quotes, form: bet(502, "other") if f.fixture_id == 502 and quotes else None)


@pytest.fixture
def run(played, picks, tmp_path):
    source = archived(tmp_path / "odds.sqlite3", [(NINE - timedelta(hours=1), {501: [bookings(1.5)], 502: [goals(2.4, 1.5)]})])

    def _run(now=NINE, **changes):
        return store.run_day(tmp_path / "mixed.sqlite3", now=now, **{"archive": source, "session_factory": played,
                                                                      "gate": nullcontext, **changes})
    _run.path, _run.archive, _run.sessions = tmp_path / "mixed.sqlite3", source, played
    return _run


def read(path, query):
    with sqlite3.connect(path) as db:
        return db.execute(query).fetchall()


def test_before_eleven_does_nothing(run):
    assert run(NINE - timedelta(minutes=6)) == {"status": "not_yet"} and not run.path.exists()


def test_a_day_is_published_once(run):
    assert run() == {"status": "published", "day": "2026-12-26", "bets": 2, "parlays": 1}
    assert run(NINE + timedelta(minutes=5)) == {"status": "done", "day": "2026-12-26"}
    [(day, version, status, matches, card_odds, named)] = read(
        run.path, "SELECT day, version, status, matches, with_card_odds, referees_named FROM days")
    assert (day, version, status, matches, card_odds, named) == ("2026-12-26", "parlays.v1", "published", 2, 1, 1)
    [(kind, position, typical, good_at, state)] = read(
        run.path, "SELECT kind, position, typical, good_at, status FROM parlays")
    assert (kind, position, typical, good_at, state) == ("mixed_double", 1, 2.25, 2.09, "open")
    assert read(run.path, "SELECT position, fixture_id, bet_id, selection, line, typical FROM parlay_bets") == [
        (1, 501, 80, "Over", 3.5, 1.5), (2, 502, 5, "Under", 2.5, 1.5)]
    assert read(run.path, "SELECT DISTINCT odds_seen_at FROM bets") == [((NINE - timedelta(hours=1)).isoformat(),)]


def test_uses_the_last_odds_seen_before_the_run(tmp_path):
    early, late = NINE - timedelta(hours=2), NINE + timedelta(minutes=1)
    source = archived(tmp_path / "o.sqlite3", [(NINE - timedelta(hours=5), {501: [bookings(1.4)]}), (early, {501: [bookings(1.5)]}),
                                               (late, {501: [bookings(1.7)]})])
    quotes, seen = store.quotes_before(source, [501], NINE)
    assert {q.price for q in quotes if q.selection == "Over"} == {1.5} and seen == {501: early.isoformat()}
    assert {(q.bookmaker, q.bet_id, q.line) for q in quotes} == {("Bet365", 80, 3.5), ("Betano", 80, 3.5)}
    assert store.quotes_before(source, [501], NINE + timedelta(hours=13)) == ([], {})  # the archive has stopped


def test_only_the_days_matches_and_only_with_half_an_hour_to_go(run):
    with run.sessions() as session:
        past, today = store.day_inputs(session, now=NINE)
        assert [f.fixture_id for f in today] == [501, 502]  # 503 is the 27th in Romania
        assert [f.fixture_id for f in store.day_inputs(session, now=KICKOFF - timedelta(minutes=20))[1]] == [502]
        assert [f.referee_name for f in today] == ["Michael Oliver", None]  # as the match card names him
    [match] = past
    assert (match.fixture_id, match.day, match.goals, match.on_target, match.cards) == (400, "2026-12-19", (2, 1), (5, 3), (4, 1))
    assert match.referee == today[0].referee is not None and today[1].referee is None  # "M. Oliver, England" is the same man


def test_a_busy_gate_writes_nothing_and_is_tried_again(run):
    from data_platform.services.refresh_coordination import RefreshBusy

    def busy():
        raise RefreshBusy("busy")
    assert run(gate=busy) == {"status": "busy"} and not run.path.exists()
    assert run(archive=run.path.parent / "missing.sqlite3") == {"status": "busy"}
    assert run(NINE + timedelta(hours=1))["status"] == "published"


def test_after_two_a_day_is_missed_not_filled_in(run):
    late = datetime(2026, 12, 26, 12, 1, tzinfo=timezone.utc)
    assert run(late) == {"status": "missed", "day": "2026-12-26"} and run(late + timedelta(hours=1))["status"] == "done"
    assert read(run.path, "SELECT status, matches FROM days") == [("missed", 0)]


def test_nothing_good_enough_is_recorded_as_a_normal_day(run, monkeypatch):
    monkeypatch.setattr(rules, "card_bet", lambda *a: None)
    assert run() == {"status": "nothing", "day": "2026-12-26", "bets": 1, "parlays": 0}
    assert read(run.path, "SELECT status, matches FROM days") == [("nothing", 2)]


def test_the_arithmetic_runs_outside_the_gate(run, monkeypatch):
    from contextlib import contextmanager

    inside = []

    @contextmanager
    def gate():
        inside.append(True)
        yield
        inside.pop()
    real = rules.form
    monkeypatch.setattr(rules, "form", lambda *a: real(*a) if not inside else pytest.fail("the gate was held"))
    assert run(gate=gate)["status"] == "published"


def test_a_dry_run_writes_nothing(run):
    assert run(dry_run=True)["parlays"] == 1 and not run.path.exists()


def test_the_command_prints_the_day_and_never_the_error_text(monkeypatch, capsys):
    from data_platform import cli

    asked = []
    monkeypatch.setattr(store, "run_day", lambda path, dry_run: asked.append(dry_run) or {
        "status": "published", "day": "2026-12-26", "bets": 2, "parlays": 1})
    assert cli.main(["mixed-parlays-day", "--dry-run"]) == 0 and asked == [True]
    assert "2026-12-26: published, 2 bets, 1 parlays" in capsys.readouterr().out
    monkeypatch.setattr(store, "run_day", lambda path, dry_run: (_ for _ in ()).throw(ValueError("secret")))
    assert cli.main(["mixed-parlays-day"]) == 1 and "secret" not in capsys.readouterr().out


# Two versions at once (D179) ------------------------------------------------------------------------------------------

@pytest.fixture
def both(run, monkeypatch):
    """Version 2 picks 501's cards and 502's goals as version 1 does, at better chances."""
    monkeypatch.setattr(store, "RULES", (second, rules))
    monkeypatch.setattr(second, "other_bet", lambda f, quotes, form: bet(502, "other", 0.80) if f.fixture_id == 502 and quotes else None)
    return run


def test_one_run_records_both_versions_from_the_same_odds(both):
    assert both() == {"status": "published", "day": "2026-12-26", "bets": 2, "parlays": 1,
                      "beside": {"parlays.v1": {"status": "published", "bets": 2, "parlays": 1}}}
    assert read(both.path, "SELECT version, status, published_at, matches FROM days ORDER BY 1") == [
        ("parlays.v1", "published", NINE.isoformat(), 2), ("parlays.v2", "published", NINE.isoformat(), 2)]
    assert read(both.path, "SELECT version, round(chance, 3) FROM parlays ORDER BY 1") == [
        ("parlays.v1", 0.49), ("parlays.v2", 0.56)]
    assert both(NINE + timedelta(minutes=5)) == {"status": "done", "day": "2026-12-26"}


def test_the_answer_is_version_twos(both, monkeypatch):
    monkeypatch.setattr(second, "parlays", lambda *a: [])
    found = both()
    assert (found["status"], found["parlays"], found["beside"]["parlays.v1"]["status"]) == ("nothing", 0, "published")


def test_a_day_version_one_has_already_published_is_left_alone(both, monkeypatch):
    """The release lands at midday: members have seen the day's parlays."""
    monkeypatch.setattr(store, "RULES", (rules,))
    both()
    monkeypatch.setattr(store, "RULES", (second, rules))
    assert both(NINE + timedelta(hours=1)) == {"status": "done", "day": "2026-12-26"}
    assert read(both.path, "SELECT version FROM days") == [("parlays.v1",)]


def test_a_missed_day_is_missed_for_both(both):
    assert both(datetime(2026, 12, 26, 12, 1, tzinfo=timezone.utc))["status"] == "missed"
    assert read(both.path, "SELECT version, status FROM days ORDER BY 1") == [("parlays.v1", "missed"), ("parlays.v2", "missed")]


def test_when_one_version_cannot_be_written_neither_is(both, monkeypatch):
    monkeypatch.setattr(rules, "other_bet", lambda f, q, form: bet(502, "other", None) if f.fixture_id == 502 else None)
    monkeypatch.setattr(rules, "parlays", lambda *a: [])
    with pytest.raises(sqlite3.IntegrityError):
        both()
    assert read(both.path, "SELECT (SELECT COUNT(*) FROM days), (SELECT COUNT(*) FROM bets)") == [(0, 0)]


def test_both_versions_are_settled(both):
    both()
    assert settle(both, loader()) == {"bets": 4, "parlays": 2, "odds": 4}
    assert read(both.path, "SELECT version, status, settled_odds FROM parlays ORDER BY 1") == [
        ("parlays.v1", "won", 2.25), ("parlays.v2", "won", 2.25)]


def test_the_real_second_rules_run_on_stored_matches(run, monkeypatch):
    """Nothing patched in version 2 but the bets that need five bookmakers: its form reads what ``day_inputs`` gives."""
    monkeypatch.setattr(store, "RULES", (second, rules))
    seen = []
    monkeypatch.setattr(second, "other_bet", lambda f, quotes, form: seen.append(form["signals"]["home"]["facts"]["days"]))
    assert run()["status"] == "nothing" and seen == [7, None]


def test_only_a_leagues_regular_rounds_carry_its_season(played):
    from sqlalchemy import select

    from data_platform.models import Competition, Fixture

    def seasons():
        with played() as session:
            past, today = store.day_inputs(session, now=NINE)
            return [match.season for match in (*past, *today)]
    assert seasons() == [2026, 2026, 2026]
    with played() as session:
        session.scalar(select(Fixture).where(Fixture.api_football_id == 400)).round = "Relegation Round - 1"
        session.scalar(select(Fixture).where(Fixture.api_football_id == 501)).round = "Regular Season - 20"
        session.commit()
    assert seasons() == [None, 2026, 2026]
    with played() as session:
        session.scalar(select(Competition)).competition_type = "continental_cup"
        session.commit()
    assert seasons() == [None, None, None]


# Later odds and results (task 5) ------------------------------------------------------------------------------------

def loader(**facts):
    """``stored_matches``' answer: a finished 501 (Alpha v Beta) and 502 (Gamma v Delta), changed by fixture id."""
    found = {501: {"status": "FT", "home_goals": 1, "away_goals": 0, "cards": (3, 1)},
             502: {"status": "FT", "home_goals": 1, "away_goals": 1, "cards": (0, 0)}}
    for name, changes in facts.items():
        found[int(name[1:])].update(changes)
    return lambda ids: {i: found[i] for i in ids}


def settle(run, facts, now=KICKOFF + timedelta(hours=12)):
    return store.settle(run.path, now=now, archive=run.archive, loader=facts)


def test_a_parlay_wins_only_when_every_bet_wins(run):
    run()
    assert settle(run, loader()) == {"bets": 2, "parlays": 1, "odds": 2}
    assert read(run.path, "SELECT fixture_id, result FROM bets ORDER BY 1") == [(501, "won"), (502, "won")]
    assert read(run.path, "SELECT status, settled_odds FROM parlays") == [("won", 2.25)]
    assert settle(run, loader(f501={"cards": (0, 0)})) == {"bets": 0, "parlays": 0, "odds": 0}  # settled stays settled


def test_a_parlay_is_settled_once_every_match_has_ended(run):
    """Not at the first lost bet: a parlay with an extra-time match would then count only when it loses."""
    run()
    settle(run, loader(f501={"cards": (2, 1)}, f502={"status": "2H"}))
    assert read(run.path, "SELECT status, settled_odds FROM parlays") == [("open", None)]
    settle(run, loader(f501={"cards": (2, 1)}))
    assert read(run.path, "SELECT status, settled_odds FROM parlays") == [("lost", 0.0)]


def test_a_postponed_match_drops_out_and_the_odds_are_worked_out_again(run):
    run()
    settle(run, loader(f502={"status": "PST"}))
    assert read(run.path, "SELECT status, settled_odds FROM parlays") == [("won", 1.5)]


def test_all_bets_void_is_void(run):
    run()
    settle(run, loader(f501={"status": "CANC"}, f502={"status": "PST"}))
    assert read(run.path, "SELECT status, settled_odds FROM parlays") == [("void", 1.0)]


def test_no_card_count_means_wait_not_zero(run):
    run()
    settle(run, loader(f501={"cards": None}))
    assert read(run.path, "SELECT status FROM parlays") == [("open",)]
    settle(run, loader())
    assert read(run.path, "SELECT status FROM parlays") == [("won",)]


def test_extra_time_leaves_the_parlay_ungraded(run):
    """The platform holds no 90-minute score for a match that went to extra time."""
    run()
    settle(run, loader(f502={"status": "AET"}))
    assert read(run.path, "SELECT status FROM parlays") == [("ungraded",)]
    assert settle(run, loader())["bets"] == 0


def test_an_extra_time_match_leaves_out_a_lost_parlay_too(run):
    run()
    settle(run, loader(f501={"cards": (0, 0)}, f502={"status": "AET"}))
    assert read(run.path, "SELECT status FROM parlays") == [("ungraded",)]


def test_a_match_moved_to_another_day_is_void_not_graded_on_the_replay(run):
    run()
    moved = {"kickoff": KICKOFF + timedelta(days=1)}
    settle(run, loader(f501={**moved, "status": "NS"}))  # the new date came before anyone saw "postponed"
    assert read(run.path, "SELECT fixture_id, result FROM bets ORDER BY 1") == [(501, "void"), (502, "won")]
    assert read(run.path, "SELECT status, settled_odds FROM parlays") == [("won", 1.5)]


def test_a_later_kickoff_on_the_same_day_still_counts(run):
    run()
    settle(run, loader(f501={"kickoff": (KICKOFF + timedelta(hours=1)).replace(tzinfo=None)}))  # as SQLite gives it
    assert read(run.path, "SELECT status, settled_odds FROM parlays") == [("won", 2.25)]


def test_the_stored_facts_carry_the_kickoff(played):
    from data_platform.services.market_results import stored_matches

    found = stored_matches([501], session_factory=played, gate=nullcontext)[501]
    assert found["kickoff"].replace(tzinfo=timezone.utc) == KICKOFF


def test_only_matches_that_have_kicked_off_are_asked_for(run):
    run()
    asked = []
    settle(run, lambda ids: asked.append(ids) or {}, now=KICKOFF + timedelta(minutes=30))
    assert asked == [[501]]


def test_later_odds_three_hours_on_and_at_kickoff(run, tmp_path, played):
    source = archived(tmp_path / "later.sqlite3", [
        (NINE - timedelta(hours=1), {501: [bookings(1.5)], 502: [goals(2.4, 1.5)]}),
        (NINE + timedelta(hours=2), {501: [bookings(1.4)], 502: [goals(2.4, 1.5)]}),
        (KICKOFF - timedelta(minutes=5), {501: [bookings(1.4, line=4.5)], 502: [goals(2.4, 1.6)]})])
    run(archive=source)
    run.archive = source
    query = "SELECT moment, typical, measured FROM later_odds ORDER BY moment DESC"
    settle(run, lambda ids: {}, now=NINE + timedelta(hours=3, minutes=59))
    assert read(run.path, query) == []
    settle(run, lambda ids: {}, now=NINE + timedelta(hours=4, minutes=1))
    assert read(run.path, query) == [("three_hours", pytest.approx(2.1), 1)]
    settle(run, lambda ids: {})
    assert read(run.path, query) == [("three_hours", pytest.approx(2.1), 1), ("kickoff", None, 1)]  # the 3.5 line has gone


def test_the_mornings_own_odds_are_not_later_odds(run):
    """The archive stopped after publishing: the odds were not seen again, which is not the same as still good."""
    run()
    settle(run, loader())
    assert read(run.path, "SELECT DISTINCT typical, measured FROM later_odds") == [(None, 0)]


def test_a_cycle_a_little_over_three_hours_apart_still_counts(run, tmp_path):
    first, odds = NINE - timedelta(minutes=2), {501: [bookings(1.5)], 502: [goals(2.4, 1.5)]}
    run.archive = archived(tmp_path / "slow.sqlite3", [(first, odds), (first + timedelta(hours=3, minutes=10), odds)])
    run(archive=run.archive)
    settle(run, lambda ids: {})
    assert ("three_hours", 2.25, 1) in read(run.path, "SELECT moment, typical, measured FROM later_odds")


def test_a_half_made_file_does_not_block_the_morning(run):
    sqlite3.connect(run.path).close()
    run.path.touch()
    assert run()["status"] == "published"


def test_a_row_that_cannot_be_written_is_an_error_not_a_done_day(run, monkeypatch):
    monkeypatch.setattr(rules, "card_bet", lambda f, q, form: bet(501, "card", chance=None) if f.fixture_id == 501 else None)
    monkeypatch.setattr(rules, "parlays", lambda *a: [])
    with pytest.raises(sqlite3.IntegrityError):
        run()
    assert read(run.path, "SELECT COUNT(*) FROM days") == [(0,)]


def test_settling_without_a_file_does_nothing(tmp_path):
    assert store.settle(tmp_path / "none.sqlite3", now=NINE, archive=tmp_path / "x", loader=dict) \
        == {"bets": 0, "parlays": 0, "odds": 0}


def test_the_schedule_job_survives_a_parlay_failure(monkeypatch, settings):
    """The parlays run after the schedule sync has let go of the database, and never change its answer."""
    from data_platform import cli
    from data_platform.services import runner_guard
    from data_platform.services.refresh_coordination import read_gate

    entered = []

    def pick(*args, **kwargs):
        with read_gate():
            entered.append(True)
        raise ValueError("no")
    monkeypatch.setattr(runner_guard, "stop", lambda command: False)
    monkeypatch.setattr(store, "run_day", pick)
    for answer in (0, 1):
        monkeypatch.setattr(cli, "cmd_sync_schedule", lambda args, answer=answer: answer)
        assert cli.main(["sync-schedule", "--days-ahead", "7"]) == answer
    assert entered == [True, True]
