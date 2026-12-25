"""Pick evidence on the website's cards (D82): the history (football-data's two seasons and this season from the
platform database) is loaded once an hour, prices are read once per match, and a failure leaves the card as it was."""
import copy
from datetime import datetime, timedelta, timezone
import sqlite3

import pytest

from Scripts.tests.data_platform.test_pick_evidence import FIGURES, block, pick

NOW = datetime(2026, 11, 21, 12, tzinfo=timezone.utc)
H, A = 40, 52


def football_data(path, n=12):
    """A football-data file with ``n`` home wins for H and ``n`` away draws for A in 2024/25, plus rows that must be
    left out: an older season, a cup-less division, a match without corners and one without prices."""
    db = sqlite3.connect(path)
    db.executescript("""
        create table matches (id integer primary key, competition text, season integer, match_date text,
            home_name text, away_name text, home_team_api_id integer, away_team_api_id integer,
            fthg integer, ftag integer, hc integer, ac integer);
        create table odds (match_id integer, market text, bookmaker text, closing integer, selection text,
            price real);""")
    def add(i, comp, season, home_id, away_id, hg, ag, hc=5, ac=4, prices=(1.6, 4.0, 5.5)):
        db.execute("insert into matches values (?,?,?,?,?,?,?,?,?,?,?,?)",
                   (i, comp, season, f"2025-01-{1 + i % 28:02d}", f"fd{home_id}", f"fd{away_id}", home_id, away_id,
                    hg, ag, hc, ac))
        for selection, price in zip(("home", "draw", "away"), prices or ()):
            db.execute("insert into odds values (?,?,?,?,?,?)", (i, "1x2", "Market average", 0, selection, price))
            db.execute("insert into odds values (?,?,?,?,?,?)", (i, "1x2", "Pinnacle", 0, selection, 9.9))
    for i in range(n):
        add(i, "EPL", 2024, H, 1000 + i, 1, 0)
        add(100 + i, "EPL", 2024, 2000 + i, A, 1, 1, prices=(2.0, 3.4, 5.5))
    for i in range(40):
        add(200 + i, "EPL", 2025, 3000 + i, 4000 + i, 2, 1)
    add(900, "EPL", 2023, H, 5000, 1, 0)                   # before August 2024
    add(901, "Liga Portugal 2", 2024, H, 5000, 1, 0)        # not one of the ten leagues
    add(902, "EPL", 2024, H, 5000, 1, 0, hc=None)           # no corners
    add(903, "EPL", 2024, H, 5000, 1, 0, prices=None)       # no prices
    db.commit(); db.close()
    return path


class Platform:
    """The platform database's side, counting what it was asked."""

    def __init__(self, finished=(), prices=None, teams=(H, A), fail=False):
        self._finished, self._prices, self._teams, self.fail = list(finished), prices or {}, teams, fail
        self.asked_prices, self.asked_finished = [], 0

    def finished(self, *, after_season, competitions):
        if self.fail:
            raise RuntimeError("database is locked")
        self.asked_finished += 1
        assert after_season == 2025
        return [dict(r) for r in self._finished]

    def prices(self, event_ids):
        self.asked_prices.append(sorted(event_ids))
        return {e: self._prices[e] for e in event_ids if e in self._prices}

    def teams(self, event_id):
        return self._teams

    def names(self, api_ids):
        return {H: "Manchester City", A: "Nottingham Forest"}


def this_season(event_id, day, corners=10):
    return {"event_id": event_id, "date": f"2026-10-{day:02d}", "season": "2026/27", "competition": "EPL",
            "home_id": H, "away_id": 77, "home": "Manchester City", "away": "Wolves", "home_goals": 3,
            "away_goals": 0, "corners": corners}


def card(league="EPL", most_likely=None):
    over = pick("goals", "over", 1.5, chance=0.7, price=1.33, label="Over 1.5 goals")
    return {"fixture": {"event_id": "1557465", "league": league, "home_team": "Manchester City",
                        "away_team": "Nottingham Forest", "kickoff": "2026-11-21T15:00:00+00:00"},
            "metrics": {"result_probabilities": FIGURES["result_chances"], "team_goals": FIGURES["goals_expected"],
                        "projected_total_goals": 2.7},
            "recommendations": block([over] if most_likely is None else most_likely)}


CORNERS = [{"market": {"group": "corners"}, "projection": {"value": 10.4}}]


def service(tmp_path, platform, **kw):
    from data_platform.services.pick_evidence_service import History, PickEvidence

    return PickEvidence(History(football_data=football_data(tmp_path / "fd.sqlite3", **kw), platform=platform))


def test_history_keeps_two_seasons_of_the_ten_leagues_with_prices_and_corners_and_adds_this_season(tmp_path):
    from data_platform.services.pick_evidence_service import History

    platform = Platform(finished=[this_season("1", 3), this_season("2", 4), this_season("3", 5, corners=None)],
                        prices={"1": {"home": 1.4, "draw": 4.5, "away": 7.0}, "3": {"home": 1.5, "draw": 4, "away": 6}})
    rows = History(football_data=football_data(tmp_path / "fd.sqlite3"), platform=platform).rows(NOW)
    assert len(rows) == 12 + 12 + 40 + 1
    first = next(r for r in rows if r["home_id"] == H and r["season"] == "2024/25")
    assert first == {"date": first["date"], "season": "2024/25", "competition": "EPL", "home_id": H, "away_id": 1000,
                     "home": "Manchester City", "away": "fd1000", "home_goals": 1, "away_goals": 0, "corners": 9,
                     "home_price": 1.6, "draw_price": 4.0, "away_price": 5.5}
    ours = next(r for r in rows if r["season"] == "2026/27")
    assert (ours["date"], ours["home_price"], ours["away_price"], ours["corners"]) == ("2026-10-03", 1.4, 7.0, 10)


def test_history_is_read_once_an_hour_and_each_matchs_price_once(tmp_path):
    from data_platform.services.pick_evidence_service import History

    platform = Platform(finished=[this_season("1", 3), this_season("2", 4)],
                        prices={"1": {"home": 1.4, "draw": 4.5, "away": 7.0}})
    history = History(football_data=football_data(tmp_path / "fd.sqlite3"), platform=platform)
    history.rows(NOW); history.rows(NOW + timedelta(minutes=59))
    assert platform.asked_finished == 1
    history.rows(NOW + timedelta(minutes=61))
    assert platform.asked_finished == 2
    assert platform.asked_prices == [["1", "2"], ["2"]]  # a priced match is not asked again


def test_attach_adds_the_story_the_groups_and_each_picks_evidence_and_changes_nothing_else(tmp_path):
    target = card()
    before = copy.deepcopy(target)
    service(tmp_path, Platform()).attach(target, CORNERS, now=NOW)
    added = target["recommendations"]
    assert added["story"]["lead"] == "Manchester City are clear favourites, with most goals expected from " \
                                     "Manchester City."
    assert added["story"]["corners_expected"] == 10.4
    assert [g["key"] for g in added["evidence"]["groups"]] == ["home", "away", "league"]
    assert added["most_likely"][0]["evidence"]["verdict"]
    stripped = copy.deepcopy(target)
    del stripped["recommendations"]["story"], stripped["recommendations"]["evidence"]
    for item in stripped["recommendations"]["most_likely"]:
        del item["evidence"]
    assert stripped == before


def test_a_european_cup_card_gets_the_story_only_and_no_history_is_read(tmp_path):
    platform = Platform()
    target = card(league="UCL")
    service(tmp_path, platform).attach(target, CORNERS, now=NOW)
    assert target["recommendations"]["story"] and "evidence" not in target["recommendations"]
    assert platform.asked_finished == 0


def test_a_failed_history_read_leaves_the_picks_as_they_were_and_is_tried_again_after_five_minutes(tmp_path):
    platform = Platform(fail=True)
    evidence = service(tmp_path, platform)
    target = card()
    evidence.attach(target, CORNERS, now=NOW)
    assert "evidence" not in target["recommendations"] and "evidence" not in target["recommendations"]["most_likely"][0]
    assert target["recommendations"]["story"]  # the story needs no history
    platform.fail = False
    evidence.attach(target, CORNERS, now=NOW + timedelta(minutes=4))
    assert "evidence" not in target["recommendations"]
    evidence.attach(target, CORNERS, now=NOW + timedelta(minutes=6))
    assert target["recommendations"]["evidence"]


def test_a_card_without_recommendations_is_left_alone(tmp_path):
    target = {**card(), "recommendations": None}
    service(tmp_path, Platform()).attach(target, CORNERS, now=NOW)
    assert target["recommendations"] is None


def test_the_switch_is_off_unless_it_says_on(monkeypatch):
    from data_platform.services import pick_evidence_service

    monkeypatch.delenv("SPIX_PICK_EVIDENCE", raising=False)
    assert not pick_evidence_service.enabled()
    monkeypatch.setenv("SPIX_PICK_EVIDENCE", " On ")
    assert pick_evidence_service.enabled()


# ---- the refresh gate (the orchestrator's go-live note) --------------------------------------------------------------

class Gate:
    """Stands in for the refresh gate: refuses at once while ``busy``, counting every try."""

    def __init__(self):
        self.busy, self.tries = False, 0

    def __call__(self):
        from contextlib import contextmanager
        from data_platform.services.refresh_coordination import RefreshBusy

        @contextmanager
        def gate():
            self.tries += 1
            if self.busy:
                raise RefreshBusy("refresh running")
            yield
        return gate()


def gated(tmp_path, platform, gate):
    from data_platform.services.pick_evidence_service import History, PickEvidence

    return PickEvidence(History(football_data=football_data(tmp_path / "fd.sqlite3"), platform=platform, gate=gate))


def test_during_a_refresh_the_database_is_not_read_and_the_next_try_waits_five_minutes(tmp_path):
    platform, gate = Platform(), Gate()
    gate.busy = True
    evidence = gated(tmp_path, platform, gate)
    first = card()
    evidence.attach(first, CORNERS, now=NOW)
    assert "evidence" not in first["recommendations"] and first["recommendations"]["story"]
    assert platform.asked_finished == 0
    tries = gate.tries
    evidence.attach(card(), CORNERS, now=NOW + timedelta(minutes=4))
    assert gate.tries == tries  # no new try inside five minutes
    gate.busy = False
    later = card()
    evidence.attach(later, CORNERS, now=NOW + timedelta(minutes=6))
    assert later["recommendations"]["evidence"] and platform.asked_finished == 1


def test_a_refresh_after_a_good_load_keeps_the_last_good_history(tmp_path):
    platform, gate = Platform(), Gate()
    evidence = gated(tmp_path, platform, gate)
    evidence.attach(card(), CORNERS, now=NOW)
    gate.busy = True
    target = card()
    evidence.attach(target, CORNERS, now=NOW + timedelta(minutes=61))
    assert target["recommendations"]["evidence"]["groups"] and platform.asked_finished == 1


def test_every_database_read_goes_through_the_gate(tmp_path):
    platform, gate = Platform(), Gate()
    gated(tmp_path, platform, gate).attach(card(), CORNERS, now=NOW)
    assert gate.tries == 2  # the fixture's teams, then the history


def test_the_read_gate_refuses_at_once_while_a_refresh_is_incomplete_and_sends_no_alert(settings, monkeypatch):
    from pathlib import Path

    import pytest
    from data_platform.services import refresh_alerts, refresh_coordination
    from data_platform.services.refresh_coordination import RefreshBusy, read_gate

    observed = []
    monkeypatch.setattr(refresh_alerts, "observe_gate", lambda *a, **k: observed.append(a))
    _, marker = refresh_coordination._paths()
    with read_gate():
        pass
    Path(marker).write_text("in progress\n")
    with pytest.raises(RefreshBusy):
        with read_gate():
            pass
    assert observed == []


# ---- Priced like this (D156): SPIX_PICK_EVIDENCE=priced ---------------------------------------------------------------

def priced_file(path, *, n_team=14, n_league=45):
    """A past-prices file built with the real builder: H's and A's matches and the league's, with goal means."""
    from data_platform.services import priced_history_store as store
    from Scripts.tests.data_platform.test_priced_history_store import FD_SCHEMA

    fd = path.with_name("fd-priced.sqlite3")
    if not fd.exists():
        with sqlite3.connect(fd) as db:
            db.executescript(FD_SCHEMA)
    rows, key = [], 0

    def add(day, home_id, away_id, hg, ag, hm, am):
        nonlocal key
        key += 1
        rows.append({"source": "platform", "match_key": f"af:{key}", "date": day, "season": "2025/26",
                     "competition": "EPL", "home_id": home_id, "away_id": away_id, "home": f"T{home_id}",
                     "away": f"T{away_id}", "home_goals": hg, "away_goals": ag, "corners": 10, "home_mean": hm,
                     "away_mean": am, "fit_error": 0.0, "corners_over": {}})
    for i in range(n_team):
        add(f"2025-10-{1 + i:02d}", H, 1000 + i, 2, 1, 1.6 + i / 50, 1.1)
        add(f"2025-11-{1 + i:02d}", 2000 + i, A, 1, 1, 1.4, 1.0 + i / 50)
    for i in range(n_league):
        add(f"2026-0{1 + i % 5}-{1 + i % 27:02d}", 3000 + i, 4000 + i, i % 4, 1, 1.5, 1.2)
    store.build(path, football_data=fd, fresh_rows=rows)
    return path


def priced_service(path, platform=None):
    from data_platform.services.pick_evidence_service import History, PricedHistory, PricedPickEvidence

    return PricedPickEvidence(PricedHistory(path), teams=History(football_data=path.with_name("none.sqlite3"),
                                                                 platform=platform or Platform()))


def test_mode_values(monkeypatch):
    from data_platform.services import pick_evidence_service as s

    for raw, expected in (("priced", "priced"), (" Priced ", "priced"), ("on", "on"), ("", "off"), ("yes", "off")):
        monkeypatch.setenv("SPIX_PICK_EVIDENCE", raw)
        assert s.mode() == expected and s.enabled() == (expected != "off")
    monkeypatch.delenv("SPIX_PICK_EVIDENCE")
    assert s.mode() == "off"


def test_priced_mode_attaches_v2(tmp_path):
    from data_platform import priced_groups

    target = card()
    before = copy.deepcopy(target)
    priced_service(priced_file(tmp_path / "ph.sqlite3")).attach(target, CORNERS, now=NOW)
    block = target["recommendations"]
    assert block["evidence"]["version"] == priced_groups.VERSION and block["evidence"]["alpha"] == priced_groups.ALPHA
    found = block["most_likely"][0]["evidence"]
    assert found["verdict"] in priced_groups.VERDICTS and {g["key"] for g in found["groups"]} == {"home", "away",
                                                                                                 "league"}
    for group in found["groups"]:
        assert group["of"] == len(group["matches"]) and group["expected"] == pytest.approx(
            sum(m["chance"] for m in group["matches"]), abs=0.06)
    assert block["story"]
    for item in block["most_likely"]:
        item.pop("evidence", None)
    block.pop("story"), block.pop("evidence")
    assert target == before


def test_priced_mode_without_file_keeps_card(tmp_path):
    target = card()
    before = copy.deepcopy(target)
    priced_service(tmp_path / "missing.sqlite3").attach(target, CORNERS, now=NOW)
    block = target["recommendations"]
    assert block.pop("story") and "evidence" not in block
    assert all("evidence" not in item for item in block["most_likely"])
    assert target == before


def test_priced_history_reloads_on_mtime_change(tmp_path, monkeypatch):
    import os
    from data_platform.services import priced_history_store as store
    from data_platform.services.pick_evidence_service import PricedHistory

    path = priced_file(tmp_path / "ph.sqlite3", n_league=20)
    reads = []
    real = store.read
    monkeypatch.setattr(store, "read", lambda p: reads.append(p) or real(p))
    history = PricedHistory(path)
    first = len(history.subset(NOW, "EPL", (H, A)))
    history.subset(NOW + timedelta(minutes=1), "EPL", (H, A))
    assert len(reads) == 1  # checked at most once per KEEP
    priced_file(path, n_league=30)
    os.utime(path, (NOW.timestamp() + 99, NOW.timestamp() + 99))
    second = len(history.subset(NOW + timedelta(hours=2), "EPL", (H, A)))
    assert len(reads) == 2 and second == first + 10
    history.subset(NOW + timedelta(hours=4), "EPL", (H, A))
    assert len(reads) == 2  # unchanged file: not read again
    monkeypatch.setattr(store, "read", lambda p: (_ for _ in ()).throw(sqlite3.DatabaseError("bad")))
    os.utime(path, (NOW.timestamp() + 999, NOW.timestamp() + 999))
    assert len(history.subset(NOW + timedelta(hours=6), "EPL", (H, A))) == second  # keeps the last good rows


def test_priced_history_keeps_only_matches_a_card_can_reach(tmp_path):
    """The file holds 14 seasons; a card reads from 1 August two seasons back, so the website keeps matches from the
    window of a match up to a year old and drops the rest (memory on the server)."""
    from data_platform.services import priced_history_store as store
    from data_platform.services.pick_evidence_service import PricedHistory

    path = priced_file(tmp_path / "ph.sqlite3", n_league=20)
    old = [{"source": "platform", "match_key": f"af:old{i}", "date": f"2019-10-{1 + i:02d}", "season": "2019/20",
            "competition": "EPL", "home_id": H, "away_id": 9000 + i, "home": "T", "away": "U", "home_goals": 1,
            "away_goals": 0, "corners": 9, "home_mean": 1.5, "away_mean": 1.1, "fit_error": 0.0, "corners_over": {}}
           for i in range(5)]
    kept = store.read(path)
    store.build(path, football_data=path.with_name("fd-priced.sqlite3"), fresh_rows=kept + old)
    dates = [r["date"] for r in PricedHistory(path).subset(NOW, "EPL", (H, A))]
    assert len(dates) == len(kept) and min(dates) >= "2023-08-01"


def priced_markets_file(path, rows):
    from data_platform.services import priced_markets_store as markets

    db = sqlite3.connect(path)
    db.executescript(markets.SCHEMA)
    db.executemany(f"INSERT INTO chances VALUES ({', '.join('?' * len(markets.COLUMNS))})",
                   [tuple(r[c] for c in markets.COLUMNS) for r in rows])
    db.executemany("INSERT INTO meta VALUES (?, ?)", [("since", min(r["date"] for r in rows)), ("rows", str(len(rows)))])
    db.commit()
    db.close()
    return path


def test_priced_mode_gives_a_new_market_pick_its_groups(tmp_path):
    """D158: a Most likely pick in a new market reads the past-chances file; the card's window stays today's."""
    from data_platform import priced_groups
    from data_platform.services.pick_evidence_service import History, PricedHistory, PricedMarkets, PricedPickEvidence

    def row(i, day, home_id, away_id, market):
        return {"fixture_id": i, "date": f"2026-{day}", "season": 2025, "competition": "EPL", "home_id": home_id,
                "away_id": away_id, "home": f"T{home_id}", "away": f"T{away_id}", "market": market, "side": "over",
                "line": 1.5, "chance": 0.5 + (i % 7) / 100, "result": "won" if i % 2 else "lost"}

    rows = [row(i, f"02-{1 + i:02d}", H, 1000 + i, "home_goals") for i in range(10)]
    rows += [row(100 + i, f"03-{1 + i:02d}", 2000 + i, A, "home_goals") for i in range(10)]
    rows += [row(200 + i, f"04-{1 + i:02d}", 3000 + i, 4000 + i, "home_goals") for i in range(25)]
    path = priced_markets_file(tmp_path / "pm.sqlite3", rows)
    team_goals = pick("home_goals", "over", 1.5, chance=0.55, price=1.75, label="Manchester City over 1.5 goals")
    target = card(most_likely=[team_goals])
    service = PricedPickEvidence(PricedHistory(tmp_path / "missing.sqlite3"),
                                 teams=History(football_data=tmp_path / "none.sqlite3", platform=Platform()),
                                 markets=PricedMarkets(path))
    service.attach(target, CORNERS, now=NOW)
    block = target["recommendations"]
    found = block["most_likely"][0]["evidence"]
    assert [g["key"] for g in found["groups"]] == ["home", "away", "league"] and found["since"] == "2026-02-01"
    assert block["evidence"]["since"] == priced_groups.window_start("2026-11-21")
    # without the file the card is as before: no groups for the new-market pick
    plain = card(most_likely=[pick("home_goals", "over", 1.5, chance=0.55, price=1.75, label="City over 1.5 goals")])
    PricedPickEvidence(PricedHistory(tmp_path / "missing.sqlite3"),
                       teams=History(football_data=tmp_path / "none.sqlite3", platform=Platform()),
                       markets=PricedMarkets(tmp_path / "no-markets.sqlite3")).attach(plain, CORNERS, now=NOW)
    assert "evidence" not in plain["recommendations"]["most_likely"][0]


# ---- Most likely only with Priced like this (D162) -------------------------------------------------------------------

FIXTURE = {"event_id": "1557465", "league": "EPL", "home_team": "Manchester City", "away_team": "Nottingham Forest",
           "kickoff": "2026-11-21T15:00:00+00:00"}
OVER_1_5 = pick("goals", "over", 1.5, chance=0.7, price=1.33, label="Over 1.5 goals")
CORNERS_OVER = pick("corners", "over", 8.5, chance=0.7, price=1.35, label="Over 8.5 corners")


def test_check_for_backs_only_bets_with_two_groups(tmp_path):
    check = priced_service(priced_file(tmp_path / "ph.sqlite3")).check_for(FIXTURE, now=NOW)
    assert callable(check)
    assert check(OVER_1_5, [OVER_1_5, CORNERS_OVER]) is True
    assert check(CORNERS_OVER, [OVER_1_5, CORNERS_OVER]) is False  # the file has no corners lines


def test_check_for_answers_the_same_as_the_evidence_shown(tmp_path):
    from data_platform import priced_groups

    service = priced_service(priced_file(tmp_path / "ph.sqlite3"))
    check = service.check_for(FIXTURE, now=NOW)
    target = card(most_likely=[OVER_1_5])
    service.attach(target, CORNERS, now=NOW)
    assert check(OVER_1_5, [OVER_1_5]) == ("evidence" in target["recommendations"]["most_likely"][0])
    assert priced_groups.pick_evidence_v2  # the one function both use


def test_check_for_says_why_it_cannot_check(tmp_path):
    path = priced_file(tmp_path / "ph.sqlite3")
    assert priced_service(path).check_for({**FIXTURE, "league": "UCL"}, now=NOW) == "not_domestic"
    assert priced_service(tmp_path / "missing.sqlite3").check_for(FIXTURE, now=NOW) == "unavailable"
    assert priced_service(path, Platform(teams=None)).check_for(FIXTURE, now=NOW) == "unavailable"


def test_check_for_fails_closed_while_the_database_is_busy(tmp_path):
    from data_platform.services.pick_evidence_service import History, PricedHistory, PricedPickEvidence

    class Busy(Platform):
        def teams(self, event_id):
            raise RuntimeError("database is locked")

    service = PricedPickEvidence(PricedHistory(priced_file(tmp_path / "ph.sqlite3")),
                                 teams=History(football_data=tmp_path / "none.sqlite3", platform=Busy()))
    assert service.check_for(FIXTURE, now=NOW) == "unavailable"


def test_check_for_answers_each_bet_once_until_the_files_change(tmp_path, monkeypatch):
    from data_platform import priced_groups

    path = priced_file(tmp_path / "ph.sqlite3")
    service, calls, real = priced_service(path), [], priced_groups.pick_evidence_v2
    monkeypatch.setattr(priced_groups, "pick_evidence_v2", lambda *a, **k: calls.append(1) or real(*a, **k))
    for _ in range(3):  # the board builds the same card every 90 seconds
        assert service.check_for(FIXTURE, now=NOW)(OVER_1_5, [OVER_1_5]) is True
    assert len(calls) == 1
    import os
    os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 60))  # the daily refresh rebuilt the file
    service.check_for(FIXTURE, now=NOW + timedelta(hours=2))(OVER_1_5, [OVER_1_5])
    assert len(calls) == 2
