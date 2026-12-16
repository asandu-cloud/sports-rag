"""Priced like this (D156): the study of whether the groups mean anything, on synthetic history."""
from datetime import date, timedelta
import json

import numpy as np
import pytest

from Scripts.data_platform import priced_groups as pg
from Scripts.ops import priced_groups_study as study


def synthetic_history(*, seed=0, seasons=(2016, 2017, 2018, 2019), teams=12, boost=None):
    """A double round robin per season; goals drawn from the priced means, or from boosted means for the teams in
    ``boost`` (their matches come in with more goals than priced)."""
    rng = np.random.default_rng(seed)
    rows, key = [], 0
    for season in seasons:
        day = date(season, 8, 10)
        pairs = [(h, a) for h in range(1, teams + 1) for a in range(1, teams + 1) if h != a]
        rng.shuffle(pairs)
        for i, (h, a) in enumerate(pairs):
            hm, am = float(rng.uniform(0.8, 2.2)), float(rng.uniform(0.6, 1.8))
            factor = 1.8 if boost and (h in boost or a in boost) else 1.0
            hg, ag = int(rng.poisson(hm * factor)), int(rng.poisson(am * factor))
            key += 1
            rows.append({"source": "test", "match_key": f"t:{key}",
                         "date": (day + timedelta(days=i // 3)).isoformat(), "season": f"{season}/{(season + 1) % 100:02d}",
                         "competition": "EPL", "home_id": h, "away_id": a, "home": f"T{h}", "away": f"T{a}",
                         "home_goals": hg, "away_goals": ag, "corners": 10, "home_mean": hm, "away_mean": am,
                         "fit_error": 0.0, "corners_over": {}})
    return rows


def test_study_groups_match_card_rules():
    history = synthetic_history(seasons=(2016, 2017))
    prepared = study.prepare(history)
    checked = 0
    for m in range(len(history) - 1, len(history) - 40, -3):
        target = history[m]
        for b in (0, 5, 9, 11):
            bet = study.bet_dict(b)
            chance = float(prepared.chance[m, b, 0])
            since = pg.window_start(target["date"])
            card = {"home": pg.team_group(history, target["home_id"], bet, chance, target["date"], since, view="home"),
                    "away": pg.team_group(history, target["away_id"], bet, chance, target["date"], since, view="away"),
                    "league": pg.league_group(history, "EPL", bet, chance, target["date"], since)}
            mine = study.groups_for(prepared, m, b, chance)
            for key, rows in card.items():
                assert {(r["date"], r["home_id"], r["away_id"]) for r in rows} == {
                    (history[i]["date"], history[i]["home_id"], history[i]["away_id"]) for i in mine[key][0]}
                checked += 1
    assert checked > 50


def test_no_future_matches_in_groups():
    history = synthetic_history(seasons=(2016, 2017))
    prepared = study.prepare(history)
    m = len(history) - 1
    for indices, _ in study.groups_for(prepared, m, 5, 0.55).values():
        assert all(history[i]["date"] < history[m]["date"] for i in indices)


def test_rows_keep_only_bets_in_most_likely_range():
    prepared = study.prepare(synthetic_history(seasons=(2016, 2017)))
    rows = list(study.rows_for(prepared, seasons=[2017]))
    assert rows and all(study.LOW <= r["chance"] <= study.HIGH for r in rows)
    assert all(sum(g is not None for g in (r["home"], r["away"], r["league"])) >= 2 for r in rows)


def test_calibrated_history_agrees_bucket_near_zero():
    prepared = study.prepare(synthetic_history(seed=1))
    found = study.summarise(list(study.rows_for(prepared, seasons=[2018, 2019])), alpha=0.10)
    agrees = found["groups"]["agrees"]
    assert agrees["n"] > 0 and agrees["low"] <= 0 <= agrees["high"]
    assert agrees["lift_low"] <= 0 <= agrees["lift_high"]


def test_planted_edge_is_found():
    prepared = study.prepare(synthetic_history(seed=2, boost=set(range(1, 7))))
    found = study.summarise(list(study.rows_for(prepared, seasons=[2018, 2019])), alpha=0.10)
    assert found["groups"]["agrees"]["lift_low"] > 0 and study.passed(found)
    assert found["groups"]["agrees"]["diff"] > found["groups"]["in_line"]["diff"]


def test_choose_alpha_prefers_point_ten_on_ties():
    row = {"date": "2020-01-01", "chance": 0.6, "won": True, "home": None, "away": None, "league": None,
           "combined": {"n": 24, "won": 14, "expected": 14.4, "upper": 0.5, "lower": 0.5}}
    group = {"n": 12, "won": 7, "expected": 7.2, "upper": 0.5, "lower": 0.5}
    rows = [{**row, "home": group, "league": group}] * 50
    assert study.choose_alpha(rows) == 0.10


def test_locked_run_refuses_second_time(tmp_path, monkeypatch):
    history = tmp_path / "ph.sqlite3"
    monkeypatch.setattr(study, "_load", lambda path: synthetic_history(seasons=(2022, 2023)))
    out = tmp_path / "priced-groups-2026-12-17"
    args = ["run", "--block", "locked", "--alpha", "0.10", "--history", str(history), "--out", str(out)]
    assert study.main(args) == 0
    written = json.loads((out / f"locked-{pg.VERSION}-alpha0.10.json").read_text())
    assert written["block"] == "locked" and "groups" in written["summary"]
    assert study.main(args[:-1] + [str(tmp_path / "priced-groups-2026-12-18")]) == 2


def test_a_lean_shared_by_every_bet_does_not_pass():
    """Every bet comes in 5 points more often than priced, whatever its groups say (the averages' own lean): agreeing
    bets beat their price, but no better than any bet, so the study must not pass."""
    rng = np.random.default_rng(4)
    rows = []
    for i in range(6000):
        chance = float(rng.uniform(0.5, 0.77))
        readings = [{"n": 12, "won": 8, "expected": 8.0, "upper": float(rng.uniform()), "lower": float(rng.uniform())}
                    for _ in KEYS_]
        rows.append({"date": f"2024-{1 + i % 12:02d}-{1 + i % 28:02d}", "chance": chance,
                     "won": bool(rng.uniform() < chance + 0.05), "home": readings[0], "away": readings[1],
                     "league": readings[2], "combined": readings[0]})
    found = study.summarise(rows, alpha=0.20)
    agrees = found["groups"]["agrees"]
    assert agrees["low"] > 0  # the spec's first wording would have passed on this
    assert agrees["lift_low"] <= 0 <= agrees["lift_high"]
    assert not study.passed(found)


KEYS_ = ("home", "away", "league")


def test_cards_writes_v1_and_v2_side_by_side(tmp_path):
    from datetime import datetime, timezone

    def card(event_id):
        return {"fixture": {"event_id": event_id, "league": "EPL", "home_team": "Brighton", "away_team": "Brentford",
                            "kickoff": "2026-11-08T14:00:00+00:00"},
                "recommendations": {"most_likely": [{"label": "Over 1.5 goals", "chance": 0.74, "market": "goals"}]}}

    class Marker:
        def __init__(self, version):
            self.version, self.seen = version, []

        def attach(self, target, canonical_results, *, now):
            self.seen.append((target["fixture"]["event_id"], canonical_results))
            target["recommendations"]["evidence"] = {"version": self.version}
            target["recommendations"]["most_likely"][0]["evidence"] = {"verdict": self.version}

    reader = lambda ids: {e: (card(e), [{"marker": e}]) for e in ids if e != "404"}
    v1, v2 = Marker("pick-evidence.v1"), Marker(pg.VERSION)
    written = study.write_cards(["1001", "1002", "404"], reader=reader, v1=v1, v2=v2, out=tmp_path,
                                now=datetime(2026, 12, 16, tzinfo=timezone.utc))
    assert written == ["1001", "1002"]
    found = json.loads((tmp_path / "card-1001.json").read_text())
    assert found["fixture"]["home_team"] == "Brighton"
    assert found["v1"]["evidence"] == {"version": "pick-evidence.v1"}
    assert found["v2"]["evidence"] == {"version": pg.VERSION}
    assert found["v1"]["most_likely"][0] == {"label": "Over 1.5 goals", "chance": 0.74,
                                             "evidence": {"verdict": "pick-evidence.v1"}}
    assert found["v2"]["most_likely"][0]["evidence"] == {"verdict": pg.VERSION}
    assert v1.seen == v2.seen == [("1001", [{"marker": "1001"}]), ("1002", [{"marker": "1002"}])]
