"""Priced like this for the new markets (D158, plan 2026-12-18-priced-like-this-new-markets task 4): the check report.
For each new market, a stand-in Most likely pick per past match gets its groups from the matches before it; per
verdict, how often the bet came in against the chance said."""
from __future__ import annotations

import sqlite3
from datetime import date, timedelta

from Scripts.data_platform.services import priced_markets_store as store
from Scripts.ops import priced_markets_check as check


def write(path, rows):
    db = sqlite3.connect(path)
    db.executescript(store.SCHEMA)
    db.executemany(f"INSERT INTO chances VALUES ({', '.join('?' * len(store.COLUMNS))})",
                   [tuple(r[c] for c in store.COLUMNS) for r in rows])
    db.execute("INSERT INTO meta VALUES ('since', ?)", (min(r["date"] for r in rows),))
    db.commit()
    db.close()


def rows():
    """Ten teams playing each other from January; every match prices first-half goals over and under 0.5."""
    out, fid = [], 0
    start = date(2026, 1, 13)
    for day in range(330):
        home, away = 1 + day % 10, 1 + (day + 3) % 10
        fid += 1
        for side, chance, won in (("over", 0.70, day % 3 != 0), ("under", 0.30, day % 3 == 0)):
            out.append({"fixture_id": fid, "date": (start + timedelta(days=day)).isoformat(), "season": 2026,
                        "competition": "EPL", "home_id": home, "away_id": away, "home": f"T{home}", "away": f"T{away}",
                        "market": "h1_goals", "side": side, "line": 0.5, "chance": chance,
                        "result": "won" if won else "lost"})
    return out


def test_check_reports_per_verdict(tmp_path):
    path = tmp_path / "priced_markets.sqlite3"
    write(path, rows())
    found = check.run(path, start="2026-10-01", end="2026-12-31")
    h1 = found["h1_goals"]
    october_on = sum(1 for r in rows() if r["side"] == "over" and r["date"] >= "2026-10-01")
    assert h1["picks"] == october_on and 0 < h1["with_groups"] <= h1["picks"]
    assert sum(v["picks"] for v in h1["verdicts"].values()) == h1["with_groups"]
    for v in h1["verdicts"].values():
        assert 0 <= v["won"] <= v["picks"] and v["expected"] == round(0.70 * v["picks"], 1)
    assert found["home_goals"] == {"picks": 0, "with_groups": 0, "verdicts": {}}
    text = check.report(found, start="2026-10-01", end="2026-12-31")
    assert "Goals in the first half" in text and "came in" in text


def test_check_counts_only_the_leagues_a_card_gives_groups(tmp_path):
    """Cards get Priced like this in the domestic leagues only; the check mirrors them."""
    path = tmp_path / "priced_markets.sqlite3"
    cup = [dict(r, competition="UCL", fixture_id=r["fixture_id"] + 100000) for r in rows()]
    write(path, rows() + cup)
    assert check.run(path, start="2026-10-01", end="2026-12-31")["h1_goals"]["picks"] == \
        sum(1 for r in rows() if r["side"] == "over" and r["date"] >= "2026-10-01")
