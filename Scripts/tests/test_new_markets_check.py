"""New markets (D158, plan 2026-12-17-new-markets task 9): the size and load check evaluates each stored event with
the switch off and on, set inline for the call only, and reports options per market, the read's packed size and the
card's build time. No database, no requests, no ``.env``."""
from __future__ import annotations

import json
import os

import pytest

from Scripts.ops import new_markets_check as check
from Scripts.tests.data_platform.test_new_markets_options import row
from Scripts.tests.data_platform.test_recommendations import all_markets_results

ROWS = [row(b, 12, sel, None, p) for b, ps in {"A": (1.40, 1.30, 1.95), "B": (1.38, 1.32, 1.90)}.items()
        for sel, p in zip(("Home/Draw", "Home/Away", "Draw/Away"), ps)] \
    + [row(b, 6, side, 1.5, p) for b in "AB" for side, p in (("Over", 3.0), ("Under", 1.4))]


def fake_evaluate(seen):
    """Today's five markets; with the switch on and prices on the event, the priced-only result as well."""
    def evaluate(event, league, **kwargs):
        switch = os.environ.get("SPIX_NEW_MARKETS")
        seen.append((switch, bool(event.get("extra_markets"))))
        results = all_markets_results()
        for result in results:
            result.setdefault("context", {})["engine_switches"] = {"SPIX_NEW_MARKETS": switch}
        if switch == "on" and event.get("extra_markets"):
            results.append({"market": {"key": "priced_markets", "group": "priced_markets"},
                            "fixture": {"home_team": "Lyon", "away_team": "Lens"}, "projection": {"value": None},
                            "decision": {"status": "unavailable"},
                            "context": {"priced_rows": event["extra_markets"],
                                        "engine_switches": {"SPIX_NEW_MARKETS": "on"}}})
        return results
    return evaluate


def fixture(fixture_id=7):
    return {"league": "Ligue1", "event": {"id": str(fixture_id), "_fixture_id": fixture_id, "home_team": "Lyon",
                                          "away_team": "Lens", "bookmakers": []}, "kwargs": {}}


def test_check_reports_off_and_on_sizes(monkeypatch):
    monkeypatch.delenv("SPIX_NEW_MARKETS", raising=False)
    seen = []
    [found] = check.run([fixture()], fake_evaluate(seen), prices={7: ROWS})
    assert seen == [("off", False), ("on", True)]
    assert found["fixture"] == "Ligue1 Lyon v Lens"
    # double chance and first-half goals come in; the only handicap line here is ±0.5, which double chance replaces
    assert found["off"]["markets"] == 5 and found["on"]["markets"] == 6 and "spreads" not in found["on"]["options"]
    assert found["on"]["options"]["double_chance"] == 3 and found["on"]["options"]["h1_goals"] == 2
    assert "double_chance" not in found["off"]["options"]
    assert 0 < found["off"]["packed_bytes"] < found["on"]["packed_bytes"]
    assert found["off"]["card_ms"] >= 0 and found["on"]["card_ms"] >= 0
    assert "SPIX_NEW_MARKETS" not in os.environ  # set for the call only
    text = check.report([found])
    assert "Lyon v Lens" in text and "packed" in text


def test_check_reads_no_env(monkeypatch, tmp_path):
    """The switches are set inline; the tool never loads ``.env``, and a match's own prices win over --prices."""
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: pytest.fail("the check must not read .env"))
    monkeypatch.setenv("SPIX_NEW_MARKETS", "on")
    monkeypatch.setenv("SPIX_RECOMMENDATIONS", "off")
    events = tmp_path / "events"
    events.mkdir()
    own = fixture(8)
    own["event"]["extra_markets"] = ROWS[:6]
    (events / "a.json").write_text(json.dumps(own))
    seen = []
    found = check.run(check.load_events(events), fake_evaluate(seen), prices={8: ROWS})
    assert found[0]["on"]["options"]["double_chance"] == 3 and "h1_goals" not in found[0]["on"]["options"]
    assert seen == [("off", False), ("on", True)]
    assert os.environ["SPIX_NEW_MARKETS"] == "on" and os.environ["SPIX_RECOMMENDATIONS"] == "off"  # put back


def test_frontend_samples_follow_the_catalogue():
    """The spec's sample blocks (7.5.1) list only markets of the wide list, in its order (list of 21 Dec, D158)."""
    import json
    from pathlib import Path

    from Scripts.data_platform import new_markets

    specs = Path(__file__).resolve().parents[2] / "docs" / "superpowers" / "specs"
    for name in ("2026-12-17-new-markets-sample-block.json", "2026-12-17-new-markets-sample-cards.json"):
        names = [m["market"] for m in json.loads((specs / name).read_text())["markets"]]
        assert names and names == [m for m in new_markets.WIDE_ORDER if m in names], name
        assert all(o["market"] == m["market"] for m in json.loads((specs / name).read_text())["markets"]
                   for o in m["options"]), name
