"""The bet tracker's website routes (tracker D143): signed-in members save the slip's legs as a tracked bet, behind
``SPIX_BET_TRACKER``. The stored schedule is stood in for; nothing reads platform.db."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from web_app.routers import bets

FREE = {"id": 7, "tier": "free", "status": "active"}
PAID = {"id": 8, "tier": "pro", "status": "active"}
FIXTURES = {"1557493": {"league": "EPL", "home_team": "Liverpool", "away_team": "Sunderland",
                        "kickoff": "2099-12-02T19:30:00+00:00", "status": "NS"},
            "1557000": {"league": "EPL", "home_team": "Spurs", "away_team": "Fulham",
                        "kickoff": "2026-11-01T15:00:00+00:00", "status": "FT"}}


@pytest.fixture()
def site(tmp_path, monkeypatch):
    monkeypatch.setenv("SPIX_BET_TRACKER", "on")
    monkeypatch.setenv("SPIX_BET_TRACKER_DB", str(tmp_path / "bt.db"))
    looked = []

    def lookup(event_ids):
        looked.append(list(event_ids))
        return {event_id: dict(FIXTURES[event_id]) for event_id in event_ids if event_id in FIXTURES}

    monkeypatch.setattr(bets, "lookup_fixtures", lookup)
    app = FastAPI()
    app.include_router(bets.router)
    who = {"user": FREE}
    app.dependency_overrides[bets.get_current_user] = lambda: who["user"]
    client = TestClient(app)
    client.who, client.looked = who, looked
    return client


def slip(*legs, name="Tonight"):
    return {"name": name, "legs": list(legs) or [
        {"event_id": "1557493", "market": "cards", "side": "over", "line": 3.5},
        {"event_id": "1557493", "market": "btts", "side": "yes", "line": None}]}


def test_off_means_not_found(site, monkeypatch):
    monkeypatch.setenv("SPIX_BET_TRACKER", "")
    assert site.get("/api/bets").status_code == 404
    assert site.post("/api/bets", json=slip()).status_code == 404


def test_visitors_are_asked_to_sign_in(site):
    site.who["user"] = None
    response = site.post("/api/bets", json=slip())
    assert response.status_code == 401 and response.json()["detail"]["kind"] == "sign_in"


def test_a_slip_becomes_a_tracked_bet(site):
    response = site.post("/api/bets", json=slip())
    assert response.status_code == 201
    bet = response.json()
    assert bet["version"] == "bet-tracker.v1" and bet["name"] == "Tonight" and bet["status"] == "tracking"
    assert [leg["label"] for leg in bet["legs"]] == ["Cards over 3.5", "Both teams to score: yes"]
    assert bet["legs"][0]["home_team"] == "Liverpool" and bet["legs"][0]["kickoff"] == "2099-12-02T19:30:00+00:00"
    assert bet["updates"] == []
    assert site.get(f"/api/bets/{bet['id']}").json()["id"] == bet["id"]
    assert [b["id"] for b in site.get("/api/bets?status=tracking").json()["bets"]] == [bet["id"]]


def test_legs_spix_cannot_follow_are_refused(site):
    for leg, reason in (({"event_id": "1557493", "market": "correct_score", "side": "2-1"}, "unsupported_leg"),
                        ({"event_id": "1557493", "market": "goals", "side": "over", "line": 2.3}, "unsupported_leg"),
                        ({"event_id": "1557000", "market": "goals", "side": "over", "line": 2.5}, "match_finished"),
                        ({"event_id": "424242", "market": "goals", "side": "over", "line": 2.5}, "unknown_match"),
                        ({"event_id": "abc", "market": "goals", "side": "over", "line": 2.5}, None)):
        response = site.post("/api/bets", json=slip(leg))
        assert response.status_code == 422, leg
        if reason:
            assert response.json()["detail"]["kind"] == reason
    duplicate = {"event_id": "1557493", "market": "goals", "side": "over", "line": 2.5}
    assert site.post("/api/bets", json=slip(duplicate, duplicate)).json()["detail"]["kind"] == "duplicate_leg"
    assert site.post("/api/bets", json={"legs": []}).status_code == 422


def test_while_the_refresh_writes_the_slips_own_details_are_used(site, monkeypatch):
    monkeypatch.setattr(bets, "lookup_fixtures", lambda ids: None)  # the gate is held
    leg = {"event_id": "424242", "market": "goals", "side": "over", "line": 2.5, "home_team": "Spurs",
           "away_team": "Fulham", "kickoff": "2099-12-06T15:00:00Z", "league": "EPL"}
    bet = site.post("/api/bets", json=slip(leg)).json()
    assert bet["legs"][0]["home_team"] == "Spurs" and bet["legs"][0]["label"] == "Goals over 2.5"
    no_kickoff = {"event_id": "424243", "market": "goals", "side": "over", "line": 2.5}
    assert site.post("/api/bets", json=slip(no_kickoff)).json()["detail"]["kind"] == "unknown_match"


def test_free_accounts_track_one_bet_at_a_time(site):
    first = site.post("/api/bets", json=slip()).json()
    response = site.post("/api/bets", json=slip())
    assert response.status_code == 403 and response.json()["detail"]["kind"] == "limit"
    assert site.delete(f"/api/bets/{first['id']}").json()["deleted"] is True
    assert site.post("/api/bets", json=slip()).status_code == 201
    site.who["user"] = PAID
    for _ in range(3):
        assert site.post("/api/bets", json=slip()).status_code == 201


def test_bets_belong_to_their_account(site):
    bet = site.post("/api/bets", json=slip()).json()
    site.who["user"] = PAID
    assert site.get(f"/api/bets/{bet['id']}").status_code == 404
    assert site.patch(f"/api/bets/{bet['id']}", json={"muted": True}).status_code == 404
    assert site.delete(f"/api/bets/{bet['id']}").status_code == 404
    assert site.get("/api/bets").json()["bets"] == []


def test_rename_and_mute(site):
    bet = site.post("/api/bets", json=slip()).json()
    changed = site.patch(f"/api/bets/{bet['id']}", json={"name": "Cards night", "muted": True}).json()
    assert changed["name"] == "Cards night" and changed["muted"] is True


def test_settings(site):
    assert site.get("/api/bets/settings").json() == {"mode": "decisions", "quiet_from": None, "quiet_to": None,
                                                     "paused_until": None, "delivery": True}
    assert site.put("/api/bets/settings", json={"mode": "every", "quiet_from": "23:00",
                                                "quiet_to": "08:00"}).json()["mode"] == "every"
    assert site.put("/api/bets/settings", json={"mode": "loud"}).status_code == 422
    assert site.put("/api/bets/settings", json={"quiet_from": "25:00"}).status_code == 422


def test_the_bet_page_lists_its_updates(site):
    from data_platform.services.bet_tracker_store import Store

    bet = site.post("/api/bets", json=slip()).json()
    store = Store()
    store.queue("7", bet["id"], "won", "✓ Leg won · Liverpool v Sunderland", key="a")
    store.queue("7", bet["id"], "live", "live text", key="b", live=True)
    store.close()
    updates = site.get(f"/api/bets/{bet['id']}").json()["updates"]
    assert [(u["kind"], u["text"]) for u in updates] == [("won", "✓ Leg won · Liverpool v Sunderland")]
    assert updates[0]["at"]


def test_stopping_a_bet_before_any_kickoff_removes_it(site):
    """The slip's switch turns tracking on and off before the bet is placed (frontend, owner's option B, 2 Dec)."""
    bet = site.post("/api/bets", json=slip()).json()
    response = site.delete(f"/api/bets/{bet['id']}")
    assert response.json() == {"id": bet["id"], "deleted": True}
    assert site.get(f"/api/bets/{bet['id']}").status_code == 404 and site.get("/api/bets").json()["bets"] == []


def test_stopping_a_bet_after_kickoff_keeps_it_as_stopped(site):
    from data_platform.services.bet_tracker_store import Store

    bet = site.post("/api/bets", json=slip()).json()
    store = Store()
    store.update_leg(bet["legs"][0]["id"], state="live", match_status="1H", minute=3)
    store.close()
    assert site.delete(f"/api/bets/{bet['id']}").json()["status"] == "stopped"


def test_new_markets_are_refused_until_the_switch_is_on(site, monkeypatch):
    """D158 (owner, 23 Dec): a new market can be tracked only once Spix offers it; a retired one never again."""
    team_cards = {"event_id": "1557493", "market": "home_cards", "side": "over", "line": 1.5}
    retired = {"event_id": "1557493", "market": "h1_btts", "side": "yes", "line": None}
    for leg in (team_cards, retired):
        response = site.post("/api/bets", json=slip(leg))
        assert response.status_code == 422, leg
        assert response.json()["detail"]["kind"] == "market_not_offered"
        assert response.json()["detail"]["message"] == "Spix doesn't offer this market."
    monkeypatch.setenv("SPIX_NEW_MARKETS", "on")
    response = site.post("/api/bets", json=slip(team_cards))
    assert response.status_code == 201 and response.json()["legs"][0]["label"] == "Liverpool over 1.5 cards"
    assert site.post("/api/bets", json=slip(retired)).json()["detail"]["kind"] == "market_not_offered"
