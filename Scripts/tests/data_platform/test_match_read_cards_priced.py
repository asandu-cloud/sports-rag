"""The card builder hands Most likely a Priced like this check (D162, plan 2026-12-26-most-likely-priced-only task 2),
and the website's cards use the priced service's."""
from data_platform.services import match_read_cards
from Scripts.tests.data_platform.test_recommendations import all_markets_results, with_switches


def read(results):
    return {"id": 7, "fixture": {"event_id": "1557465", "league": "EPL", "home_team": "Manchester City",
                                 "away_team": "Nottingham Forest", "kickoff": "2026-11-21T15:00:00+00:00"},
            "stage": "pre_match", "version": 1, "status": "no_bet", "thesis": "No bet.", "selections": [],
            "packages": [], "game_script": {}, "data": {"canonical_results": results}, "provenance": {}}


def test_a_priced_read_asks_the_check_with_the_cards_fixture(monkeypatch):
    monkeypatch.setenv("SPIX_RECOMMENDATIONS", "on")
    seen = []

    def priced_check(fixture):
        seen.append(fixture)
        return lambda option, options: option["market"] != "goals"

    card = match_read_cards.build_match_read_card(read(with_switches(all_markets_results(),
                                                                     SPIX_MOST_LIKELY_PRICED="on")),
                                                  priced_check=priced_check)
    assert seen == [card["fixture"]]
    picks = card["recommendations"]["most_likely"]
    assert picks and "goals" not in [p["market"] for p in picks]
    assert match_read_cards.build_match_read_card(read(with_switches(all_markets_results(), SPIX_MOST_LIKELY_PRICED="on")))[
        "recommendations"]["most_likely_gap"] == "unavailable"  # no check: fails closed


def test_a_read_without_the_switch_never_asks(monkeypatch):
    monkeypatch.setenv("SPIX_RECOMMENDATIONS", "on")

    def priced_check(fixture):
        raise AssertionError("asked")

    plain = match_read_cards.build_match_read_card(read(all_markets_results()))
    assert match_read_cards.build_match_read_card(read(all_markets_results()), priced_check=priced_check) == plain


def test_the_websites_card_uses_the_priced_service(monkeypatch):
    from web_app.routers import match_reads

    monkeypatch.setenv("SPIX_RECOMMENDATIONS", "on")
    monkeypatch.setenv("SPIX_PICK_EVIDENCE", "off")  # the rule needs the check whatever the display shows

    class Service:
        def check_for(self, fixture, *, now):
            return "not_domestic"

    monkeypatch.setattr(match_reads, "_get_priced_pick_evidence", lambda: Service())
    card = match_reads._card_from_read(read(with_switches(all_markets_results(), SPIX_MOST_LIKELY_PRICED="on")))
    assert card["recommendations"]["most_likely"] == []
    assert card["recommendations"]["most_likely_gap"] == "not_domestic"
