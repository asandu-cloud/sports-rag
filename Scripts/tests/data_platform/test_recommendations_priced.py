"""Most likely only with Priced like this (D162, plan 2026-12-26-most-likely-priced-only task 1): on a read that
recorded ``SPIX_MOST_LIKELY_PRICED=on``, a likely bet stays only when the check says Priced like this can back it, the
next likeliest fills its place, and an empty list says why. A read without the switch is served as today."""
from data_platform import recommendations as rec
from Scripts.tests.data_platform.test_recommendations import METRICS, all_markets_results, mk, with_switches
from Scripts.tests.data_platform.test_recommendations_wide import plain, wide_read


def block(results, **kw):
    return rec.block(results, selections=[], metrics=METRICS, prices_as_of=None, **kw)


def without(*markets):
    """A check that backs every bet except those in ``markets``, recording what it was asked."""
    asked = []

    def keep(option, options):
        asked.append(option["market"])
        assert options and all("chance" in o for o in options)  # every option of the card, for the check's means
        return option["market"] not in markets
    keep.asked = asked
    return keep


def test_the_switch_is_recorded_and_off_by_default():
    assert rec.PRICED_SWITCH == "SPIX_MOST_LIKELY_PRICED"
    assert rec.priced(all_markets_results()) is False  # a read from before the switch
    assert rec.priced(with_switches(all_markets_results(), SPIX_MOST_LIKELY_PRICED="on")) is True
    assert rec.priced(with_switches(all_markets_results(), SPIX_MOST_LIKELY_PRICED="maybe")) is False


def test_a_read_without_the_switch_ignores_the_check():
    today = block(wide_read())
    checked = block(wide_read(), keep=without("double_chance", "goals", "btts"))
    assert checked == today and "most_likely_gap" not in checked


def test_a_bet_without_rows_gives_way_to_the_next_likeliest():
    today = plain(block(wide_read())["most_likely"])
    first = today[0]["market"]
    keep = without(first)
    picked = block(wide_read(SPIX_MOST_LIKELY_PRICED="on"), keep=keep)
    names = [p["market"] for p in picked["most_likely"]]
    assert first not in names and len(names) == 3
    assert names[:2] == [p["market"] for p in today[1:]]  # the others move up, a new one joins
    assert "most_likely_gap" not in picked
    assert all(p["why"] is not None or p["market"] in ("h1_goals", "h2_goals", "cards") for p in picked["most_likely"])


def test_the_check_is_asked_only_about_bets_that_fit():
    keep = without()
    block(wide_read(SPIX_MOST_LIKELY_PRICED="on"), keep=keep)
    assert len(keep.asked) == 3  # the three picks, nothing below them


def test_an_empty_list_says_why():
    read = wide_read(SPIX_MOST_LIKELY_PRICED="on")
    assert block(read, keep="not_domestic")["most_likely"] == []
    assert block(read, keep="not_domestic")["most_likely_gap"] == "not_domestic"
    assert block(read)["most_likely_gap"] == "unavailable"  # no check given: fail closed
    nothing = block(read, keep=without(*rec.MARKETS, "double_chance", "h1_goals", "home_corners", "cards"))
    assert nothing["most_likely"] == [] and nothing["most_likely_gap"] == "no_priced_rows"


def test_the_markets_and_value_do_not_move():
    today, checked = block(wide_read()), block(wide_read(SPIX_MOST_LIKELY_PRICED="on"), keep="not_domestic")
    assert checked["markets"] == today["markets"] and checked["value"] == today["value"]


def test_the_narrow_list_and_the_fairest_rule_take_the_check_too():
    narrow = with_switches(all_markets_results(), SPIX_MOST_LIKELY_PRICED="on")
    first = block(with_switches(all_markets_results()))["most_likely"][0]["market"]
    assert first not in [p["market"] for p in block(narrow, keep=without(first))["most_likely"]]
    fairest = wide_read(SPIX_BEST_BETS="fairest", SPIX_MOST_LIKELY_PRICED="on")
    top = block(wide_read(SPIX_BEST_BETS="fairest"))["most_likely"][0]["market"]
    assert top not in [p["market"] for p in block(fairest, keep=without(top))["most_likely"]]


def test_most_likely_and_best_bets_skip_what_keep_refuses():
    a, b, c = mk("goals", "over", 1.5, 0.8, 1.3), mk("btts", "yes", None, 0.7, 1.4), mk("corners", "over", 8.5, 0.6, 1.6)
    assert rec.most_likely([a, b, c], keep=lambda o: o is not a) == [b, c]
    assert rec.most_likely([a, b, c]) == [a, b, c]
