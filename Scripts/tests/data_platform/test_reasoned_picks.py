"""Spix's picks chosen by price, with a reason (D181): the best-priced likely bets of a read, two always, a third only
when it is fairly priced, and the parlays' signals behind them."""
import json

import pytest

from data_platform import reasoned_picks as rp
from data_platform import recommendations as rec
from data_platform.services import mixed_parlays as first
from Scripts.tests.data_platform.test_mixed_parlays_v2 import usual
from Scripts.tests.data_platform.test_recommendations import METRICS, with_switches

HOME, AWAY = "Lyon", "Lens"
BOOKS = ("Bet365", "1xBet", "Betano", "Betfair")
CORE = {1: ("moneyline", "h2h"), 5: ("goals", "totals"), 8: ("btts", "btts"), 4: ("spreads", "spreads"),
        45: ("corners", "totals_corners_over_under")}


def offer(bet_id, prices, line=None, pinnacle=None):
    """``[(bookmaker, bet, line, {selection: odds})]`` as the feed has them; ``pinnacle`` None leaves it out."""
    return [(book, bet_id, line, prices) for book in BOOKS] + ([("Pinnacle", bet_id, line, pinnacle)] if pinnacle else [])


RESULT = offer(1, {"Home": 1.80, "Draw": 3.60, "Away": 4.50}, pinnacle={"Home": 1.83, "Draw": 3.75, "Away": 4.70})
GOALS = offer(5, {"Over": 1.90, "Under": 1.90}, 2.5, {"Over": 1.95, "Under": 1.95})
UNDER = offer(5, {"Over": 2.85, "Under": 1.42}, 3.5, {"Over": 2.95, "Under": 1.45})
CORNERS = offer(45, {"Over": 1.80, "Under": 1.95}, 9.5, {"Over": 1.85, "Under": 2.05})
CARDS = offer(80, {"Over": 1.85, "Under": 1.90}, 3.5)
HANDICAP = offer(4, {"Home": 1.40, "Away": 2.90}, 1.5, {"Home": 1.42, "Away": 3.00})  # Home +1.5, Away -1.5


def read(*offers, signals=None, **switches):
    """A stored read with these prices, today's five markets in their results and the others as priced rows."""
    results, rows = {}, []
    for book, bet_id, line, prices in (row for one in offers for row in one):
        for selection, odds in prices.items():
            if bet_id not in CORE:
                rows.append({"bookmaker": book, "bet_id": bet_id, "selection": selection, "line": line, "price": odds})
                continue
            group, key = CORE[bet_id]
            option = {"market_key": key, "bookmaker": book, "odds": odds, "point": line}
            if bet_id == 4:
                option.update(team=HOME if selection == "Home" else AWAY, point=line if selection == "Home" else -line)
            else:
                option["side"] = selection.lower()
            results.setdefault(group, []).append(option)
    fixture = {"home_team": HOME, "away_team": AWAY}
    made = [{"market": {"group": group, "key": CORE_KEY[group]}, "fixture": fixture, "projection": {}, "decision": {},
             "context": {"decision_audit": {"input_options": options}}} for group, options in results.items()]
    context = {"priced_rows": rows, **({"pick_signals": json.loads(json.dumps(signals))} if signals else {})}
    made.append({"market": {"group": "priced_markets", "key": "priced_markets"}, "fixture": fixture, "projection": {},
                 "decision": {}, "context": context})
    return with_switches(made, **{"SPIX_NEW_MARKETS": "on", "SPIX_BEST_BETS": "reasoned", **switches})


CORE_KEY = {group: key for group, key in CORE.values()}


def told(strictness=None, **changes):
    return {"signals": usual(**changes), "strictness": strictness, "referee": "M. Oliver", "referee_key": "m-oliver-1",
            "referee_average": 5.3, "league_cards": 4.1, "referee_matches": 31}


def block(results, **kw):
    return rec.block(results, selections=[], metrics=METRICS, prices_as_of=None, **kw)


def names(found):
    return [(p["market"], p["side"], p["line"]) for p in found["most_likely"]]


def test_the_best_priced_bets_come_first_whatever_their_chance():
    found = block(read(RESULT, GOALS, UNDER, CORNERS))
    picks = rp.candidates(read(RESULT, GOALS, UNDER, CORNERS), rec.options(read(RESULT, GOALS, UNDER, CORNERS)))
    values = [p["value"] for p in picks]
    assert values == sorted(values, reverse=True) and all(p["chance_moved"] >= 0.5 for p in picks)
    assert names(found)[0] == (picks[0]["option"]["market"], picks[0]["option"]["side"], picks[0]["option"]["line"])
    assert 2 <= len(found["most_likely"]) <= 3


def test_the_market_chance_is_the_middle_of_pinnacle_and_the_others():
    results = read(RESULT, GOALS, UNDER)
    under = next(p for p in rp.candidates(results, rec.options(results)) if p["option"]["line"] == 3.5)
    chances = first.market_chances([first.Quote(0, book, 5, s, 3.5, o) for book, _, _, ps in UNDER for s, o in ps.items()], (5,), least=2)
    assert under["chance_moved"] == pytest.approx(chances[5, 3.5, "Under"]["chance"])


def test_two_always_and_a_third_only_from_two_percent_below():
    poor = offer(45, {"Over": 1.70, "Under": 1.95}, 9.5, {"Over": 1.86, "Under": 2.04})  # 0.52 x 1.70: 11% below
    assert len(block(read(RESULT, UNDER, poor))["most_likely"]) == 2
    assert names(block(read(UNDER, poor, RESULT[:0])))[1][0] == "corners"  # only two: the poor one stays
    fair = offer(45, {"Over": 1.88, "Under": 1.92}, 9.5, {"Over": 1.78, "Under": 2.15})
    assert ("corners", "over", 9.5) in names(block(read(RESULT, UNDER, fair)))


def test_odds_outside_the_range_are_not_candidates():
    long = offer(45, {"Over": 1.95, "Under": 1.75}, 9.5, {"Over": 1.90, "Under": 2.0})
    short = offer(5, {"Over": 4.0, "Under": 1.25}, 4.5, {"Over": 4.2, "Under": 1.27})
    results = read(long, short)
    assert {(p["option"]["side"], p["option"]["line"]) for p in rp.candidates(results, rec.options(results))} <= {("under", 9.5)}


def test_a_bet_pinnacle_does_not_price_is_left_out_but_total_cards():
    btts = offer(8, {"Yes": 1.60, "No": 2.40})
    results = read(RESULT, UNDER, btts, CARDS)
    markets = {p["option"]["market"] for p in rp.candidates(results, rec.options(results))}
    assert "btts" not in markets and "cards" in markets


def test_the_value_is_at_the_odds_of_the_bookmakers_but_pinnacle():
    """Pinnacle pays more than most: its own odds in the typical price would make a bet look fairer than members find it."""
    results = read(offer(5, {"Over": 2.80, "Under": 1.40}, 3.5, {"Over": 2.75, "Under": 1.52})[-2:]
                   + offer(5, {"Over": 2.80, "Under": 1.40}, 3.5)[:1])
    under = next(p for p in rp.candidates(results, rec.options(results)) if p["option"]["side"] == "under")
    assert under["value"] == pytest.approx(under["chance_moved"] * 1.40)
    cards = read(RESULT, offer(80, {"Over": 1.60, "Under": 2.30}, 3.5, {"Over": 1.90, "Under": 2.00})[-2:]
                 + offer(80, {"Over": 1.50, "Under": 2.30}, 3.5)[:1])
    over = next(p for p in rp.candidates(cards, rec.options(cards)) if p["option"]["market"] == "cards")
    assert over["value"] == pytest.approx(over["chance_moved"] * 1.55)


def test_double_chance_takes_pinnacles_result():
    double = offer(12, {"Home/Draw": 1.30, "Home/Away": 1.35, "Draw/Away": 2.05})
    results = read(RESULT, double)
    assert ("double_chance", "home_draw") in {(p["option"]["market"], p["option"]["side"])
                                              for p in rp.candidates(results, rec.options(results))}


def test_a_handicaps_sign_is_the_sides_own():
    """The feed's "Home +1.5" is the option home +1.5; its moved chance falls when the home side's goals fall."""
    results = read(RESULT, GOALS, HANDICAP, signals=told(home_finishing_15=3.0))
    home = next(p for p in rp.candidates(results, rec.options(results)) if p["option"]["market"] == "spreads")
    assert (home["option"]["side"], home["option"]["line"]) == ("home", 1.5)
    still = next(p for p in rp.candidates(read(RESULT, GOALS, HANDICAP), rec.options(results)) if p["option"]["market"] == "spreads")
    assert home["chance_moved"] < still["chance_moved"] and still["chance_moved"] > 0.6


def test_the_signals_move_the_goals_bets_and_give_the_reason():
    signals = told(home_finishing_15=3.0, away_finishing_15=3.0)  # both score more than their shots are worth
    found = block(read(RESULT, GOALS, UNDER, signals=signals))
    under = next(p for p in found["most_likely"] if p["market"] == "goals")
    assert under["side"] == "under"
    assert under["reason"]["kind"] == "finishing" and under["reason"]["raises"] == "fewer_goals"
    assert under["reason"]["matches"] in (5, 15) and isinstance(under["reason"]["goals"], int)
    assert under["chance"] == next(o["chance"] for o in rec.options(read(GOALS, UNDER))["goals"]
                                  if (o["side"], o["line"]) == ("under", under["line"]))  # the card's, as in Explore


def test_a_reason_stands_alone():
    """Today's sentence ("Spix expects about 3.3 goals") could argue against an Under picked for its price."""
    assert all(p["why"] is None for p in block(read(RESULT, GOALS, UNDER, CORNERS))["most_likely"])
    assert any(p["why"] for p in block(read(RESULT, GOALS, UNDER, SPIX_BEST_BETS="likeliest"))["most_likely"])


def test_without_signals_the_reason_is_the_price():
    for pick in block(read(RESULT, GOALS, UNDER))["most_likely"]:
        assert pick["reason"] == {"kind": "price", "also": None}


def test_a_corners_bet_never_takes_a_goals_reason():
    found = block(read(RESULT, UNDER, offer(45, {"Over": 1.88, "Under": 1.92}, 9.5, {"Over": 1.78, "Under": 2.15}),
                       signals=told(home_finishing_15=3.0)))
    assert next(p for p in found["most_likely"] if p["market"] == "corners")["reason"]["kind"] == "price"


def test_only_a_clearly_strict_referee_moves_the_cards():
    def cards(signals, side="over"):
        results = read(RESULT, CARDS, signals=signals)
        return next((p for p in rp.candidates(results, rec.options(results))
                     if p["option"]["market"] == "cards" and p["option"]["side"] == side), None)
    market = cards(None)["chance_moved"]
    assert cards(told(0.25))["chance_moved"] == market and cards(told(0.25))["reason"]()["kind"] == "price"
    strict = cards(told(0.40))
    assert strict["chance_moved"] > market + 0.05
    assert strict["reason"]() == {"kind": "strict_referee", "referee": "M. Oliver", "referee_key": "m-oliver-1", "average": 5.3,
                                "league_average": 4.1, "matches": 31, "also": None}
    assert cards(told(0.40), "under") is None  # 0.49 at the market, less with a strict referee


def test_pinnacles_cards_count_when_the_referee_is_not_clearly_strict():
    """As replayed: the middle of Pinnacle and the others; a strict referee moves the others' average, as in the parlays."""
    both = offer(80, {"Over": 1.85, "Under": 1.90}, 3.5, {"Over": 1.70, "Under": 2.20})

    def over(offers, signals=None):
        results = read(RESULT, offers, signals=signals)
        return next(p["chance_moved"] for p in rp.candidates(results, rec.options(results)) if p["option"]["side"] == "over")
    assert over(both) > over(CARDS) + 0.01
    assert over(both, told(0.40)) == pytest.approx(over(CARDS, told(0.40)))


def test_the_picks_need_priced_like_this_when_the_read_says_so():
    results = read(RESULT, GOALS, UNDER, CORNERS, SPIX_MOST_LIKELY_PRICED="on")
    first_ = names(block(results, keep=lambda o, every: True))[0]
    kept = block(results, keep=lambda o, every: (o["market"], o["side"], o["line"]) != first_)
    assert first_ not in names(kept) and kept["most_likely"]
    assert block(results, keep=lambda o, every: False)["most_likely_gap"] == "no_priced_rows"
    assert block(results, keep="not_domestic")["most_likely_gap"] == "not_domestic"
    assert block(results)["most_likely_gap"] == "unavailable"


def test_no_candidate_says_so():
    bare = [offer(1, {"Home": 1.80, "Draw": 3.60, "Away": 4.50}), offer(5, {"Over": 2.85, "Under": 1.42}, 3.5)]
    found = block(read(*bare))
    assert found["most_likely"] == [] and found["most_likely_gap"] == "no_candidate"
    assert block(read(*bare, SPIX_MOST_LIKELY_PRICED="on"), keep=lambda o, e: True)["most_likely_gap"] == "no_candidate"
    long = offer(5, {"Over": 1.95, "Under": 1.93}, 2.5, {"Over": 1.97, "Under": 1.96})  # priced, and above 1.90
    assert block(read(long))["most_likely_gap"] == "no_candidate"
    assert "most_likely_gap" not in block(read())  # nothing priced at all: today's message


def test_explore_marks_the_picks():
    found = block(read(RESULT, GOALS, UNDER, CORNERS))
    marks = {m["market"]: m["suggestion"] for m in found["markets"]}
    for pick in found["most_likely"]:
        assert {k: pick[k] for k in ("side", "line", "chance")} == {k: marks[pick["market"]][k] for k in ("side", "line", "chance")}


def test_todays_rule_gives_no_reason_and_does_not_move():
    signals = told(home_finishing_15=3.0)
    likeliest = block(read(RESULT, GOALS, UNDER, CORNERS, SPIX_BEST_BETS="likeliest"))
    assert likeliest == block(read(RESULT, GOALS, UNDER, CORNERS, signals=signals, SPIX_BEST_BETS="likeliest"))
    assert all("reason" not in p for p in likeliest["most_likely"])


def test_damaged_signals_count_as_none():
    results = read(RESULT, GOALS, UNDER, signals={"signals": {"home": {}}, "strictness": "x"})
    assert [p["reason"]["kind"] for p in block(results)["most_likely"]] == ["price"] * len(block(results)["most_likely"])


def test_damaged_parts_never_cost_the_card():
    signals = told(home_finishing_15=3.0)
    signals["signals"]["home"]["facts"] = {**signals["signals"]["home"]["facts"], "finishing": {}}
    assert [p["reason"]["kind"] for p in block(read(RESULT, GOALS, UNDER, signals=signals))["most_likely"]].count("price") == 2
    words = told()
    words["signals"]["home"]["values"]["scoreless"] = "three"
    assert block(read(RESULT, GOALS, UNDER, signals=words))["most_likely"]
    results = read(RESULT, GOALS, UNDER, CARDS)
    results[-1]["context"]["priced_rows"].append({"bookmaker": "Betano", "bet_id": 80, "selection": "Over", "line": 4.5, "price": None})
    assert block(results)["most_likely"]


# The hidden record ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("live", ["likeliest", "reasoned"])
def test_a_read_gives_both_rules_whichever_is_live(live):
    signals = told(home_finishing_15=3.0)
    keep = lambda o, every: o["market"] != "corners"  # noqa: E731
    made = lambda rule: read(RESULT, GOALS, UNDER, CORNERS, signals=signals, SPIX_BEST_BETS=rule, SPIX_MOST_LIKELY_PRICED="on")  # noqa: E731
    shown = {name: [{k: v for k, v in p.items() if k != "why"} for p in block(made(rule), keep=keep)["most_likely"]]
             for name, rule in (("likeliest-priced", "likeliest"), ("reasoned", "reasoned"))}
    assert rec.both_rules(made(live), keep) == shown and all(shown.values()) and shown["reasoned"] != shown["likeliest-priced"]
    assert rec.both_rules(made(live), "not_domestic") == {"likeliest-priced": [], "reasoned": []}


def test_a_read_without_signals_is_left_out_of_the_hidden_record():
    assert rec.both_rules(read(RESULT, GOALS, SPIX_BEST_BETS="likeliest"), None) is None
