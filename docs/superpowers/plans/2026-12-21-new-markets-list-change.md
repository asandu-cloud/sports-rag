# New markets list change (owner, 21 Dec) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** D158's market list becomes the owner's 21 Dec list: 8 markets out, 3 card markets in, everything that reads the
catalogue follows, all behind `SPIX_NEW_MARKETS` (off).

**Architecture:** `Scripts/data_platform/new_markets.py` is the one catalogue; every consumer (the wide list, fairest-wide,
tracker, reel, dashboard, Priced like this, the bench) reads it or keeps a small map beside it. Each task changes one
consumer group and pins it with tests.

**Spec:** `docs/superpowers/specs/2026-12-17-new-markets-design.md` (sections 6 and 7.5.1 are updated in task 6), and the
owner's 21 Dec change as relayed by the orchestrator (tracker D158, 21 Dec).

## Global Constraints

- Out: `h1_home_goals` (105), `h1_away_goals` (106), `h2_home_goals` (107), `h2_away_goals` (108), `highest_half` (11),
  `h1_btts` (34), `h2_btts` (35), `h1_spreads` (19). "Both teams to score in any half" was looked at and dropped: BTTS
  stays full time only.
- In (cards family): `cards_spreads` = bet 81 "Cards Asian Handicap" (3 books, 1,197 of 1,268 matches);
  `home_cards` = bet 82 "Home Team Total Cards", `away_cards` = bet 83 "Away Team Total Cards" (2 books each). Bet 79
  (European handicap, 1 book) stays out.
- The result: 14 new markets. Result: double chance, h1 result, h2 result (with today's result). Goals: home, away, h1,
  h2 (with today's total). Corners: home, away, handicap (with today's total). Cards: total, handicap, home, away. BTTS
  full time and handicap without ±0.5 as today.
- Cards count as D61: a yellow 1, a red 2, at most 3 per player (a second yellow is not counted again). Bets 81–83 are
  graded on that count; task 1 checks it against the bookmakers' own prices and says what it found.
- Bet 81 stores the home side's line, as bets 4 and 56 do ("Away −0.5" means the away side gets +0.5).
- Priced like this history for 81–83 comes from the price table only (from 6 Oct): OddsPapi carried cards from Pinnacle
  alone, and none of these three.
- Golden unchanged with `SPIX_NEW_MARKETS=off` after every task; the suite passes after every task.
- No model version name changes in the bench: no 2026 run has happened for any version, so the set of markets each
  version prices may still change (ruling in the ledger).

## Review Focus

1. A stored read made before the change that holds a removed market: grading and the tracker must still grade it
   (graded by bet id), never crash.
2. Bet 81 on a whole line (0.0, 1.0): a push, as the corners handicap.
3. Team cards when a red card comes late: the tracker must not call an Under decided before full time.
4. A match with bet 82 but no 83 (one book carries one side only): the wide list shows what it has, no empty market.
5. Priced like this for a cards pick before 6 Oct: no OddsPapi rows, so the history says how far back it reaches.

## Progress

| Task | What | Status | Commits | Tests |
|---|---|---|---|---|
| 1 | Catalogue and grading | Done | 63ecced, done commit | 8 new or changed tests; suite 3,997 passed, 5 skipped; golden unchanged |
| 2 | Wide list and fairest-wide | Done | start and done commit | 4 new tests, 3 changed; suite 3,998 passed, 5 skipped; golden unchanged |
| 3 | Tracker, reel and dashboard | Done | 308673f, done commit | 4 new tests, 3 changed; suite 4,002 passed, 5 skipped; golden unchanged |
| 4 | Priced like this and the OddsPapi maps | Done | 51d7c89, done commit | 5 new tests, 2 changed; suite 4,006 passed, 5 skipped; golden unchanged |
| 5 | The bench | Done | e499911, done commit | 2 new tests, 1 changed; suite 4,008 passed, 5 skipped; golden unchanged |
| 6 | The frontend's sample block and the spec | Done | fa9a900, done commit | 1 new test; suite 4,009 passed, 5 skipped; golden unchanged |

---

### Task 1: Catalogue and grading

**Files:** `Scripts/data_platform/new_markets.py`, `Scripts/data_platform/services/market_results.py`,
`Scripts/rag_ingest/odds_provider.py` (its bet map for the new markets); tests in `Scripts/tests/data_platform/test_new_markets*.py`,
`Scripts/tests/test_odds_provider_new_markets.py`, the market_results tests.

- `MARKETS`: drop the 8, add `cards_spreads` (81, family cards, sides home/away, kind handicap), `home_cards` (82) and
  `away_cards` (83) (family cards, over/under, kind total). `WIDE_ORDER`, labels ("Home cards over 2.5", "Cards handicap
  Home −0.5"), and `flip` (`home_cards` ↔ `away_cards`; `cards_spreads` flips side and line as `corners_spreads`).
- `market_results.grade`: bet 81 graded on the card difference like bet 56 on corners (won, lost, push on whole lines,
  unknown without cards). Bets 82/83 already graded; pin them with a test.
- A read made before the change still grades (by bet id); its removed markets are simply not offered again.
- The red-card check: on the price table's graded 82/83 bets, the bookmakers' fair chance against the share that came in
  on Spix's count; write the finding in the tracker.
- Tests: catalogue (14 new markets, 81–83 in, the 8 out), options for 81 with the stored home line, a whole-line push, a
  red card counted 2, grading of a removed bet still works.

### Task 2: Wide list and fairest-wide

**Files:** `Scripts/data_platform/recommendations.py`; `Scripts/tests/data_platform/test_recommendations_wide.py`.

- Drop the first-half handicap/btts mappings and the highest-half branch; the cards family offers total, handicap,
  home and away. Fairest-wide's families follow the catalogue.
- Tests: the wide list's markets and order; a match with 82 but no 83; golden unchanged with the switch off.

### Task 3: Tracker, reel and dashboard

**Files:** `services/bet_tracker_rules.py`, `services/home_wins.py`, `Scripts/ops/owner_dashboard/report.py`,
`Scripts/ops/bet_tracker_replay.py`; their tests.

- Tracker: team cards Over decided as soon as the team's count passes the line, Under only at full time; card handicap at
  full time; the highest-half branch goes (a tracked leg from before still settles at full time by its bet id).
- Reel and dashboard: labels and grades for 81–83; the removed markets keep grading if found in old rows.
- Tests: late red card keeps a team cards Under open; a removed-market leg from before still settles; replay still agrees
  with the reel.

### Task 4: Priced like this and the OddsPapi maps

**Files:** `priced_groups.py`, `services/priced_markets_store.py`, `services/oddspapi_history.py` (its market map),
`Scripts/ops/oddspapi_history_report.py`, `Scripts/ops/priced_markets_check.py`; their tests.

- Home/away cards flip with the view; cards handicap as corners handicap. The OddsPapi map drops the removed bets and
  carries no 81–83 (none in OddsPapi), so their history is the price table's only; the pick's `since` says so.
- Tests: a cards-handicap pick gets groups from the price table; nothing from OddsPapi for 81–83; the map test covers the
  new list.

### Task 5: The bench

**Files:** `game_read/models/half_split.py`, `market_split.py` (via half_split), `team_counts.py`, `new_markets_scores.py`
(report wording); their tests.

- half-split and market-split price total, home, away, h1 and h2 goals, the h1 and h2 results and double chance.
- team-counts adds the cards handicap and team cards (negative binomial per team, as its corners).
- Version names stay v1 (no 2026 run has happened).
- Tests: removed markets return None; team cards over + under = 1; cards handicap home −0.5 + away +0.5 = 1.

### Task 6: The frontend's sample block and the spec

**Files:** `docs/superpowers/specs/2026-12-17-new-markets-sample-block.json` (regenerated), the spec's sections 6 and
7.5.1, the tracker.

- The sample block regenerated from a real match with the new list; spec 6's table and 7.5.1's notes match it.
