# New markets and the fairest picks — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every market in the design's table reaches the read, the options and Explore the match behind
`SPIX_NEW_MARKETS`, double chance takes the ±0.5 handicap's place, and `SPIX_BEST_BETS=fairest` picks from the wider
list, all graded and tracked, in one release with a one-line way back.

**Architecture:** One new module, `Scripts/data_platform/new_markets.py`, holds the catalogue (bet id ↔ market ↔
family), turns raw bookmaker rows into options, and maps an option back to its bet for grading. The odds call keeps
the new bets on the event (`extra_markets`), apart from the `bookmakers` list every existing extractor reads, so the
current picks cannot see them. The read stores those rows in one extra priced-only result (`priced_markets`, no Spix
projection, never recommended). The options, the picks, the shadow record, the picks test, the reel, the dashboard
and the bet tracker all read the same catalogue. With the switch off nothing is fetched, stored or shown differently.

**Tech Stack:** Python 3.13, pytest, SQLite; API-Football's pre-match `/odds` answer (no new requests).

**Spec:** `docs/superpowers/specs/2026-12-17-new-markets-design.md` (D158, approved by the owner 17 Dec). Its section
8 (OddsPapi backfill, Priced like this for the new markets, the model bench) is three separate pieces of work that
change nothing live; each gets its own plan after this one. The backfill uses OddsPapi quota and waits for the owner's
OK.

## Revert point

| What | Value |
|---|---|
| `main` before this work | `a396c95` |
| Live release | `fe89520`, tag `prod-2026-12-17-0100` |
| Switches | `SPIX_BEST_BETS=likeliest`, `SPIX_NEW_MARKETS` not set (off) |
| Fastest way back | `SPIX_BEST_BETS=likeliest` and `SPIX_NEW_MARKETS=off` in the server's `.env`, website restart |
| Code way back | `deploy/rollback.sh prod-2026-12-17-0100`, or `git revert <task's Done commit>` for one task |
| Data | nothing written to `platform.db`; the shadow file gains rows under a new rule name, safe to delete |

## Status

Written 17 Dec. Build started 19 Dec (owner), inline.

## Progress

| Task | What | Status | Commits | Tests and outcome |
|---|---|---|---|---|
| 1 | Catalogue and switch | Done | a88dc6c, done commit | 26 tests; suite 3,871 passed, 5 skipped. 19 markets on 19 bet ids (the table; the plan's "18" was a miscount) |
| 2 | The odds call keeps the new bets | Done | 9c03a10, done commit | 4 tests; suite 3,892 passed, 5 skipped. `bookmakers` and every extractor unchanged with the switch on |
| 3 | The read stores them | Done | a478d30, done commit | 5 tests; suite 3,897 passed, 5 skipped; golden unchanged (54 fixtures) |
| 4 | Options from prices | Done | b7ccc1a, done commit | 9 tests; suite 3,906 passed, 5 skipped. 20 real matches: every market fills 20/20 but cards 5/20 |
| 5 | The card's wide list, double chance, the picks | Done | 2e9933e, done commit | 17 tests; suite 3,923 passed, 5 skipped; golden unchanged (54 fixtures) |
| 6 | Shadow rule and picks test | Done | fcaeceb, done commit | 4 tests; suite 3,927 passed, 5 skipped. No locked or fresh run on the Mac |
| 7 | Reel and dashboard grading | Done | 522a4f1, done commit | 6 tests; suite 3,933 passed, 5 skipped. Dashboard: half, corners and cards picks wait |
| 8 | Bet tracker | Done | 75b383d, done commit | 7 tests; suite 3,940 passed, 5 skipped. Replay: 18 new-market legs agree with the grader |
| 9 | Size and load check, frontend request | Done | 23c704b, done commit | 2 tests; suite 3,942 passed, 5 skipped; golden unchanged. Packed read +4.6 KB, card +2.8 ms (54 matches) |

## Global Constraints

- `SPIX_NEW_MARKETS` default `off`; accepted `off`, `on`. Off: events, reads, cards and picks exactly as 17 Dec.
- The golden check stays "no changes across 54 fixtures" with every switch written inline at its default.
- `platform.db` is read only inside `data_access()` or `read_gate()`; nothing here writes to it.
- No new API-Football or OddsPapi requests.
- A chance needs at least `fair_prices.MIN_BOOKS` (2) bookmakers on every side; half lines only (no stake back),
  as today's options.
- Chances by the power method (`fair_prices.METHOD`), median across bookmakers.
- Draw no bet never appears. The ±0.5 handicap never appears while the wide list is on.
- `recommendations.v1` keeps `version: "recommendations.v1"` (app.js checks it); the wide list adds fields only.
- Public copy: plain words, "statistical models", no tipster words.
- Commits: `Start new-markets task N: …` / `Done new-markets task N: … (<tests>, D158)`; tracker line under D158 in
  each Done commit; ledger `.superpowers/sdd/2026-12-17-new-markets/progress.md`.
- Test and commit in separate calls; the test call ends `&& echo SUITE_OK || echo SUITE_FAILED`.
- After code changes: `GRAPHIFY_BACKEND=none graphify update .`

## The catalogue (decided here; the spec left the names to the builder)

| Market name | Bet id | Family | Sides | Line |
|---|---|---|---|---|
| `cards` | 80 | cards | over, under | yes |
| `home_goals`, `away_goals` | 16, 17 | goals | over, under | yes |
| `h1_goals`, `h2_goals` | 6, 26 | goals | over, under | yes |
| `h1_home_goals`, `h1_away_goals` | 105, 106 | goals | over, under | yes |
| `h2_home_goals`, `h2_away_goals` | 107, 108 | goals | over, under | yes |
| `highest_half` | 11 | goals | first, second, equal | no |
| `home_corners`, `away_corners` | 57, 58 | corners | over, under | yes |
| `corners_spreads` | 56 | corners | home, away | yes (that side's) |
| `h1_moneyline`, `h2_moneyline` | 13, 3 | result | home, draw, away | no |
| `double_chance` | 12 | result | home_draw, home_away, draw_away | no |
| `h1_spreads` | 19 | handicap | home, away | yes (that side's) |
| `h1_btts`, `h2_btts` | 34, 35 | btts | yes, no | no |

Today's markets join the families: `goals` → goals, `corners` → corners, `moneyline` → result, `spreads` →
handicap, `btts` → btts.

Raw values are split by `price_table.parse(bet_name, value)`, so the read and the price table share one parser.
Handicap bets (56, 19) carry API-Football's "Away −1" meaning "Away +1": the away side's line is flipped, as
`odds_provider` already does for bet 4.

Double chance's three selections each cover two results, so one bookmaker's three fair chances sum to 2: the power
method solves `Σ pᵢᵏ = 2` instead of 1 (open point 11.1 settled as the spec says: priced from bet 12).

## Review Focus

1. **A new market leaking into today's picks.** With the switch on, every existing extractor (`extract_*` in
   `core/odds_extraction.py`) and the legacy `rag_cli_v2` see exactly the bookmakers they saw before. Pinned in
   task 2 (`test_existing_extractors_unchanged_with_new_markets_on`).
2. **A read made before the release.** It has no `priced_markets` result and recorded no `SPIX_NEW_MARKETS`; its
   card stays the five markets with ±0.5, whatever the switch says now. Pinned in task 5
   (`test_old_read_keeps_five_markets_and_half_handicap`).
3. **Three picks that cannot all win.** "Over 1.5 first-half goals" with "Under 0.5 goals", or first-half home win
   with "away team to win and under 1.5". Checked on half-time and second-half scorelines, not full-time only.
   Pinned in task 5 (`test_picks_win_together_across_halves`).
4. **One bookmaker's price shown as a chance.** A market or line with a single bookmaker on a side is left out.
   Pinned in task 4 (`test_one_book_is_left_out`).
5. **A tracked first-half leg at half time.** It settles at HT, and a second-half leg never settles on the first
   half's goals. Pinned in task 8 (`test_first_half_leg_settles_at_half_time`).

---

### Task 1: Catalogue and switch

**Files:**
- Create: `Scripts/data_platform/new_markets.py`
- Modify: `Scripts/rag_ingest/core/engine_switches.py` (one entry)
- Test: `Scripts/tests/data_platform/test_new_markets.py`

**Interfaces:**
- Produces:
  - `SWITCH = "SPIX_NEW_MARKETS"`; `engine_switches.SWITCHES["SPIX_NEW_MARKETS"] = ("off", frozenset({"off", "on"}))`
  - `enabled() -> bool` (the switch now) and `recorded(canonical_results) -> bool` (the value the read recorded in
    any result's `context.engine_switches`; False when none).
  - `MARKETS: dict[str, dict]` keyed by market name: `{"bet_id", "family", "sides", "has_line", "kind"}` with `kind`
    in `total`, `three_way`, `two_way`, `handicap`, `double_chance`. `BET_IDS = frozenset` of the table's ids.
  - `FAMILY = {market name → family}` covering the five old markets too; `WIDE_ORDER: tuple` of every market name in
    the card's order (old five first, `double_chance` after `moneyline`).
  - `side_of(bet_id, selection) -> str | None` ("Home/Draw" → `home_draw`, "1st Half" → `first`, "Draw" on bet 11
    → `equal`).
  - `bet_of(option) -> tuple[int, str, float | None]`: the bet id, selection and line as the price table stores them
    (handicap away flipped back).
  - `label(market, side, line, home, away) -> str`: plain words, e.g. "Over 1.5 goals in the first half",
    "Arsenal over 4.5 corners", "Arsenal or draw", "Arsenal or Chelsea", "More goals in the second half",
    "Arsenal −1.5 corners", "Both teams to score in the first half", "Arsenal to win the first half".

- [ ] **Step 1: Write the failing tests:** `test_switch_defaults_off` (snapshot has `SPIX_NEW_MARKETS: "off"`),
  `test_every_bet_id_has_one_market` (14 table rows, 18 names, no 2, 4 or 109), `test_side_of_reads_raw_selections`,
  `test_bet_of_round_trips_price_table_rows` (for one stored row of each bet id: parse → option → `bet_of` gives the
  same id, selection, line), `test_labels_are_plain_words`, `test_recorded_reads_the_switch_the_read_kept`.
- [ ] **Step 2:** `.venv/bin/python -m pytest Scripts/tests/data_platform/test_new_markets.py -q` → fails on import.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** The file's tests pass; then the suite (`.venv/bin/python -m pytest Scripts/tests -q -x
  > <ledger dir>/task-1-suite.log 2>&1 && echo SUITE_OK || echo SUITE_FAILED`).
- [ ] **Step 5:** Done commit, tracker line.

### Task 2: The odds call keeps the new bets

**Files:**
- Modify: `Scripts/rag_ingest/odds_provider.py` (`fetch_events_apifootball`, `enrich_event_odds`)
- Test: `Scripts/tests/test_odds_provider_new_markets.py`

**Interfaces:**
- Consumes: `new_markets.BET_IDS`, `new_markets.enabled()`, `price_table.parse`.
- Produces: `odds_provider.extra_markets(api_bookmakers) -> list[dict]`, rows
  `{"bookmaker", "bet_id", "selection", "line", "price"}` for bets in `BET_IDS` (prices below 1.01 dropped). When the
  switch is on the event gains `"extra_markets": [...]`; off, the key is absent. `_BET_ID_TO_MARKET_KEY` is not
  changed, so `bookmakers` is the same either way.

- [ ] **Step 1: Failing tests:** `test_off_event_is_unchanged` (same dict as before, no key),
  `test_on_event_keeps_new_bets_as_rows` (a recorded `/odds` answer with bets 6, 12, 56 → rows with parsed
  selection and line), `test_existing_extractors_unchanged_with_new_markets_on` (every `extract_*` and
  `rag_cli_v2`'s candidate builder give identical output on the on and off events), `test_enrich_keeps_them_too`.
- [ ] **Steps 2–5:** fail, implement, pass + suite, Done commit.

### Task 3: The read stores them

**Files:**
- Modify: `Scripts/rag_ingest/core/market_service.py` (`evaluate_event`; a new `_priced_markets_result`)
- Test: `Scripts/tests/core/test_priced_markets_result.py`

**Interfaces:**
- Consumes: `event["extra_markets"]`, `new_markets.recorded`.
- Produces: with the switch on and at least one row, `evaluate_event` appends one `MarketResult` after the others
  (outside the statistical-cache check, so its empty projection never clears the cache): `MarketRef(key=
  "priced_markets", group="priced_markets", unit="price")`, `Projection(value=None, unit="price")`, decision
  `UNAVAILABLE` with reason "Priced from the bookmakers only; Spix has no projection for these markets (D158).",
  provenance built as `_evaluate_market` builds it, context `{"engine_switches": snapshot(), "priced_rows": rows}`
  through `_build_result`. Off, or no rows: the list is exactly as before.

- [ ] **Step 1: Failing tests:** `test_off_adds_nothing`, `test_on_adds_one_priced_only_result`,
  `test_priced_result_is_never_selected` (the compiler's selections and packages on an on read equal the off read's),
  `test_card_builds_with_priced_result` (`build_match_read_card` on a read holding it does not fail),
  `test_statistical_cache_not_cleared`.
- [ ] **Step 2–4:** fail, implement, pass + suite. Then the golden check, switches inline at their defaults:
  `.venv/bin/python -m Scripts.ops.golden_snapshots check` → "no changes across 54 fixtures".
- [ ] **Step 5:** Done commit.

### Task 4: Options from prices

**Files:**
- Modify: `Scripts/data_platform/new_markets.py`
- Test: `Scripts/tests/data_platform/test_new_markets_options.py`

**Interfaces:**
- Consumes: rows as task 2 makes them, or `price_table.read(path, fixture_id)` rows (same fields).
- Produces: `options(rows, *, home: str, away: str) -> dict[str, list[dict]]` keyed by market name, each option in
  today's shape `{"market", "side", "line", "label", "chance", "typical_price", "long_shot"}`:
  - one bookmaker's sides of one line devigged together (power; `Σ = 2` for double chance), median across
    bookmakers; a side priced by fewer than `MIN_BOOKS` bookmakers drops the whole line;
  - typical price as `fair_prices.typical_price` computes it (median of each bookmaker's best, to the cent);
  - half lines only; handicap lines keyed by the home side's line, each side with its own;
  - lines ascending, sides in the catalogue's order.
  `rows_from_result(canonical_results) -> list` reads the `priced_markets` result's rows.

- [ ] **Step 1: Failing tests:** `test_total_line_chance_is_power_median` (two books, hand-computed),
  `test_double_chance_sums_to_two`, `test_handicap_sides_take_their_own_line` (bet 56 "Away −1.5" row is away +1.5),
  `test_one_book_is_left_out`, `test_whole_and_quarter_lines_left_out`, `test_three_way_markets_sum_to_one`
  (bets 13, 3, 11).
- [ ] **Steps 2–5.** Also build `options` for 20 fixtures of the scratch price table copy and record in the ledger
  how many options each market gives (a sanity check, not a test).

### Task 5: The card's wide list, double chance, the picks

**Files:**
- Modify: `Scripts/data_platform/recommendations.py`
- Test: `Scripts/tests/data_platform/test_recommendations_wide.py`

**Interfaces:**
- Consumes: `new_markets.recorded`, `new_markets.rows_from_result`, `new_markets.options`, `FAMILY`, `WIDE_ORDER`.
- Produces, only when the read recorded `SPIX_NEW_MARKETS=on`:
  - `options()` returns today's five plus `cards` (from the `priced_markets` rows, bet 80) and every catalogue
    market; `spreads` loses its ±0.5 lines;
  - `block()` lists markets in `WIDE_ORDER`, adds `"options_list": "wide.v1"`, and marks each catalogue market's
    suggestion with `"spix_leans": false` (the page then says "More likely", as for cards, D61); today's five keep
    `"spix_leans": true`;
  - the likeliest rule's Most likely still draws only from today's five markets, with `double_chance` in place of
    ±0.5 (so `SPIX_NEW_MARKETS=on` alone moves a likeliest pick only where it was a ±0.5 handicap);
  - the fairest rule draws from every market; picks come from three different families, all able to win together
    and never the same bet twice, both checked on scorelines per half: `wins(option, h1_home, h1_away, h2_home,
    h2_away)` with each half 0..`MAX_HALF_SCORE` (6); corners and cards never clash with goal markets, and one corners
    pick and one cards pick at most (their family).
  - Read not recorded on: every function returns exactly today's output.

- [ ] **Step 1: Failing tests:** `test_old_read_keeps_five_markets_and_half_handicap`, `test_wide_replaces_half_handicap_with_double_chance`,
  `test_wide_block_keeps_version_and_adds_list`, `test_new_markets_say_more_likely`,
  `test_likeliest_draws_from_five_with_double_chance`, `test_fairest_picks_three_families`,
  `test_picks_win_together_across_halves`, `test_double_chance_and_win_not_paired` (home_draw with home to win is
  fine; home_draw with away to win never), `test_first_half_over_half_and_whole_match_under_half_never_paired`.
- [ ] **Steps 2–4.** Golden check unchanged.
- [ ] **Step 5:** Done commit.

### Task 6: Shadow rule and picks test

**Files:**
- Modify: `Scripts/data_platform/services/shadow_picks.py`, `Scripts/ops/picks_test.py`
- Test: `Scripts/tests/data_platform/test_shadow_picks.py`, `Scripts/tests/test_picks_test.py`

**Interfaces:**
- Produces: shadow `RULES` gains `"fairest-wide"` (fairest over every market the read stored); `"fairest"` keeps
  today's five markets only, so the two differ from the release on. The picks test gains rule `fairest-wide`
  (version "1"); its fresh block builds each match's wide options from the price table's prices before kickoff
  (`new_markets.options` on `price_table.read`) and grades with the price table's results, beside `likeliest` and
  `fairest`.

- [ ] **Step 1: Failing tests:** `test_fairest_wide_recorded_per_read`, `test_fairest_stays_on_five_markets`,
  `test_fresh_block_builds_wide_options_from_prices`, `test_fairest_wide_reported_beside_baselines`.
- [ ] **Steps 2–5.** No locked or fresh run on the Mac: the fresh run is the release check, on the server.

### Task 7: Reel and dashboard grading

**Files:**
- Modify: `Scripts/data_platform/services/home_wins.py` (`grade`, the facts it loads),
  `Scripts/ops/owner_dashboard/sync.py` and `report.py` (`MARKETS` names)
- Test: `Scripts/tests/data_platform/test_home_wins.py`, `Scripts/tests/test_owner_dashboard*.py`

**Interfaces:**
- Consumes: `new_markets.bet_of`, `market_results.grade`.
- Produces: a pick in a catalogue market is graded by `market_results.grade(*bet_of(pick), None, match)` from the
  same facts, loaded with the half-time score and cards in the gated query that loads them today; the answer is
  mapped to the reel's `hit`/`half_hit`/`push`/`half_miss`/`miss`. Today's five markets are graded exactly as now.
  The dashboard names each market in plain words.

- [ ] **Step 1: Failing tests:** `test_first_half_goals_pick_graded_from_half_time`, `test_double_chance_pick_graded`,
  `test_cards_pick_graded_by_bookmakers_count`, `test_old_markets_graded_as_before`.
- [ ] **Steps 2–5.**

### Task 8: Bet tracker

**Files:**
- Modify: `Scripts/data_platform/services/bet_tracker_rules.py` (`MARKETS`, `SIDES`, `supported`, `label`,
  `match_state`, `evaluate`)
- Test: `Scripts/tests/data_platform/test_bet_tracker_rules.py`

**Interfaces:**
- Produces: every catalogue market is `supported`. `match_state` adds the half-time score (`score.halftime`). A
  first-half leg is decided at HT or later; a second-half leg counts goals after half time and settles at full time;
  highest-scoring half settles at full time; double chance and team totals settle like today's result and totals;
  `cards` as today. Early decision only where no later event can change it (an Over already won), as today.

- [ ] **Step 1: Failing tests:** `test_first_half_leg_settles_at_half_time`, `test_second_half_leg_ignores_first_half_goals`,
  `test_double_chance_settles_at_full_time`, `test_team_over_decided_early`, `test_highest_half_waits_for_full_time`,
  `test_replay_agrees_with_grader` (the replay tool on stored matches: tracker and `market_results.grade` agree on
  every new-market leg).
- [ ] **Steps 2–5.**

### Task 9: Size and load check, frontend request

**Files:**
- Create: `Scripts/ops/new_markets_check.py`
- Modify: `docs/superpowers/specs/2026-12-17-new-markets-design.md` (a "Data for the screens" section)
- Test: `Scripts/tests/test_new_markets_check.py`

**Interfaces:**
- Produces: `python -m Scripts.ops.new_markets_check --events <dir>` evaluates stored events with the switch off and
  on (inline, never `.env`) and prints per match: options per market, the read's stored size (zlib, as
  `SPIX_READ_JSON_STORE=zlib` stores it) off and on, and the card build time. No database, no requests.
- The design gains the exact block fields the frontend renders (market names, sides, `options_list`, `spix_leans`,
  plain-word labels) so the frontend can draw mockups with real matches.

- [ ] **Step 1: Failing tests:** `test_check_reports_off_and_on_sizes`, `test_check_reads_no_env`.
- [ ] **Steps 2–4.** Run it on the golden fixtures' events; record size and time in the ledger and progress table.
- [ ] **Step 5:** Done commit; tell the orchestrator the branch is ready, with the frontend request.

## Release (owner's OK at each step, D159)

1. Orchestrator merges backend and frontend (after the owner approves the mockups and screenshots).
2. Release with the owner's OK. Nothing changes live yet: both switches are off on the server.
3. On the server: the picks test's fresh block (`fairest-wide`, `fairest`, `likeliest`), reported to the owner.
4. Owner adds `SPIX_NEW_MARKETS=on` to `/srv/spix/.env`; website restart. A day of reads; board load time measured
   against D148's 3.9 s.
5. Owner adds `SPIX_BEST_BETS=fairest`; website restart.
6. Way back at any point: the revert table at the top.
