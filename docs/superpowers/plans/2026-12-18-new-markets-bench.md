# Model bench for the new markets — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Find out whether a Spix model prices any new market better than the bookmakers: models fitted on
football-data's 2012–2024 results, judged once per version against the bookmakers' own prices on 2026's matches.

**Architecture:** The game-read bench (D77, `Scripts/ops/game_read_bench.py`, `Scripts/data_platform/game_read/`)
already walks models forward day by day on football-data's history and scores them on the result, the handicap and
over 2.5. This plan adds the new markets: a loader that joins 2026's matches to their market chances (price table
plus the OddsPapi backfill, through `new_markets.options`), three model families, and a scorer per market. Nothing
here touches the live site or `platform.db`; football-data's file is opened read-only.

**Tech Stack:** Python 3.13, numpy, scipy, SQLite; the bench's `walkforward.run`, `scores.week_interval`, `report`.

**Spec:** `docs/superpowers/specs/2026-12-17-new-markets-design.md` section 8.3 (D158); bench rules:
`docs/superpowers/specs/2026-11-06-game-read-engine-design.md` (D77).

## Progress

Building the code started 20 Dec (owner: build now, run once the backfill has landed).

| Task | What | Status | Commits | Tests and outcome |
|---|---|---|---|---|
| 1 | 2026's bets with their market chance and result | Done | 0f50f49, done commit | 3 tests; suite 3,988 passed, 5 skipped. 62,050 bets on 913 matches; grades agree on 47,377 of 47,503 (cards 116 differ) |
| 2 | Half shares and dispersion | Done | 917e7c9, done commit | 3 tests; suite 3,991 passed, 5 skipped. First-half shares 0.43–0.46; corners alpha 0.06–0.09; cards alpha 0–0.11 |
| 3 | The models | Done | 187579d, done commit | 4 tests; suite 3,995 passed, 5 skipped. Not scored on 2026 (kept for the one named run) |
| 4 | Scoring and the report | Done | e6edc25, done commit | 4 tests; suite 3,999 passed, 5 skipped. Zero line exact on 62,050 real bets |
| 5 | The run | Done | no start commit (run first, on 546fe2b), done commit | Run 22 Dec 09:02 UTC on 546fe2b: 83,740 bets on 1,476 matches, zero line exact. No model beats the market on any of the 14 markets; report `Research/new-markets-bench-2026-12-22/` |

## Global Constraints

- Fitting uses 2012–2024 only: half-time goals for every match; corners and cards from 2017 (about 67–69% before).
  The market-split model's half shares fit on 2019–2024, where football-data has its own market average.
- Judged on calendar 2026's matches that have a market chance for the bet from at least 2 bookmakers. Jan–May 2026 is
  in the bench's locked block (2025/26) and Aug–Dec in the fresh block (2026/27): the 2026 run happens once per model
  version, named with `--confirm-locked` and committed code, appended to `Research/game-read-bench/locked-runs.jsonl`.
- The pass mark is D77's: a model beats the market on a market when its log loss is at least 0.5% lower and the 95%
  interval from resampling matchdays stays below zero. Reported beside it: Most likely hit rate against the chance
  said, and the return at one unit on bets where the model's chance times the typical price is at least 1.02.
- A model that passes reaches nothing live: putting it on the card is a later design and the owner's decision.
- Cards: football-data counts cards shown; bookmakers' bet 80 counts as each quotes it. Graded with
  `market_results.grade` on football-data's counts converted to the grader's match fields, checked against the price
  table's grades where both exist; cards are reported apart, with that caveat.
- Commits `Start/Done new-markets-bench task N: …`, tracker under D158, ledger
  `.superpowers/sdd/2026-12-18-new-markets-bench/progress.md`.

## Models (each a bench `Model`, one version string each)

| Version | Prices | How |
|---|---|---|
| `market` | every bet | the market's own chance: the zero line; the run stops (exit 2) if it does not score zero |
| `half-split.v1` | goal markets | Dixon–Coles full-time means from the bench's ratings (results only), split by each league's fitted first-half share, home and away apart; independent Poisson per team per half |
| `market-split.v1` | goal markets | tonight's full-time market goal model (M1 from the 1X2, over/under 2.5 and main handicap) split by the same fitted shares: tests whether half and team markets are priced consistently with the main markets |
| `team-counts.v1` | corners and cards markets | each team's corners (cards) for and against, rolling, negative binomial with each league's dispersion fitted on 2017–2024 |

## Review Focus

1. **Looking ahead.** Ratings and rolling rates use only matches before the match scored. Pinned in task 3
   (`test_no_future_match_used`).
2. **The judged set differing between model and market.** Each market's log loss compares model and market on exactly
   the same matches and bets. Pinned in task 4 (`test_same_matches_for_model_and_market`).
3. **Grades from football-data disagreeing with the price table's.** The converter is checked on Oct–Dec 2026, where
   both exist. Pinned in task 1 (`test_grades_agree_with_price_table`).
4. **A rerun of the locked year.** Refused for a version already run. Pinned in task 4
   (`test_locked_year_runs_once_per_version`).
5. **A market with too few judged bets.** Reported with its count and no verdict under 300 bets (`MIN_VALUE_PICKS`).
   Pinned in task 4 (`test_small_market_has_no_verdict`).

---

### Task 1: 2026's bets with their market chance and result

**Files:** Create `Scripts/data_platform/game_read/new_markets_data.py`; test
`Scripts/tests/game_read/test_new_markets_data.py`.

**Interfaces:**
- Consumes: the bench's matches (`history.load_matches`, with `fixture_api_id`), `price_table.read`,
  `Index/oddspapi_history.sqlite3` `prices`, `new_markets.options`, `market_results.grade`.
- Produces: `bets(matches, *, price_table_path, oddspapi_path) -> list[Bet]`, `Bet = (match_id, date, competition,
  market, side, line, chance, typical_price, result)` for every 2026 match with prices; `match_fields(row) -> dict`
  (football-data's scores, half-time scores, corners and cards in the grader's fields).

- [ ] Failing tests: `test_bets_only_where_priced_by_two_books`, `test_grades_agree_with_price_table`,
  `test_half_time_fields_from_football_data`.
- [ ] Fail, implement, pass, suite (`… && echo SUITE_OK || echo SUITE_FAILED`), Done commit.

### Task 2: Half shares and dispersion

**Files:** Create `Scripts/data_platform/game_read/half_shares.py`, output `Scripts/data_platform/game_read/half_shares.json`;
test `Scripts/tests/game_read/test_half_shares.py`.

**Interfaces:**
- Produces: `fit(matches, *, seasons) -> dict` per competition: first-half goal share for home and away goals, and
  the negative binomial dispersion of team corners and team cards; `load() -> dict`. Fitted once on the tuning seasons
  and committed, as `margins.json` is.

- [ ] Failing tests: `test_shares_from_tuning_seasons_only`, `test_dispersion_above_poisson`.
- [ ] Fail, implement, pass, suite, Done commit (the JSON in the same commit).

### Task 3: The models

**Files:** Create `Scripts/data_platform/game_read/models/half_split.py`, `market_split.py`, `team_counts.py`;
test `Scripts/tests/game_read/test_new_market_models.py`.

**Interfaces:**
- Consumes: `walkforward.Model`, `models.dixon_coles.DixonColes`, `market_goals` (M1), `half_shares.load`.
- Produces: each model's `forecast(match) -> dict[(market, side, line), float]` for the bets it prices; `VERSION`.

- [ ] Failing tests: `test_no_future_match_used`, `test_half_split_halves_sum_to_full_time`,
  `test_market_split_matches_market_on_full_time`, `test_team_counts_sides_sum_to_one`.
- [ ] Fail, implement, pass, suite, Done commit.

### Task 4: Scoring and the report

**Files:** Modify `Scripts/ops/game_read_bench.py` (a `new-markets` command); create
`Scripts/data_platform/game_read/new_markets_scores.py`; test `Scripts/tests/game_read/test_new_markets_scores.py`.

**Interfaces:**
- Produces: `python -m Scripts.ops.game_read_bench new-markets --models market,half-split,market-split,team-counts
  --confirm-locked --out Research/new-markets-bench-<date>`. Per market and model: bets judged, log loss against the
  market's with its interval, the verdict, Most likely hit rate against the chance said, value return at one unit;
  an Opportunities section (markets where any model comes closest); the run line in `locked-runs.jsonl`.

- [ ] Failing tests: `test_same_matches_for_model_and_market`, `test_zero_line_scores_zero`,
  `test_locked_year_runs_once_per_version`, `test_small_market_has_no_verdict`.
- [ ] Fail, implement, pass, suite, Done commit.

### Task 5: The run

- [x] After plan 2's backfill has landed (the price table alone gives only Oct–Dec), commit, then run once:
  the command above. Report to the owner in plain words: which markets, if any, a model beats the market on, by how
  much, and on how many bets. Tracker line with the result; nothing changes live.
