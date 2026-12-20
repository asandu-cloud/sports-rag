# Priced like this for the new markets — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Most likely pick in any new market gets its Priced like this groups (the home team's, the away team's
and the league's past matches where the same bet was priced like tonight), behind `SPIX_PICK_EVIDENCE=priced`, as
today's five markets do.

**Architecture:** Today's groups price a past goal bet from the match's goal means and a corners bet from its corners
lines (`priced_history`). The new markets have no such model, so each past match's chance comes from the real prices
of that exact bet: phase 0's price table (from 6 Oct 2026) and the OddsPapi backfill (from 1 Jan 2026, plan 2).
A new file, `Index/priced_markets.sqlite3`, holds one row per past match and bet with its chance and graded result.
`priced_groups` reads it for a pick in a new market; the five markets keep today's path unchanged.

**Tech Stack:** Python 3.13, SQLite, pytest.

**Spec:** `docs/superpowers/specs/2026-12-17-new-markets-design.md` section 8.2 (D158); Priced like this:
`docs/superpowers/specs/2026-12-16-spix-picks-design.md` section 5 (D156).

## Progress

| Task | What | Status | Commits | Tests |
|---|---|---|---|---|
| 1 | A bet seen from the other side | Done | e8fdd52, done commit | 22 tests; suite 3,965 passed, 5 skipped |
| 2 | The past-chances file | Done | c3cc0eb, done commit | 6 tests; suite 3,971 passed, 5 skipped. Scratch build: 1,487 matches, 108,362 rows, since 13 Jan 2026 |
| 3 | Groups for a new-market pick | Done | 5e1abea, done commit | 6 tests; suite 3,977 passed, 5 skipped; golden unchanged |
| 4 | Refresh step and check | Done | 3b85b9b, done commit | 3 tests; suite 3,980 passed, 5 skipped; golden unchanged |

## Global Constraints

- Shown only behind `SPIX_PICK_EVIDENCE=priced`; live stays `on` and unchanged. `pick-evidence.v2` keeps its version
  and shape; a new-market pick adds groups, nothing else changes for the five markets.
- Group sizes and minimums as today: team 12 (at least 8; corners family at least 6), league 40 (at least 20),
  `ALPHA = 0.20`, log-odds distance, ties to the newer match.
- History window: everything since 1 Jan 2026 (about a year; OddsPapi keeps nothing earlier). `evidence.since`
  records the real start, never "two seasons".
- A past chance needs at least 2 bookmakers (`new_markets.options` already drops the rest). A void result is left out
  of a group.
- `platform.db` read only inside `data_access()`; the store is its own file, built whole and swapped in.
- Depends on plan 1 tasks 1 and 4 (`new_markets` catalogue and `options`). Works on the price table alone before
  plan 2's file exists, with fewer matches.
- Commits `Start/Done priced-markets task N: …`, tracker under D158, ledger
  `.superpowers/sdd/2026-12-18-priced-like-this-new-markets/progress.md`.

## Review Focus

1. **The team's side.** Tonight "Arsenal over 1.5 goals" is `home_goals`; in Arsenal's away matches the same bet is
   `away_goals`. Each team group reads the bet from the team's own side. Pinned in task 1
   (`test_team_bet_read_from_its_own_side`).
2. **Double chance and the handicap from the other side.** `home_draw` tonight is `draw_away` in a match the team
   played away; a corners handicap keeps its line, side swapped. Pinned in task 1 (`test_flip_double_chance_and_handicap`).
3. **A bet not priced in a past match.** Left out of the group, never priced from another line. Pinned in task 3
   (`test_unpriced_past_match_left_out`).
4. **Too few matches in the first months.** A group under its minimum is dropped; a pick with fewer than two groups
   gets none, as today. Pinned in task 3 (`test_pick_needs_two_groups`).
5. **The five markets.** Their groups are byte-for-byte today's. Pinned in task 3 (`test_five_markets_unchanged`).

---

### Task 1: A bet seen from the other side

**Files:** Modify `Scripts/data_platform/new_markets.py`; test `Scripts/tests/data_platform/test_new_markets_flip.py`.

**Interfaces:**
- Produces: `flip(option) -> dict`: the same bet with home and away swapped (`home_goals` ↔ `away_goals`,
  `h1_home_goals` ↔ `h1_away_goals`, `home_corners` ↔ `away_corners`, sides `home` ↔ `away`, `home_draw` ↔
  `draw_away`, `home_away` stays); totals of both teams, `highest_half`, `btts` and `cards` unchanged.
  `from_view(option, view) -> dict`: the option as seen by the home team (`view="home"`, unchanged) or flipped.

- [ ] Failing tests: `test_team_bet_read_from_its_own_side`, `test_flip_double_chance_and_handicap`,
  `test_flip_twice_is_the_same_bet`, `test_shared_markets_do_not_flip`.
- [ ] Fail, implement, pass, suite (`… && echo SUITE_OK || echo SUITE_FAILED`), Done commit.

### Task 2: The past-chances file

**Files:** Create `Scripts/data_platform/services/priced_markets_store.py`; test
`Scripts/tests/data_platform/test_priced_markets_store.py`.

**Interfaces:**
- Consumes: `price_table.read` and its `results`; `Index/oddspapi_history.sqlite3` `prices` (plan 2), same row
  shape; `new_markets.options`; `market_results.grade` and `market_results.stored_matches` (gated) for matches the
  price table has not graded.
- Produces: `Index/priced_markets.sqlite3`, table `chances(fixture_id, date, season, competition, home_id, away_id,
  home, away, market, side, line, chance, result)` with `result` in `won`, `lost`, `void`; a `meta` table (built_at,
  sources and their row counts). `build(path, *, price_table_path, oddspapi_path, gate) -> dict` writes a new file and
  swaps it in. Where both sources price a match, the price table wins (it is API-Football's own bookmakers).
  `read(path, market) -> list[dict]` for one market.

- [ ] Failing tests: `test_one_row_per_match_and_bet`, `test_price_table_wins_over_oddspapi`,
  `test_results_from_grader`, `test_swap_in_leaves_readers_a_whole_file`, `test_missing_oddspapi_file_is_fine`.
- [ ] Fail, implement, pass, suite, Done commit. Build on the scratch copies; record rows per market in the ledger.

### Task 3: Groups for a new-market pick

**Files:** Modify `Scripts/data_platform/priced_groups.py`, `Scripts/data_platform/services/pick_evidence_service.py`
(loads the new file when `SPIX_PICK_EVIDENCE=priced`); test `Scripts/tests/data_platform/test_priced_groups_new_markets.py`.

**Interfaces:**
- Consumes: `priced_markets_store.read`, `new_markets.from_view`.
- Produces: `_pick_evidence` accepts any market in `new_markets.MARKETS`: each group's rows are the past matches
  where `from_view(pick, view)` was priced, `chance` = that stored chance, `won` = the stored result (voids left
  out). The detail line and the means are None for a new market (the card shows the verdict and the groups only).
  A new-market pick's own `evidence.since` (on `most_likely[i].evidence`) = the earliest date in the file; the card's
  `block.evidence.since` stays today's window start, so the five markets are unchanged. Agreed with the frontend on
  19 Dec: it reads the pick's `since` when present, else the card's. Matches carry no stat for a new market (Yes/No).

- [ ] Failing tests: `test_new_market_pick_gets_groups`, `test_unpriced_past_match_left_out`,
  `test_pick_needs_two_groups`, `test_five_markets_unchanged`, `test_since_is_the_real_start` (on the pick, not the card).
- [ ] Fail, implement, pass, suite, golden check unchanged, Done commit.

### Task 4: Refresh step and check

**Files:** Modify `Scripts/data_platform/season_refresh.py` (a best-effort `priced_markets_file` step after
`market_results_file`); create `Scripts/ops/priced_markets_check.py`; tests in
`Scripts/tests/data_platform/test_season_refresh.py` and `Scripts/tests/test_priced_markets_check.py`.

**Interfaces:**
- Produces: the step builds the file each morning (a failure never stops the refresh). `python -m
  Scripts.ops.priced_markets_check --out Research/priced-markets-<date>` reports, for each new market on Oct–Dec 2026:
  how many picks got groups, and for each verdict how often the bet came in against the chance said. A report, not a
  gate (as D156: the owner decides whether it is shown).

- [ ] Failing tests: `test_step_is_best_effort`, `test_step_order_after_market_results`, `test_check_reports_per_verdict`.
- [ ] Fail, implement, pass, suite, Done commit; tell the orchestrator it needs a release and no `.env` line.
