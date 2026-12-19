# Spix's picks, phase 0: groundwork — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Collect and organise everything Spix's picks will be built and tested on: the line-ups as they were named,
every price before kickoff, every market's result, each match as it stood before kickoff, the picks test and shadow
recording. Nothing on the site changes and no published pick moves.

**Architecture:** Each piece writes only its own new file under `Index/`, never `platform.db`, so each one can be
undone alone (a `git revert` of its done commit, then deleting its file). The line-ups come from answers the live job
already fetches (no extra API-Football requests). The rest are built by commands from files and tables that already
exist, and added to the daily refresh as best-effort steps after the gate's writes.

**Tech Stack:** Python 3.13, SQLite, pytest; API-Football answers already collected; the price archive
(`Index/odds_archive/odds.sqlite3`, raw answers since 6 Oct).

**Spec:** `docs/superpowers/specs/2026-12-16-spix-picks-design.md` section 6, phase 0 (approved 16 Dec). The owner
lifted D128's "no new markets" rule on 16 Dec and asked for phase 0 to start at once, with progress and outcomes
documented so that anything can be reverted.

## Status

The owner asked for phase 0 to start on 16 Dec ("start phase 0 now, but please make sure to document progress and
outcomes so that we can revert if anything goes wrong"). Built 16 Dec, native execution, all six tasks done; the
final self-review fixed one problem (a postponed match's prices). Task 1 is live (release prod-2026-12-16-2039).
Tasks 2–6 wait for a merge and a release: then the morning refresh runs the four new steps (price table, market
results, each match before kickoff, shadow picks), and the picks test's fresh block can run on the server's tables.

## How to revert

| Piece | Undo |
|---|---|
| Any task | `git revert <its done commit>` (the table below), then a release; delete its file under `Index/` |
| Line-ups saving, without a release | `SPIX_LINEUPS_ARCHIVE=off` in the server's `.env` and a restart of `spix-fixtures-live` |
| A refresh step | Its stage is best effort: a failure never stops the refresh; reverting its done commit removes it |

## Progress

| Task | What | Status | Commits | Tests and outcome |
|---|---|---|---|---|
| 1 | Line-ups saved as they are named | Done | 5a69b53, 2f21264, fix in the next commit; fix 19 Dec (players as sets, none after kickoff) | 8 in `test_lineup_archive.py`; the done commit's suite had 1 failure (staging's list of settings), fixed; suite 3,807 passed, 5 skipped; starts saving after a release and a restart of `spix-fixtures-live` |
| 2 | The price table from the archive | Done | 6a778cb, a974017, fix in the next commit (a flaky test helper) | 6 new (table 5, refresh 1); suite 3,813 passed, 5 skipped; Mac copy: 1,165 matches, 4,303,707 prices, 182 bets, 10 bookmakers, 246 MB, 10 s |
| 3 | Results for every market | Done | e50756a, done in the next commit | 13 new (grader 10, refresh 1, order lists 2 updated); suite 3,824 passed, 5 skipped; Mac copy: 1,002 matches, 2.27 million results, 70% of non-player rows and about 60% of player rows graded; 144,891 overlapping grades agree with the reel's, 0 differ |
| 4 | Each match as it stood before kickoff | Done | 66a55fd, done in the next commit | 7 new (builder 6, refresh 1); suite 3,831 passed, 5 skipped; Mac copy: 1,165 matches, 589 with the read shown at kickoff (domestic 38% Oct, 58% Nov: the Mac's sleeps), 38 s |
| 5 | Shadow recording | Done | bc02acb, done in the next commit | 5 new (shadow 4, refresh 1); suite 3,836 passed, 5 skipped; scratch copy: 589 reads, 3,513 picks, 0.3 s; the shadow's likeliest equals the Most likely shown on 589 of 589 reads |
| 6 | The picks test, with Most likely and the fairest rule as baselines | Done | 40d3317, done in the next commit | 5 new; suite 3,841 passed, 5 skipped; tuning (35,503): both rules hit 57.5% vs 57.4% said, return −3.8%; locked (10,711, likeliest v1): hit 58.0% vs 57.8%, −4.0%; fresh waits for the server's data |

## Global Constraints

- Never write to `platform.db`; read it only inside `data_access()` or `read_gate()`, never while the refresh runs.
- No published pick changes; the golden check stays "no changes across 54 fixtures" with the switches written inline.
- No new API-Football or OddsPapi requests in phase 0 (task 1 reuses the live job's answers).
- Each new file is its own SQLite file under `Index/`, written whole and swapped in, or appended by one writer.
- Player markets are collected and graded but shown nowhere (player prices wait for the owner's choice, February).
- Commit names: `Start/Done/Fix phase-0 task N: …`; tracker lines under D156; ledger in
  `.superpowers/sdd/2026-12-16-spix-picks-phase-0/progress.md`.

## Review Focus

1. **A line-up that changes after it was first named** (a late injury). Both versions are kept, each with when it was
   seen; nothing is overwritten. Pinned in task 1 (`test_a_changed_eleven_is_a_new_version`).
2. **A market the grader does not know** (a new bet id). Its rows are kept with result `unknown`, never guessed.
   Pinned in task 3 (`test_unknown_market_is_left_unknown`).
3. **A price updated after kickoff** (in play). Never counted as a pre-kickoff price. Pinned in task 2
   (`test_updates_after_kickoff_are_left_out`).
4. **The live job crashing in the archive write.** The poller and the bet tracker carry on; the archive skips that
   answer. Pinned in task 1 (`test_archive_failure_never_stops_the_poller`).
5. **A void or a push** (postponed match, whole-number line). Graded `void` or `push`, never `lost`. Pinned in task 3
   (`test_push_and_void`).

---

### Task 1: Line-ups saved as they are named

**Files:**
- Create: `Scripts/data_platform/services/lineup_archive.py`
- Modify: `Scripts/data_platform/services/live_feed.py` (`Feed.save` hands each answer to an optional archive; `run`
  builds one)
- Test: `Scripts/tests/data_platform/test_lineup_archive.py`

**Interfaces:**
- Consumes: `lineups.elevens(item)` (D135).
- Produces:
  - `enabled() -> bool`: on unless `SPIX_LINEUPS_ARCHIVE` is `off` (a kill switch; no `.env` line needed to run).
  - `LineupArchive(path=Index/lineups.sqlite3)`, `record(rows, now) -> int` (versions added), `versions(event_id) ->
    list`. Table `lineups(event_id, version, seen_at, kickoff_utc, status_short, home_team_id, away_team_id,
    sides_json)`, primary key `(event_id, version)`. A new version only when both elevens are named and they differ
    from the last version (formation, starters, bench, coach). Never pruned.
  - `Feed(path=None, *, archive=None)`; `save` calls `archive.record` after its own write, catching any exception.

- [ ] **Step 1: Write the failing tests:** `test_first_named_elevens_are_version_one` (seen_at, kickoff, status NS),
  `test_same_elevens_are_not_stored_twice`, `test_a_changed_eleven_is_a_new_version`, `test_half_named_is_not_stored`,
  `test_archive_failure_never_stops_the_poller`, `test_kill_switch`, `test_run_builds_the_archive_when_enabled`.
- [ ] **Step 2: Run and check they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and check they pass.** Then the whole suite.
- [ ] **Step 5: Commit:** `Done phase-0 task 1: the live job saves line-ups as they are named (<n> tests, D156)`.
  Tell the orchestrator: a release and a restart of `spix-fixtures-live` start the saving; no `.env` line.

### Task 2: The price table from the archive

**Files:**
- Create: `Scripts/data_platform/services/price_table.py`; `price-table` in `Scripts/data_platform/cli.py`
- Test: `Scripts/tests/data_platform/test_price_table.py`

**Interfaces:**
- Consumes: the archive's `requests`, `raw_bodies`, `fixture_snapshots` (as `fixture_prices.Archive` reads them).
- Produces: `Index/price_table.sqlite3`, table `prices(fixture_id, kickoff_utc, bookmaker, bet_id, bet_name, selection,
  line, player, updated_at, price)`: each bookmaker's last price before kickoff for every value of every bet (player
  bets included, the player's name as given), built incrementally (a fixture whose kickoff has passed is written once);
  `build(path, *, archive) -> counts`.

- [ ] Steps: failing tests (`test_last_price_before_kickoff_per_book_and_value`, `test_updates_after_kickoff_are_left_out`,
  `test_lines_and_players_are_parsed`, `test_finished_fixtures_are_not_rebuilt`), implement, suite, build on the Mac's
  copy (counts by bet), commit `Done phase-0 task 2: …`.

### Task 3: Results for every market

**Files:**
- Create: `Scripts/data_platform/services/market_results.py`
- Test: `Scripts/tests/data_platform/test_market_results.py`

**Interfaces:**
- Consumes: task 2's `prices`; finished fixtures' goals (full time, halves), corners, cards and player statistics from
  `platform.db` inside the gate.
- Produces: table `results(fixture_id, bet_id, selection, line, player, result)` in the price table's file, `result` in
  `won`, `lost`, `push`, `half_won`, `half_lost`, `void`, `unknown`; `grade(bet, selection, line, player, match) ->
  str`. Markets graded first: result, double chance, draw no bet, goals and team goals (full and halves), both teams to
  score, Asian and European handicap, corners (total and team), cards (as the bookmakers count them, noted per bet),
  correct score, scorers, player shots and shots on target.

- [ ] Steps: failing tests (`test_each_market_family_grades_a_known_match`, `test_push_and_void`,
  `test_quarter_lines_split`, `test_unknown_market_is_left_unknown`), implement, suite, grade the Mac's copy (share
  graded per bet; checked against the reel's grades where they overlap), commit `Done phase-0 task 3: …`.

### Task 4: Each match as it stood before kickoff

**Files:**
- Create: `Scripts/data_platform/services/match_before_kickoff.py`
- Test: `Scripts/tests/data_platform/test_match_before_kickoff.py`

**Interfaces:**
- Produces: table `matches(fixture_id, kickoff_utc, league, home_id, away_id, referee, lineups_named_at, sides_json,
  last_read_id, last_read_at, figures_json, most_likely_json)` in the price table's file: the referee, task 1's last
  line-up version before kickoff, and the last public read before kickoff with its figures and Most likely.

- [ ] Steps: failing tests (`test_last_read_before_kickoff_is_taken`, `test_lineup_after_kickoff_is_left_out`),
  implement, suite, commit `Done phase-0 task 4: …`.

### Task 5: Shadow recording

**Files:**
- Create: `Scripts/data_platform/services/shadow_picks.py`; `shadow-picks` in the CLI; a best-effort refresh step
- Test: `Scripts/tests/data_platform/test_shadow_picks.py`

**Interfaces:**
- Produces: `Index/shadow_picks.sqlite3`, table `shadow(fixture_id, read_id, rule, position, market, side, line,
  chance, price)`: for every public read, what each candidate rule would have picked (today's `likeliest`, D129's
  `fairest`, and `fairest` over the wider options once they exist), shown nowhere.

- [ ] Steps: failing tests (`test_each_rule_is_recorded_per_read`, `test_a_read_is_recorded_once`), implement, suite,
  commit `Done phase-0 task 5: …`.

### Task 6: The picks test

**Files:**
- Create: `Scripts/ops/picks_test.py`
- Test: `Scripts/tests/test_picks_test.py`

**Interfaces:**
- Consumes: tasks 2–5; the past-prices file (D156) for football-data's seasons.
- Produces: `python -m Scripts.ops.picks_test run --rule <name> --block tuning|locked|fresh --out Research/picks-test-<date>`:
  for each rule, picks per match, hit rate against the chance, what the bookmaker keeps, and the return at one unit a
  pick, with intervals from matchdays; `likeliest` and `fairest` always reported beside the rule. Locked and fresh run
  once per rule version.

- [ ] Steps: failing tests (`test_baselines_are_reported_beside_the_rule`, `test_locked_runs_once`,
  `test_no_future_matches`), implement, suite, run the baselines, commit `Done phase-0 task 6: …`.
