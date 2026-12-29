# Mixed Parlays Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Spix records the day's mixed doubles and trebles every morning, grades them and reports on them.

**Changed 29 Dec (owner), after tasks 1–6:** no hidden trial and no eight-week wait. Released the same day; members see the
tab once the frontend has built it. Tasks 7 and 8 were added: the nightly copy, and `GET /api/parlays` for the tab.

**Architecture:** A pure rules module turns past matches and the day's odds into bets and parlays. A store module keeps
them in its own SQLite file, reads the odds archive and the platform database read only, and grades. Two existing jobs
call it: `sync-schedule` once its lock is released, and a best-effort step in the daily refresh.

**Tech Stack:** Python 3.13, numpy, pytest, SQLite. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-29-mixed-parlays-design.md` (D171). Its section "The rules" holds every number.

## Revert point

| What | Value |
|---|---|
| `main` before this work | `b3299d6` |
| Way back | Revert the merge and release; `Index/mixed_parlays.sqlite3` is read by nothing else and can stay |
| Switches, `.env`, migrations, server units | None |

## Global Constraints

- Rule version `parlays.v1`. Numbers are the spec's, unchanged. Any change is a new version.
- Tasks 1–6 show nothing: no API, page, card, dashboard or Telegram change. `golden_snapshots check` stays unchanged.
- `platform.db`: read only, inside `read_gate()`, only the queries inside the gate, all the arithmetic after it.
- The odds archive and price table are opened `mode=ro`. No API request. No secret or URL in a log line.
- Cards are counted by `market_results` alone (D172: only people who played). No second count in the parlays code.
- Seasons 2023–2025 are opened once, in Task 2, by one command.
- Commit pattern: `Start mixed-parlays task N: …` / `Done mixed-parlays task N: … (<tests>, D171)`. The done commit holds
  the code, tests, progress row and tracker line. Files staged by name, no attribution lines.
- After code changes: `GRAPHIFY_BACKEND=none graphify update .`

## Review Focus

1. The odds archive or the database is unavailable at 11:00: the schedule job still succeeds, and the next hour tries again.
2. The job runs twice in the same hour: the day has one set of parlays, never two.
3. A referee is missing, new or spelled differently: no card bet, and the match is noted as "referee not named".
4. A match is postponed after publishing: its bet is void and the parlay is settled on the other odds.
5. Two matches share a team name or kick off after midnight UTC: the day is Romanian time, matches go by fixture id.

## Files

| File | Holds |
|---|---|
| Create `Scripts/data_platform/services/mixed_parlays.py` | The rules. Pure: no files, clock or database |
| Create `Scripts/data_platform/services/mixed_parlays_store.py` | `Index/mixed_parlays.sqlite3`, reading, the daily run, later odds, grading |
| Create `Scripts/ops/mixed_parlays_exam.py` | The one-time exam on 2023–2025 |
| Create `Scripts/ops/mixed_parlays_replay.py` | The replay against `Research/mixed-parlays-2026-12-29/` |
| Create `Scripts/ops/mixed_parlays_report.py` | The report for the go-live decision |
| Modify `Scripts/data_platform/cli.py` | `mixed-parlays-day`, `mixed-parlays-settle`, and the call after `sync-schedule` |
| Modify `Scripts/data_platform/season_refresh.py` | Stage `mixed_parlays_file` after `market_results_file` |
| Create tests | `test_mixed_parlays.py`, `test_mixed_parlays_store.py` in `Scripts/tests/data_platform/`; `Scripts/tests/test_mixed_parlays_ops.py` |

The names start with `mixed_parlays`: `services/parlays.py` is the older parlay session service and stays untouched.

## Progress

| Task | Status | Commits | Tests |
|---|---|---|---|
| 1. The rules | Done | 022574e, 2b094dd | 24 |
| 2. The final exam | Done: passed | 1b57af1, 6d2b942 | 4 |
| 3. The replay | Done: matches | 728ee50 | 1 |
| 4. The store and the daily run | Done | 8be64b5 | 10 |
| 5. Later odds, grading and the jobs | Done | 10b7629 | 12 |
| 6. The report | Done | 1b46d82 | 4 |
| Final review (fresh reviewer) | Done: 3 important and 4 small faults fixed | c6f4963 | 10 more |
| 7. The nightly copy of the record | Done | this commit | 4 |
| 8. `GET /api/parlays` for the tab and the match cards | Done | this commit | 13 |

Tasks 2 and 3 are gates. If either fails, stop and take it to the owner.

---

### Task 1: The rules

**Files:** Create `services/mixed_parlays.py`; test `test_mixed_parlays.py`.

**Interfaces — Produces:**

```python
VERSION = "parlays.v1"
CARD_WEIGHTS = (0.1321, 0.5345)          # constant, strictness
RUN_WEIGHTS = (-0.0575, 0.0102)          # goals run, shots-on-target run

@dataclass(frozen=True)
class Past:                              # one finished match; cards = yellow 1 + red 2 from team statistics
    fixture_id: int; day: str; competition: int; home: int; away: int; referee: str | None
    goals: tuple[int, int] | None; on_target: tuple[int, int] | None; cards: tuple[int, int] | None
@dataclass(frozen=True)
class Fixture:
    fixture_id: int; kickoff: datetime; competition: int; home: int; away: int; referee: str | None
@dataclass(frozen=True)
class Quote:                             # as price_table.parse gives it
    fixture_id: int; bookmaker: str; bet_id: int; selection: str; line: float | None; price: float
@dataclass(frozen=True)
class Bet:
    fixture_id: int; pool: str           # "card" | "other"
    bet_id: int; selection: str; line: float | None
    market_chance: float; chance: float; typical: float; bookmakers: int; reason: dict
@dataclass(frozen=True)
class Parlay:
    kind: str; bets: tuple[Bet, ...]; chance: float; typical: float; good_at: float

def form(past: Iterable[Past], fixtures: Sequence[Fixture]) -> dict[int, dict]
def card_bet(fixture: Fixture, quotes: Sequence[Quote], form: dict, *, weights=CARD_WEIGHTS) -> Bet | None
def other_bet(fixture: Fixture, quotes: Sequence[Quote], form: dict, *, weights=RUN_WEIGHTS) -> Bet | None
def expected_goals(home: float, away: float, over: float) -> tuple[float, float]
def parlays(cards: Sequence[Bet], others: Sequence[Bet]) -> list[Parlay]
```

`form` returns per fixture `strictness`, `referee_matches`, `referee_average`, `league_cards`, `run` (home goals, away
goals, home on target, away on target) and the raw averages a reason shows; a value it cannot work out is None. It walks
the past day by day, so matches on the same day never see each other. `past` is every competition's, oldest first.

Exact shapes where the spec's words leave a choice:
- *Team run*: home = (home scored + away conceded), each `sum(last 15 of value − average) / (n + 6)`; the averages are
  separate for home sides and away sides over the competition's last 300 matches, and need 30.
- *Grid*: goals 0 to 10 for each side, independent Poisson, draws × 1.05, then scaled to 1. `expected_goals` picks the pair
  in 0.20 to 4.00 by 0.05 nearest to (home win, away win, over 2.5).
- *Move*: `logit(chance) = logit(market chance) + logit(p after) − logit(p before)`, skipped when p before is outside
  0.02 to 0.98.
- *Handicap*: API-Football's "Away −1.5" gives the away side +1.5.

- [ ] **Step 1: Write the failing tests** (`quotes(...)` is a small helper in the test file)

```python
def test_strictness_shrinks_and_needs_ten_matches():
    # 30 league matches averaging 4 cards with other referees, then 10 of ours with 7
    assert form(past, [fx])[1]["strictness"] == pytest.approx(expected, abs=1e-9)   # expected: hand sum in the test
    assert form(past[:-1], [fx])[1]["strictness"] is None                           # nine matches
def test_same_day_matches_do_not_see_each_other(): ...  # two matches on one day: identical league averages
def test_card_chance_moves_by_the_weights():
    # fair 50/50 at 1.80/1.80 from two bookmakers, strictness 0.40
    bet = card_bet(fx, quotes_180, {1: form_040})
    assert bet.chance == pytest.approx(1 / (1 + math.exp(-(0.1321 + 0.5345 * 0.40))), abs=1e-9)   # 0.5856
    assert bet.typical == 1.80 and bet.bookmakers == 2
def test_card_bet_leaves_pinnacle_out_of_the_odds_and_the_chance(): ...
def test_no_card_bet_without_a_referee_or_below_break_even(): ...       # returns None for each
def test_typical_odds_outside_125_to_190_never_qualify(): ...           # 1.24 and 1.91 → None; 1.25 and 1.90 allowed
def test_only_half_lines(): ...                                          # line 3.0 and 3.25 ignored
def test_expected_goals_finds_the_market():
    assert expected_goals(*chances_of(1.60, 1.10)) == pytest.approx((1.60, 1.10), abs=0.051)
def test_a_scoring_run_lowers_over_and_raises_under(): ...              # goals run +1 on both sides
def test_no_run_leaves_the_market_chance(): ...                          # all runs 0 → chance == market chance
def test_away_handicap_line_is_flipped(): ...                            # Away −1.5 rises when the home side cools
def test_other_bet_needs_pinnacle_and_four_others(): ...
def test_odds_15_percent_above_pinnacle_are_dropped(): ...
def test_parlays_one_card_different_matches_and_minimums():
    # every parlay: one "card" bet, distinct fixture ids; doubles chance*typical >= 1.02, trebles >= 1.03
    # no fixture twice within a kind; at most 3 doubles and 2 trebles; likeliest first
def test_good_at_is_rounded_up():
    assert good_at_of(chance=0.5100, minimum=1.02) == 2.00 and good_at_of(chance=0.4666, minimum=1.02) == 2.19
def test_no_bets_gives_no_parlays(): assert parlays([], []) == []
```

- [ ] **Step 2:** Run `.venv/bin/python -m pytest Scripts/tests/data_platform/test_mixed_parlays.py -q`. Expected: import error.
- [ ] **Step 3: Implement** `mixed_parlays.py`. Use `devig.power` for the other bets and a proportional split for cards. The other
  bets passed to `parlays` are cut to the ten likeliest.
- [ ] **Step 4:** Run the same command. Expected: all pass.
- [ ] **Step 5:** Commit.

### Task 2: The final exam (a gate, run once)

**Files:** Create `Scripts/ops/mixed_parlays_exam.py`; test `test_mixed_parlays_ops.py`.

**Interfaces — Consumes:** `form`, `expected_goals`. **Produces:** `run_effect(rows) -> dict(effect, low, high, matches)`
where a row is (goals scored, market's expected goals, is_home, goals run, on-target run), one per side.

`run_effect` is a Poisson regression of goals on the market's expected goals (as the offset) with a constant, home side,
goals run and on-target run, fitted by Newton's method; `low` and `high` are effect ± 1.96 standard errors.

- [ ] **Step 1: Failing tests**

```python
def test_run_effect_finds_a_planted_effect():     # 40,000 simulated sides, true effect −0.06
    r = run_effect(rows); assert r["low"] < -0.06 < r["high"] and r["high"] < 0
def test_run_effect_of_nothing_covers_zero(): ...
def test_exam_refuses_a_second_run(tmp_path): ... # result file exists → SystemExit naming the file
```

- [ ] **Step 2:** Run; expected: import error.
- [ ] **Step 3: Implement.** The command first repeats 2012–2022 from `Index/game_read_history.sqlite3` and stops unless the
  effect is −0.0575 ± 0.003. Only then does it read 2023–2025 (history from 2012 on for the runs), and writes
  `Research/mixed-parlays-2026-12-29/exam.json`. Expected goals come from the average odds (`Market average`, before
  closing), as in the test.
- [ ] **Step 4:** Run the tests; expected: pass. Commit the code before the exam is run.
- [ ] **Step 5: Run the exam once:** `.venv/bin/python -m Scripts.ops.mixed_parlays_exam`. Pass: `high < 0`.
- [ ] **Step 6:** Log the result in the tracker, whatever it is, and commit. If it fails, stop: the design goes back to the owner.

### Task 3: The replay (a gate)

**Files:** Create `Scripts/ops/mixed_parlays_replay.py`; test `test_mixed_parlays_ops.py`.

**Interfaces — Consumes:** Task 1. **Produces:** `compare(ours, theirs) -> dict(same, missing, extra)` on
(day, kind, sorted fixture ids).

- [ ] **Step 1: Failing test** `test_compare_reports_missing_and_extra` with one parlay the same, one missing, one extra.
- [ ] **Step 2: Implement.** Read the stored morning odds (`am.csv.gz`), team statistics (`stats.csv.gz`) and the test's
  corrected parlays (copy `n_mix.pkl` there first). Use the test's month weights through `card_bet(weights=…)`, and print the
  counts, each difference and its cause.
- [ ] **Step 3: Run** `.venv/bin/python -m Scripts.ops.mixed_parlays_replay` against the test rerun with D172's count, every
  difference explained by a referee's name or a changed statistic. Anything else is a bug to find first.
- [ ] **Step 4:** Tests pass; log the outcome in the tracker; commit.

### Task 4: The store and the daily run

**Files:** Create `services/mixed_parlays_store.py`; modify `cli.py` (`mixed-parlays-day [--date] [--dry-run]`); test
`test_mixed_parlays_store.py`.

**Interfaces — Consumes:** Task 1; `price_table.parse`, `price_table._values`; `research_profiles.raw_referee_key`;
`refresh_coordination.read_gate`. **Produces:**

```python
DEFAULT_PATH = ROOT / "Index" / "mixed_parlays.sqlite3"
def morning_quotes(archive: Path, fixture_ids, *, before: datetime) -> tuple[list[Quote], dict[int, str]]  # + odds time
def day_inputs(session, *, day: date, now: datetime) -> tuple[list[Past], list[Fixture]]
def run_day(path, *, now, archive, session_factory, gate=read_gate) -> dict   # {"status": ..., "parlays": n, "bets": n}
```

Tables: `days` (day, version, published_at, status, matches, with_card_odds, referees_named; primary key day+version),
`bets` (day, version, pool, fixture_id, bet_id, selection, line, market_chance, chance, typical, bookmakers, reason_json,
odds_seen_at, result), `parlays` (id, day, version, kind, position, chance, typical, good_at, status, settled_odds),
`parlay_bets` (parlay_id, position, fixture_id, bet_id, selection, line) and `later_odds` (parlay_id, moment, typical).

`status` returned: `not_yet` (before 11:00 Bucharest), `done` (already recorded), `published`, `nothing` (a normal day with
no parlay), `busy` (gate or archive unavailable: write nothing, try next hour), `missed` (first try after 14:00).

- [ ] **Step 1: Failing tests** (`session_factory` fixture; a small archive built with `odds_archive.initialize`)

```python
def test_before_eleven_does_nothing(): ...                    # 10:59 Bucharest → not_yet, no file rows
def test_a_day_is_published_once(): ...                        # second call → done, same rows
def test_uses_the_last_odds_seen_before_the_run(): ...         # a snapshot received one minute later is ignored
def test_matches_starting_within_thirty_minutes_are_left_out(): ...
def test_the_day_is_romanian_time(): ...                       # kickoff 22:30 UTC belongs to the next day
def test_a_busy_gate_writes_nothing_and_is_tried_again(): ...  # RefreshBusy → busy, then published
def test_after_two_a_day_is_missed_not_filled_in(): ...
def test_an_unnamed_referee_is_counted_and_gives_no_card_bet(): ...  # days.referees_named < matches
def test_nothing_good_enough_is_recorded_as_a_normal_day(): ...      # status "nothing", 0 parlays
def test_the_arithmetic_runs_outside_the_gate(): ...           # gate flag is False when mixed_parlays.form is called
```

- [ ] **Step 2:** Run; expected: import error. **Step 3: Implement.** One transaction writes a whole day.
- [ ] **Step 4:** Tests pass. Then `mixed-parlays-day --dry-run` on the server's data is **not** run here; it waits for the release.
- [ ] **Step 5:** Commit.

### Task 5: Later odds, grading and the jobs

**Files:** Modify `mixed_parlays_store.py`, `cli.py`, `season_refresh.py`; tests `test_mixed_parlays_store.py`,
`test_season_refresh.py`.

**Interfaces — Consumes:** Task 4; `market_results.stored_matches`, `market_results.grade`.
**Produces:** `grade(path, *, now, archive, session_factory, gate) -> dict`; command `mixed-parlays-settle`; stage
`mixed_parlays_file`.

- [ ] **Step 1: Failing tests**

```python
def test_a_coachs_card_does_not_win_an_over(): ...  # 4 bookings, one the coach's: Over 3.5 lost
def test_no_events_means_unknown_not_zero(): ...   # the bet stays open
def test_a_parlay_wins_only_when_every_bet_wins(): ...
def test_a_postponed_match_drops_out_and_odds_are_reworked(): ...  # 1.50 × 1.60, second void → settled_odds 1.50
def test_all_bets_void_is_void(): ...
def test_later_odds_at_three_hours_and_at_kickoff(): ...           # typical from the archive at both moments
def test_grading_twice_changes_nothing(): ...
def test_schedule_job_survives_a_parlay_failure(): ...             # run_day raises → main() still returns 0
def test_parlays_run_after_the_schedule_lock_is_released(): ...    # read_gate() can be entered inside run_day
def test_parlays_stage_follows_market_results(): ...               # accepted_exit_codes == (0, 1)
```

- [ ] **Step 2:** Run; expected: failures. **Step 3: Implement.** In `cli.main`, after the locked block of a
  successful `sync-schedule`, call `mixed_parlays_store.run_day` inside `try/except Exception`, logging the exception type only.
  Not in a dry run.
- [ ] **Step 4:** Full suite `.venv/bin/python -m pytest Scripts/tests`; golden check with every switch inline. Expected:
  pass and unchanged.
- [ ] **Step 5:** Commit.

### Task 6: The report

**Files:** Create `Scripts/ops/mixed_parlays_report.py`; test `test_mixed_parlays_ops.py`; update the tracker.

**Interfaces — Consumes:** the store's tables. **Produces:** `summary(path, *, version) -> dict`, and a text report.

It prints, against the spec's bars: card bets won minus market chance (bar: 3 points, from 200 bets), the share of matches
with card odds whose referee was named (80%), the share of parlays still at break-even three hours later (75%), returns by
kind with a range by match day, missed days, and the other bets' results.

- [ ] **Step 1: Failing tests**

```python
def test_bars_read_pass_fail_or_too_early(): ...   # 199 card bets → "too early"; 200 at +3.0 points → "pass"; +2.9 → "fail"
def test_an_empty_file_reads_as_no_days_yet(): ...
def test_void_bets_are_left_out_of_the_share_won(): ...
```

- [ ] **Step 2:** Run; expected: failures. **Step 3:** Implement. **Step 4:** Full suite and golden check. **Step 5:** Commit,
  refresh the graph, and hand over to the orchestrator: needs a release (owner's OK), no migration, switch or `.env` line.

## After the release

Check on the server the next day after 11:00: the `days` row, the referees named, and that `sync-schedule` still ends 0. The
report goes to the owner after eight weeks, or at 200 card bets if later.
