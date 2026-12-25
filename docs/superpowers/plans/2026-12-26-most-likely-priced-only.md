# Most likely only with Priced like this: plan (D162)

**Goal:** with `SPIX_MOST_LIKELY_PRICED=on` recorded on a read, Most likely keeps only bets Priced like this can
back, filling a gap with the next likeliest, everywhere the list is built.

**Spec:** `docs/superpowers/specs/2026-12-26-most-likely-priced-only-design.md` (owner approved 26 Dec).

**Global constraints:** golden unchanged with the switch off; the switch pinned off in `Scripts/tests/conftest.py`;
no request, no database write; a card never fails for its evidence.

## Progress

| Task | What it builds | Status | Commits | Tests |
|---|---|---|---|---|
| 1 | The switch; `most_likely`, `best_bets` and `block` take a check; `most_likely_gap` | Done | e258fca, this | 8 new; suite 4,025 passed; golden unchanged |
| 2 | Priced like this answers "does this bet have rows?" for one card; the website's cards use it | Done | e7d59d5, this | 7 new; suite 4,032 passed; golden unchanged |
| 3 | The wins reel, the before-kickoff file and the owner dashboard use the same check | Done | 242ec63, this | 3 new; suite 4,035 passed; golden unchanged |
| 4 | Measured on 18–22 Dec; tracker and hand-off | Done | 2ee8da7, this | 1 new (the check's cache); suite 4,036 passed; golden unchanged; JS 32 of 32 |

## Tasks

1. **`recommendations.py`.** `PRICED_SWITCH = "SPIX_MOST_LIKELY_PRICED"` in `engine_switches.SWITCHES` (off/on);
   `priced(canonical_results) -> bool` reads the recorded switch as `rule()` does. `most_likely(..., keep=None)` and
   `best_bets(..., keep=None)` skip an option when `keep(option)` is false, asked only after the option fits.
   `block(..., keep=None)`: `keep` is `callable(option, all_options) -> bool` or a gap string. On a priced read, no
   callable means no picks; an empty list adds `most_likely_gap` (`not_domestic`, `no_priced_rows`, `unavailable`;
   none when no bet cleared the floors). Tests: the switch off changes nothing; a bet without rows gives way to the
   next one; a gap string or no check empties the list with its reason; an unrecorded switch is off.
2. **`priced_groups.pick_evidence_v2(pick, fixture, *, history, team_ids, options, chances, chances_since)`**, taken
   out of `build_v2` unchanged. **`PricedPickEvidence.check_for(fixture, *, now)`** returns `not_domestic`,
   `unavailable` (no teams, the history unreadable) or a cached check. `build_match_read_card(read, *,
   priced_check=None)` passes it to the block; `_card_from_read` gives the website's service. Tests: the service's
   answers; a card through `_card_from_read` with a priced read keeps only backed picks, with their evidence.
3. **`home_wins.shown_at_kickoff`** builds its cards with a check whose database reads run inside the gate it already
   holds; **`owner_dashboard.sync._store_read`** passes a check for its match. Tests: each passes the check, and
   neither changes with the switch off.
4. **Measure** last weekend with the switch on inline (picks per match, gaps by reason, card build time); spec and
   tracker line with the way back; hand-off to the orchestrator.
