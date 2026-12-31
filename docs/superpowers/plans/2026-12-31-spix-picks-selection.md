# Spix's picks chosen by price, with a reason: plan (D181)

**Goal:** the third Most likely rule, `SPIX_BEST_BETS=reasoned`, built and recorded hidden; the switch stays `likeliest`.
**Spec:** `docs/superpowers/specs/2026-12-31-spix-picks-selection-design.md`. **Built in this session**, one fresh reviewer at the end.

## Global constraints

- With the switch as today no card, golden snapshot or parlay moves (version 1 replay 172 of 172, version 3's 116 and 79).
- Everything the rule needs is in the read; no request, no schema change to `platform.db`, no `.env` line but the switch.
- A card never fails for its picks' reasons: missing signals mean market chances and reason `price`.

| Task | Builds | Status | Result |
|---|---|---|---|
| 1 | `mixed_parlays`: the market's chances for any bet and its scorelines, shared (`market_chances`, `scorelines`) | Done | 163 parlay tests; all three versions replay as before |
| 2 | `reasoned_picks.py` (pure): quotes from a read, candidates, order, reasons; `recommendations.block` takes the rule | Done | 17 tests; the card takes under 1 ms more |
| 3 | `pick_signals_store.py`: the next five days' signals, written after each schedule sync; the read keeps its match's | Done | 12 tests; about a second each hour on the server |
| 4 | Hidden record: `match_before_kickoff` keeps the rule's picks, `shadow_picks` records them | Done | 6 tests |
| 5 | Replay with the production rule, load and coverage on the server's reads, review, tracker | Done | 2,083 of 2,093 picks the same; review fixed; suite 4,291 passed, golden unchanged |

## Review focus

1. A read without signals, without Pinnacle, without a referee, or not wide: picks by market chance or a named gap, never an error.
2. A handicap's sign: "Away -1.5" in the feed is the away side with +1.5, for the chance, the reason and the option.
3. A referee named between two reads: the next read has the card reason; the earlier read keeps its picks.
4. A stale signals file (sync stopped): signals older than a day are not used.
5. The reel and the owner dashboard grade the picks the page showed, reason or not.
