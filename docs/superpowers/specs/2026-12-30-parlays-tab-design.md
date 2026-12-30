# The Parlays tab

**Status:** the owner chose "One at a time" on 30 Dec from "Spix Parlays Tab",
https://claude.ai/artifact/BqFVKtiMSaeRVfsAhZqJoN, version 1. A match's own page showing its parlays comes later (owner).
**Decisions:** D175 (frontend: the tab), D178 (backend: the days below). The parlays themselves are D171's.

## What

"Parlays" is its own tab in the top bar, after Matchday (`#parlays`).

- **Days.** A row of dates like the Fixtures tab's: today and the 14 days before it. Today is open. Under each day, how many
  parlays won, or how many are open today.
- **One parlay in full** beside the day's list: kind, chance ("about 1 in 4"), typical total ("about 4.08"), its bets in
  kickoff order, and each bet's reason as two bars, the referee or team against the league. A run's heading says which way
  Spix expects it to go, since "Watford conceded 2.1" beside "Wolves under 2.5 goals" reads backwards otherwise.
- **The record (owner, 30 Dec)** starts on 16 December and is a moving window: older days leave the page, because the rules
  may change when a new edge is found. Inside the window every parlay shows, won or lost. 16 to 29 December were worked out
  afterwards, on matches that also helped choose the rules. **They carry no label** (owner, 30 Dec, through the orchestrator:
  there are no real users yet, and the window drops them by 13 January, before members arrive). They never add to the page's
  win count, which starts with the live record on 30 December. The page asks only `/api/parlays/recent`, so no older day can
  be browsed to.
- **Add to slip** puts the whole parlay in with one tap. When the slip holds other bets, the button asks first: start a new
  slip, or add to it (owner). Tapping "Added" takes the parlay out again.
- **States:** before the picks are out, nothing good enough, a missed day, odds dropped below "good at", started, void. Results come
  soon after each match ends (owner, 30 Dec): finished bets are marked while the parlay runs, and a result still marked
  `provisional` says the morning confirms it. The page asks every minute while a parlay runs, otherwise every five.
- **Words:** "about" on totals, the chance once, no profit claims, 18+ and the help line.

Approaches shown: slips (cards), sums (one line each), one at a time (picked).

## Data (D178)

`GET /api/parlays/recent`: the 14 days before today and today, oldest first, in one answer, kept like `/api/parlays`.

```
{"schema_version": "parlays-recent.v1", "today": "2026-12-30", "days": [<parlays.v1 answer>, …]}
```

- Each day is a `parlays.v1` answer plus `replayed`: true for 16 to 29 December, from the replay with the released rules, false
  for the live record. No day before 16 December, ever. A quiet replayed day has `day_status: "nothing"`.
- The replayed days live apart from `mixed_parlays.sqlite3` and out of its report: that record stays live days only.
- Each bet also has `chance` (the parlay's is their product; the slip shows it), `score` {home, away} and `cards`
  {home, away} once stored, else null.

## The reasons of version 2 (D180)

Backend's `parlays.v2` (D179) gives new kinds of reason. Each heading says which way the run should go, and is worked out from the
bet as well as the numbers, so it never reads against the bet above it. Only the strongest reason shows; `also` is left out (the
owner wants less small text).

| Kind | Heading | Under it |
|---|---|---|
| `form` | Poor run, likely to pick up / Strong run, likely to cool; on goals bets: likely to score more, score less, let in more, let in less | points a match beside the usual 1.4 |
| `finishing` | Sharp finishing, likely to cool / Poor finishing, likely to pick up | goals beside the usual from those shots |
| `keeping` | Leaky run, likely to tighten / Few let in lately, likely to rise | the same, let in |
| `scoreless` | Few goals lately, likely to pick up | "Fulham: 2 matches without a goal" |
| `rest` | Short rest counts less than the odds say | "Getafe played 3 days before" |
| `nothing_to_play_for` | Little to play for, likely to score more | "Celta: 11th of 20, late in the season" |
| `price` | Picked on the odds alone | "No run or trend behind this one" |

`finishing` and `keeping` say "likely to last" when `raises` points that way (the last five matches can). Version 1's days keep theirs.

## Progress

| Task | Status | Commits | Tests |
|---|---|---|---|
| 1. The tab | Done | e6a2481, 344c236, 837ae81 | 38 JS files, 48 static Python |
| 2. Checked against D178 | Done | df9596a, this one | 38 JS files, 128 views on six dates |
| 3. The reasons of version 2 (D180, with backend's D179) | Done, wording approved by the owner 30 Dec | this one | 38 JS files, 499 replayed bets |

## Checks

JS tests on real days: every state, the window, the words, the slip (new, add, take out, refusal). Real-data screenshots on
desktop, phone and dark; the header with one more tab at every width.
