# Mixed parlays: design (D171, backend)

**Status:** approved by the owner 29 Dec 2026 ("YES AND YES"), built and recording since the release of 29 Dec
(d6ea3de). **Changed by the owner the same day: no hidden trial.** Members see the tab as soon as it is built, with no
trial wording; the eight weeks first planned here are dropped. Corrected the same day, before any
build: the card count (see "Counting cards"), so the card weights and the evidence moved a little, and the daily run
now starts after the schedule job lets go of the database.
The owner said yes to the approach on 29 Dec, from https://claude.ai/artifact/QfvY3pvwPYz2Lp5cT3DFMy ("Spix Mixed
Parlays", version 2). This covers the backend. The tab's look is the frontend's, later, under its own D-number.

## What the owner asked for (29 Dec)

- "a recommended 2-3 leg parlay tab", with the parlays also on the match card of each match in them.
- "We want good bets and suggestions. MORE THAN BREAK EVEN"
- "i dont think we should name the bookmaker, this creates an affiliation if one bookmaker consistenly has better odds"
- "we dont want cards only"

## Goals

- Doubles and trebles from different matches, expected to pay more than break-even at typical odds.
- A reason on every bet that a casual bettor can read and disagree with.
- An honest record: every parlay published stays in it, losers too.

**Not in this:** same-match parlays (none was good at typical odds), four bets or more, stakes, and naming or linking a
bookmaker. **It would be a failure if** the tab filled empty days with weaker parlays, promised a profit, or hid losers.

## Approaches

- **A. Beat one bookmaker's odds.** Best evidence on price (about 3% above break-even at kickoff), but in 98% of doubles
  only one bookmaker paid enough, so it has to be named. Rejected by the owner.
- **B. Referee card bets only.** The strongest single reason, but one kind of bet. Rejected by the owner.
- **C. One referee card bet with goals, result or handicap bets (chosen).** The card bet brings most of the value; the
  others are about break-even and bring variety.

## The two reasons

1. **Strict referees.** The odds barely account for how many cards a referee shows. On 1,002 matches this season the
   effect is t = 3.8 beyond typical morning odds, and t = 2.2 beyond Pinnacle's (637 matches). It is there in October,
   November and December. Past strictness predicted cards in every season since 2019.
2. **Scoring runs cool down.** Teams on a scoring run score less than the odds expect, and the reverse. Learned on
   2012–2022 (t = −5.4), then tried once on this season: 254 bets, 69% won at 1.51, +3.0% [−4.1, +10.7].

## The rules, version `parlays.v1` (frozen on approval)

Every figure uses only matches from earlier days. Odds are the last archived ones before the day's run.

**Both kinds of bet.** Typical odds are the median of the bookmakers without Pinnacle, 1.25 to 1.90. Half lines only.
One bet per match in each pool, the one furthest above break-even. Break-even means chance × typical odds = 1.

**Card bets.** Over total cards (bet 80).
- *Strictness* = the sum, over the referee's last 60 matches, of cards minus the competition's average (its last 400
  matches; 4.3 with fewer than 40), divided by (matches + 25). At least 10 matches. Yellow 1, red 2.
- *Market chance* = each bookmaker's Over and Under with the margin removed in proportion, averaged, without Pinnacle.
- *Chance*: log-odds of the market chance + 0.1321 + 0.5345 × strictness. Kept at break-even or better.

**Other bets.** Result, double chance, goals, team goals, first-half goals and handicap (bets 1, 12, 5, 16, 17, 6, 4).
- *Market chance* = the middle of Pinnacle's fair chance and the other bookmakers' average fair chance (power method).
  Pinnacle and at least four others must price it. Odds 15% or more above Pinnacle's fair price are dropped.
- *Run* for each side = its own scoring plus the opponent's conceding, each the sum over the last 15 matches of goals
  minus the competition's average (its last 300), divided by (matches + 6). The same for shots on target.
- Each side's expected goals, read from the market's result and over 2.5 chances, are multiplied by
  exp(−0.0575 × goals run + 0.0102 × shots-on-target run). First-half goals use 45% of them.
- *Chance*: the market chance, moved in log-odds by the change that makes on the scoreline grid. Kept from 1% below
  break-even.

**Parlays.** Each uses different matches and exactly one card bet. The other bets come from the ten likeliest.

| Kind | Bets | At least above break-even | Most a day |
|---|---|---|---|
| Mixed double | 1 card + 1 other | 2% | 3 |
| Mixed treble | 1 card + 2 others | 3% | 2 |

Likeliest first. No match twice within a kind. A double and a treble may share bets, and the data says so. "Good at" is
the lowest odds that still clear the minimum, rounded up to two decimals. No parlays is a normal answer.

## Evidence, and how far to trust it

At typical morning odds, 9 October to 28 December, 1,310 matches, 65 match days:

| Kind | Parlays | Won | Expected to win | Odds | Expected return | Return | Likely range |
|---|---|---|---|---|---|---|---|
| Mixed double | 106 | 50.0% | 47.1% | 2.28 | +5.6% | +12.2% | −8.3% to +33.1% |
| Mixed treble | 63 | 38.1% | 33.3% | 3.32 | +6.4% | +24.5% | −16.6% to +71.9% |

- Many ideas were tried the same day, and the 1% limit was set after seeing this season. New matches will do worse.
- The card adjustment was judged on each month with weights from the other two. The weights above use all three.
- About half of the card bets had one bookmaker's price as the typical price.
- **Counting cards.** Betano, Superbet and Unibet count as Spix does: yellow 1, red 2, at most 3 a player, nobody off the
  pitch (xbets.ro, Newsweek România). Betfair counts a red as 1. Bet365, 1xBet and Pinnacle are not confirmed: their
  rules pages could not be read. With a red as 1, the doubles returned about +6% in the test.
- **Where the count comes from:** match events, for players who played. API-Football's player statistics leave out the
  yellow before a second-yellow red (86 matches of 1,308), and the events alone include staff and unused substitutes.
  The first test used the statistics; these figures use the right count.

## How it runs

- **When.** Once a day, straight after the first hourly schedule job (`sync-schedule`) that ends after 11:00 Romanian
  time. That job locks the database, so this starts only once the lock is released. For
  matches kicking off at least 30 minutes later. It is best effort: a failure is logged and never fails the job. No new
  server unit, API request, `.env` line or switch.
- **What it reads.** Odds from the archive (every 3 hours), read only. Matches, referees and team statistics from
  `platform.db`, in one short read inside `read_gate()`. While the refresh writes, it waits for the next hourly run. A
  day it cannot finish by 14:00 is recorded as missed, never filled in later.
- **What it writes.** Its own file, `Index/mixed_parlays.sqlite3`: every bet in both pools, every parlay, the rule version, the
  odds time, and for each match whether the referee was named by then. Published rows are never changed.
- **Results.** The daily refresh grades them after `market_results_file`. Cards are counted from the match
  events, for players who played. A match postponed or moved to
  another day drops out and the odds are worked out again.
- **Later odds.** The same step notes the typical odds about three hours after publishing and at the first kickoff, from
  odds archived since publishing. When the archive did not see a match again, that is noted and left out of the bar.
- **Backed up** every night with `platform.db` (04:30, the newest seven copies kept).
- **No published pick moves:** Spix's picks and Value are untouched.

New code: `services/mixed_parlays.py` (rules, pure), `services/mixed_parlays_store.py` (file, daily run, grading),
`services/mixed_parlays_view.py` with `routers/parlays.py` (what the site shows) and a report,
`python -m Scripts.ops.mixed_parlays_report`.

## Checks before the release (both passed, 29 Dec)

1. **Replay.** The production code must give the same parlays (106 doubles and 63 trebles, before D172) from the stored odds, using the test's
   month-by-month card weights. Two known differences are allowed and listed: referee names are matched with the Research
   Area's key, and any match whose statistics changed since.
2. **One final exam for scoring runs.** Seasons 2023–2025 have never been used to choose these rules. One run, no
   changes afterwards. Pass: the goals-run effect is negative with its whole 95% range below zero. If it fails, the other bets
   lose their reason and the design comes back to the owner. The card rule cannot be examined there (no card odds).

## Watching it once members see it

There is no trial, so the rules are not proven when members first see them. `python -m Scripts.ops.mixed_parlays_report`
reads the record against bars set beforehand. It gives no verdict before eight weeks and 200 card bets: reading it weekly
and acting on a good or bad week would make the bars worthless.

- **Card bets won at least 3 points more often than the market chance.** The rules predict about 6. The bar is half of
  that. With 200 bets, luck gives about a 1 in 6 chance of missing it when the rule is right, and about a 1 in 5
  chance of passing it when the rule is worthless.
- **The referee was named in time** for at least 80% of the matches with card odds.
- **Typical odds held:** about three hours later, at least three quarters of the parlays still meet break-even.
- **Parlay returns are shown but do not decide.** About 70 doubles is too few to prove or disprove 5%.

The report goes to the owner then. If card bets are at the market chance or below over any 200 in a row, the owner is told
and the recommendation is to take the tab down. Card weights change only as a new version. Way back: the frontend hides
the tab, or the release is rolled back (D159); there is no switch (owner, 29 Dec).

## The data for the frontend (`parlays.v1`, built 29 Dec)

`GET /api/parlays` is today's (Romanian day), `?date=2026-12-30` another day, `?event_id=1557532` the parlays one match is in,
for its card. Public, like the match cards' other picks. Kept for a minute; 503 with `Retry-After` while the daily refresh
writes, unless the matches are already known.
The tab's two weeks in one answer, with the replayed days of 16 to 29 December: `GET /api/parlays/recent` (D178).
A real answer (7 Dec): `docs/superpowers/specs/2026-12-29-mixed-parlays-sample.json`.

```
{"schema_version": "parlays.v1", "date", "day_status", "published_at", "matches", "previous", "next",
 "cards_count": {"yellow": 1, "red": 2, "most": 3},
 "parlays": [{"id", "kind": "mixed_double" | "mixed_treble", "status", "chance", "typical_odds", "typical_now",
   "odds_seen_at", "good_at", "settled_odds", "bets": [{"event_id", "league", "kickoff", "home", "away", "home_logo",
     "away_logo", "market", "side", "line", "label", "chance", "typical_odds", "result", "score", "cards", "also_in": [parlay ids],
     "reason": {"kind": "strict_referee", "referee", "referee_key", "average", "league_average", "matches"}
             | {"kind": "scoring_run", "team": "home" | "away", "about": "scored" | "conceded", "scored", "conceded",
                "league_average", "matches"}}]}]}
```

- `day_status`: `not_yet` (picked after 11:00), `published`, `nothing` (nothing good enough today), `missed`, `no_record`.
- `matches`: how many matches there were to pick from, still to start when the day was picked; 0 is a day without any,
  null is unknown (not picked yet, missed, no record, or a replayed day).
- `previous` and `next`: the nearest days with parlays, for browsing the record.
- `status`: `open`, `odds_dropped` (as last seen, below what makes it good, or no longer offered), `started`, `won`, `lost`,
  `void`, `ungraded` (a match went to extra time, and no 90-minute score is stored).
- `typical_odds` as published, `typical_now` as last archived; only an open parlay has a `typical_now`.
- `result` per bet: `won`, `lost`, `void` or null. **Shown soon after each match ends**, from the live
  feed; `provisional: true` on a parlay settled that way, until the next morning's record confirms it.
- `reason.referee` is the referee's name; `average` compares each past match with its own league, so a referee who changed
  leagues is described correctly.
- `market`, `side`, `line` are the slip's own, and `label` is the card's own wording.
- Words follow the identity: "about" on the total, the chance once ("about 1 in 2"), no profit claims, 18+ and help line.

## Left to the builder

File layout, table columns, function names, log wording, and how the scoreline grid is searched, as long as the replay
matches.

## Found on the way, separate from this

Spix's stored card totals included coaches and unused substitutes. Fixed on its own in D172, and the parlays use that same
count. It differs from the one behind the figures above in 17 of 1,308 matches, where the feed booked a real player it
could not name; the replay's figures are taken again with D172's count before the comparison.
