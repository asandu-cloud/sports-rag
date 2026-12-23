# New markets and the fairest picks — design (D158)

Owner decisions 17 Dec 2026, in conversation with the backend session. This design follows phase 0 of Spix's picks
(D156, `docs/superpowers/specs/2026-12-16-spix-picks-design.md` section 6, which said phase 1's design would follow).

## 1. Revert point (read this first)

Everything here can be undone back to how Spix stood on **17 Dec 2026**, before this work:

| What | Value at the revert point |
|---|---|
| `main` | `a396c95` (status after D157) |
| Live release | `fe89520`, tag `prod-2026-12-17-0100` |
| Picks rule | `SPIX_BEST_BETS=likeliest` (Most likely = the likeliest options) |
| Markets on the card | result, goals, both teams to score, handicap (every half line, ±0.5 included), total corners |
| Engine switches | as `engine_switches.snapshot()` reports them on the server on 17 Dec; none is changed by this work until the owner's go |

How to go back, from fastest to fullest:

1. **Switches only (minutes, a website restart):** `SPIX_BEST_BETS=likeliest` and `SPIX_NEW_MARKETS=off` in the
   server's `.env`. The card is then exactly as on 17 Dec. A card already shown keeps the bets it showed, because each
   read records the switches it was made with (as D129 already does).
2. **Code (a release):** `deploy/rollback.sh prod-2026-12-17-0100`, or `git revert` of the D158 merge on `main` and a
   release. Every task has its own Start and Done commit, so any one task can be reverted alone.
3. **Data:** this work writes no table in `platform.db`. New files under `Index/` are listed in section 9; deleting
   them is safe.

## 2. What the owner decided (17 Dec)

- **The new markets.** Every market looked at on 17 Dec except draw no bet joins the options:
  - total cards (already priced in every read, kept off the card since D61);
  - team goals (home, away) and team corners (home, away);
  - the corners handicap;
  - first-half and second-half goals over/under;
  - first-half and second-half result;
  - first-half handicap;
  - both teams to score, first half and second half;
  - team goals in each half (home and away, first and second half);
  - highest-scoring half.
- **Double chance replaces the ±0.5 handicap.** "Arsenal or draw" is shown as double chance; the handicap stepper
  keeps every other line and drops ±0.5. (The −0.5 side is "Arsenal to win", which the result market already shows.)
  Owner: "It's the same bet."
- **Draw no bet is out.** Owner: "that one I don't want".
- **The fairest rule goes live** (D129): bets priced 1.30 to under 2.00 where the bookmaker keeps at most 6 in 100,
  now chosen from the wider list.
- **All at once, no stage weeks.** Owner: "let's remove stage weeks. I want to move much faster than we have ... let's
  just do it all at once. If it doesn't work out, we can just go back to the version that was before this." The owner
  confirmed it to the orchestrator the same day (D159): the stage rule (D26, D29) is dropped, and pick changes may go
  live together, each with the owner's OK on the release and on any switch change, and with the way back written down
  first. Section 1 is that way back. Flipping `SPIX_BEST_BETS=fairest` stays the owner's call, made at release time.
- **Testing goes on beside it, not before it:** a Spix model bench for the new markets, and an OddsPapi backfill for
  Priced like this (section 8).
- **The list changed on 21 Dec (owner, relayed by the orchestrator).** Out: team goals in each half (105–108), the
  highest-scoring half (11), both teams to score in either half (34, 35) and the first-half handicap (19). In: the
  cards handicap (81) and each team's cards (82, 83). "Both teams to score in any half" was looked at and dropped:
  BTTS stays full time only. Bet 79 (the cards European handicap, one bookmaker) stays out. That makes 14 new markets,
  19 in the wide list. Plan: `docs/superpowers/plans/2026-12-21-new-markets-list-change.md`.

## 3. Goals, non-goals, anti-goals

**Goals**
- A bettor can build from every market people commonly bet on a football match, each with the same honest number:
  the bookmakers' combined chance and the price.
- Most likely shows the fairest bets across all those markets, not only the five.
- One release, with a one-line way back.

**Non-goals**
- Player markets (they wait for the owner's February decision on player prices).
- Team cards, clean sheet, win to nil, team to score, odd/even, result plus both teams to score, result plus total
  goals, half-time/full-time, first-half correct score, first-half corners (too few bookmakers, a combination the slip
  already builds, a long shot, or a result we cannot grade).
- Value picks are unchanged (still waiting on OddsPapi's pre-kickoff prices, D142).
- No Spix model chooses or prices anything in this release.

**Anti-goals (a failure even if it works)**
- The same bet twice under two names (double chance and +0.5 handicap; first-half over 0.5 goals and "a goal in the
  first half").
- A chance shown from one bookmaker alone. A market needs at least 2 bookmakers (`fair_prices.MIN_BOOKS`) to show a
  chance, and is left out otherwise.
- A pick or an Add on a market we cannot grade. Every new market is graded by `market_results` (phase 0) before it
  is shown.
- A slower board. The Saturday board stays near today's 3.9 s (D148).

## 4. Constraints

- `platform.db` is read only inside `data_access()` or `read_gate()`; nothing here writes to it.
- The golden check stays "no changes across 54 fixtures" with the switches written inline at their defaults: with
  `SPIX_NEW_MARKETS` off and `SPIX_BEST_BETS=likeliest`, nothing published moves.
- No extra API-Football requests: the read's odds call already returns every market (bet ids below). The odds
  archive and the price table already store them.
- Public copy: "statistical models", no tipster words, 18+ and help lines, never a push to bet more.
- The frontend owns the screens (`Scripts/web_app/static`); the backend owns `recommendations.v1` and asks for
  nothing the frontend has not agreed. Mockups with real matches come before any front-end change.

## 5. Approaches considered

- **A. The read keeps the new markets' prices; they show in "Explore the match" at once (chosen).** Every option
  shares one "prices as of" time with the rest of the card.
- **B. Price the new markets from the odds archive when the card is built.** Leaves the read alone, but only 24% of
  matches have an archived update within an hour of kickoff and 27% are over 12 hours old, so the new options would
  be older than the rest of the card. Dropped.
- **C. Test first, show later.** Members wait weeks for numbers testing would not change: the chance is the
  bookmakers' own. Dropped.

Within A, the owner chose to release the markets, double chance and the fairest picks together rather than one per
week.

## 6. The markets

API-Football bet ids (pre-match `/odds`), with what phase 0's price table measured on 1,165 matches (Oct–Dec 2026):
share of matches with at least 3 bookmakers, median bookmakers, and the median the bookmaker keeps.

| Market | Bet id | Read today | Matches | Books | Keeps |
|---|---|---|---|---|---|
| Total cards | 80 | kept, not shown | 60% | 4 | 6.9% |
| Team goals home / away | 16 / 17 | fetched, dropped | 100% | 7 | 7.1% |
| Team corners home / away | 57 / 58 | fetched, dropped | 94% | 5 | 8.6% |
| Corners handicap | 56 | not fetched | 89% | 5 | 8.9% |
| First-half goals | 6 | not fetched | 100% | 9 | 6.7% |
| Second-half goals | 26 | not fetched | 99% | 5 | 6.8% |
| First-half result | 13 | not fetched | 100% | 9 | 9.1% |
| Second-half result | 3 | not fetched | 99% | 5 | 10.4% |
| Double chance | 12 | not fetched | 99% | 8 | 6.1% (three-way) |
| Cards handicap (21 Dec) | 81 | not fetched | 56% | 3 | 7.1% |
| Team cards home / away (21 Dec) | 82 / 83 | not fetched | 0% | 2 | 7.0% |

The three card markets were measured on the price table of 21 Dec (1,268 matches, 1,197 with card prices). The wide
list needs two bookmakers on both sides of a half line, which the cards handicap meets on 786 matches (66%), home and
away team cards on 714 and 713 (60%), and all three on 695. The cards handicap's whole lines (0, ±1) are not offered,
like every other new market's.

Out since 21 Dec (measured then on 1,165 matches; they still grade where stored, but are not offered):

| Market | Bet id | Matches | Books | Keeps |
|---|---|---|---|---|
| First-half handicap | 19 | 100% | 7 | 8.1% |
| Both teams to score, first / second half | 34 / 35 | 99% | 5 | ~7% |
| Team goals first half, home / away | 105 / 106 | 99% | 4 | 8.0% |
| Team goals second half, home / away | 107 / 108 | 92% | 3 | 8.1% |
| Highest-scoring half | 11 | 99% | 4 | 10.3% |

"Not fetched" means `odds_provider._BET_ID_TO_MARKET_KEY` has no entry, so the bet is dropped when the odds come in.
Total cards keep Spix's count rule for grading (yellow 1, red 2, at most 3 per player); bookmakers' cards lines are
priced as they quote them and graded on the same events the bet tracker uses. The cards handicap and team cards are
graded on the same count (21 Dec). The published rules found for several bookmakers count cards this way; Bet365's,
Pinnacle's and Betano's own pages could not be read, and on the price table's matches without a red card the
bookmakers' fair chance on team cards and what came in agree within 1–3 points (tracker, D158, 21 Dec). The cards
handicap stores the home side's line, as the corners handicap does: "Away −0.5" means the away side gets +0.5.

**Double chance's price.** On the same matches the ±0.5 handicap's bookmakers keep a median 5.2% against double
chance's 6.1%, so "Arsenal or draw" is a little dearer from the double chance market than from the handicap. The
owner chose double chance by name; the design prices it from bet 12. (Open point 11.1.)

## 7. How it works

### 7.1 The read keeps the prices
- `odds_provider` maps the new bet ids to market keys, so the read's odds carry them. Same request, more of its
  answer kept.
- The read's market evaluation gains one result per new market family, each with its options and a fair chance from
  the bookmakers' consensus (power method, `fair_prices.METHOD`), exactly as goals and corners are priced. No Spix
  projection is attached to a new market.
- Behind `SPIX_NEW_MARKETS` (`off` by default, `on` to keep them). Off, a read is exactly as today, which is what the
  golden check pins.

### 7.2 The options (`recommendations.v1`)
- `recommendations.MARKETS` grows from five to the full list when the switch is on; each option keeps today's shape
  (market, side, line, chance, typical price, books).
- Double chance replaces ±0.5 in `spreads`: those two lines are not offered; double chance's three selections are.
- "Explore the match" shows every new market with a line stepper where it has lines (team totals, half totals,
  handicaps) and Add on every option.
- **Spix's suggestion in Explore.** For the new markets the likelier side reads "More likely", as cards do today
  (D61), until a market's suggestion has been tested. Goals, corners and result keep "Spix leans this way".
- New version string so a stored read says which list it was made with.

### 7.3 The picks (Most likely)
- `SPIX_BEST_BETS=fairest` (D129's rule, already built) chooses from the wider list: priced 1.30 to under 2.00, the
  bookmaker keeps at most 6 in 100, the fairest under 1.60, the fairest from 1.60, then the next fairest.
- **Different markets, no clashes.** The three bets come from three different market families (goals, corners,
  cards, result, handicap, both teams to score), where a half or team version belongs to its family. They can all
  win together, and never repeat a bet under two names. Builder's call: the family list above, with a test for each
  clash named in section 3.
- At least 2 picks and at most 3 per match where the rule finds them (owner, 16 Dec).
- Value is unchanged.

### 7.4 Grading and the tracker
- Results: `market_results.grade` (phase 0) already grades every bet id in section 6; checked on 144,891 grades
  against the reel's grader with none differing.
- The bet tracker (`bet_tracker_rules.MARKETS`: goals, corners, cards, btts, moneyline, spreads) learns the new
  markets, so a tracked leg on first-half goals settles at half time.
- The home page's wins reel and the owner dashboard grade the new markets with the same grader.

### 7.5 The screens (frontend branch)
- Market names in plain words: "Goals in the first half", "Arsenal's corners", "Arsenal or draw", "Arsenal's
  cards".
- Explore the match grows a section per family; the card itself keeps its design (owner, 24 Nov).
- Mockups with real matches before the build, then real-data screenshots before release.

### 7.5.1 Data for the screens (built, task 9)
The card's `recommendations` block keeps `"version": "recommendations.v1"`. A read made with `SPIX_NEW_MARKETS=on`
adds `"options_list": "wide.v1"`; without that key the block is today's, field for field, and the screens draw it as
today. A real wide block (Everton v Chelsea, 17 Oct, golden match with that day's price table) is in
`2026-12-17-new-markets-sample-block.json` beside this file; its `prices_as_of` is the check's placeholder time. It
was rebuilt on 21 Dec for the new list, with the live switches (market anchor full, power method, cards from
Pinnacle) and `SPIX_NEW_MARKETS=on` for that one call. Two bookmakers did not share a half line on that day's card
handicap or team cards, so the cards family shows total cards only. `2026-12-17-new-markets-sample-cards.json` gives
the four card markets' entries for Fulham v Brentford (12 Dec), from that match's price table, built by the block's own
functions.

- **`markets`**, in this order (`new_markets.WIDE_ORDER`); a market is listed only when it has options, except
  today's five, which always are:
  `moneyline, double_chance, goals, btts, spreads, corners, home_goals, away_goals, h1_goals, h2_goals,
  h1_moneyline, h2_moneyline, home_corners, away_corners, corners_spreads, cards, cards_spreads, home_cards,
  away_cards` (the list of 21 Dec).
- **Each market** is `{market, suggestion, options, spix_leans}`. `spix_leans` is `true` for today's five (the
  suggestion reads "Spix leans this way") and `false` for the others (it reads "More likely", as cards do since D61).
  `suggestion` is one of the options or `null`.
- **Each option** (and each suggestion and pick) is `{market, side, line, label, chance, typical_price, long_shot}`;
  a pick adds `why`. `label` is already in plain words with the team names: "Everton or draw", "Over 0.5 goals in the
  first half", "Chelsea +1.5 corners", "Everton under 1.5 goals", "Fulham over 1.5 cards", "Fulham −0.5 cards".
  `line` is `null` where the market has none.
- **Sides** by market: totals and team totals (goals, corners and cards) `over`/`under`; `double_chance`
  `home_draw`/`home_away`/`draw_away`; `h1_moneyline`, `h2_moneyline` `home`/`draw`/`away`; `corners_spreads`,
  `cards_spreads` `home`/`away` with each side's own line.
- **The cards handicap is graded exactly like the goals handicap, with cards in place of goals.** "Fulham −0.5
  cards" wins when Fulham get more cards than Brentford; "Brentford +0.5 cards" wins when Brentford get as many cards
  as Fulham or more. Only the meaning of the sides differs: the −0.5 side is the team expected to get more cards, not
  the stronger team. A screen may need a line saying so (frontend's call, with the owner).
- **On a wide read the ±0.5 handicap lines are gone** from `spreads` (double chance takes their place); a match whose
  only handicap line was ±0.5 has no `spreads` options. Whole and quarter lines never appear in a new market.
- **Market names for headings** (the block carries none; `{home}`/`{away}` are the team names):
  double_chance "Double chance"; home_goals "{home}'s goals"; away_goals "{away}'s goals"; h1_goals "Goals in the
  first half"; h2_goals "Goals in the second half"; h1_moneyline "First-half result"; h2_moneyline "Second-half
  result"; home_corners "{home}'s corners"; away_corners "{away}'s corners"; corners_spreads "Corners handicap";
  cards "Cards"; cards_spreads "Cards handicap"; home_cards "{home}'s cards"; away_cards "{away}'s cards".
  The families for Explore the match's sections are `new_markets.FAMILY`: result, goals, btts, handicap, corners,
  cards.
- **Most likely** keeps its shape and draws from every market on a wide read, one bet per family, all able to win
  together on first-half and second-half scores: with `SPIX_BEST_BETS=likeliest` the likeliest (at least 50% and
  priced 1.30 or more; owner, 23 Dec, was moneyline, double chance, goals, btts, spreads and corners), with
  `fairest` the fairest. A pick's "why" names only a figure that fits its market: none for cards or one half.
- **Size and load** (task 9, 54 golden matches): the packed read grows about 4.6 KB (median 62.2 → 66.8 KB) and the
  card builds in about 16 ms instead of 13. Every new market had options on all 54; cards on 40. (Measured on the
  list of 17 Dec; the list of 21 Dec has 5 fewer markets, so a read should grow a little less.)

### 7.6 Checks before release (a check, not a wait)
- The suite, the JS tests, and the golden check with the switches off: unchanged.
- The picks test's fresh block on the server's price table: fairest over the wider list beside likeliest and fairest
  over today's five. Reported to the owner with the release request.
- The shadow record gains a rule "fairest-wide", so its picks are kept for every read from the release on.
- A day of reads on the server with `SPIX_NEW_MARKETS=on` and the board's load time measured, before the picks switch.

## 8. Testing alongside (no live change)

1. **OddsPapi backfill.** Price histories for every covered league from 1 Jan 2026 (OddsPapi keeps nothing earlier),
   all markets, the free plan's finished-match history. Its own file under `Index/`. About 300–400 requests for match
   ids from the 250-a-month quota, spread over the turn of the month; history calls are free, at least 3 s apart.
2. **Priced like this for the new markets.** Past matches where the same bet was priced like tonight, from the price
   table plus the backfill (about a year of matches). Shown only behind `SPIX_PICK_EVIDENCE=priced`, as today.
3. **A Spix model bench for the new markets.** Fitted on football-data's 2012–2024 results (half-time score and each
   team's goals for every match; corners and cards for every match since 2017), judged against the bookmakers on
   2026. A model reaches the card only if it beats the market there, in a later design.

## 9. Switches, files and revert

| Piece | Switch | Off means |
|---|---|---|
| New markets in the read and the options | `SPIX_NEW_MARKETS` (new, default `off`) | The read and card exactly as 17 Dec |
| The fairest picks | `SPIX_BEST_BETS` (`likeliest` default, `fairest`) | Most likely as 17 Dec |
| Priced like this for the new markets | `SPIX_PICK_EVIDENCE=priced` | Unchanged live display |

New files: `Index/oddspapi_history.sqlite3` (the backfill). Shadow rule rows go into the existing
`Index/shadow_picks.sqlite3`.

The release needs two new `.env` lines on the server, added by the owner: `SPIX_NEW_MARKETS=on` and
`SPIX_BEST_BETS=fairest`, then a website restart.

## 10. Left to the builder
- Where the new market families sit in the read's evaluation and how each is named internally.
- The line range offered for each market's stepper (the half lines the bookmakers price most).
- The clash checks between families, within section 7.3's rule.
- The order of tasks, so that each Done commit leaves the suite green and the golden check unchanged.

## 11. Open points

1. **Double chance's price.** Priced from the double chance market (owner's choice). The ±0.5 handicap is about one
   point cheaper on the median match. Showing it as double chance but priced at whichever market is better is
   possible, at the cost of the bettor looking for a handicap bet at the bookmaker.
2. **The release.** One release with the owner's OK, then the owner adds the two `.env` lines (section 9) and the
   website restarts (D159).
