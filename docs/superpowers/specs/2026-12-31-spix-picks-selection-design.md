# Spix's picks: chosen by price, with a reason: design (D181, backend)

**Status:** draft for the owner, 31 Dec 2026. Nothing is built until it is approved. The owner said yes to writing it on the figures
of 31 Dec 00:20; the replay below, made while writing, is less favourable. Read "What it is worth" first.

## Why

Owner, 28 Dec: "there has to be some sort of judgement going into how Spix Picks is selected, rather than the current design which
brings nothing to the user as it is only the picks with the lowest possible odds over 1.3". 29 Dec: "improve the high volume spix
picks, the one with 2-3 picks a game".

## What it is worth

Replay on this season's 1,020 domestic matches, 9 Oct to 28 Dec, morning odds, cards settled as since D172. The replay the owner
saw first left out the owner's own rule that a pick must be able to show Priced like this (D162). With it:

| Rule | A match | Won | Odds | Return | Given up to the bookmaker |
|---|---|---|---|---|---|
| **The site today** (likeliest, Priced like this) | 2.98 | 67.7% | 1.41 | -4.8% [-6.8, -2.9] | 4.3% |
| **This design** (Priced like this kept) | 2.00 | 64.0% | 1.53 | -3.4% [-7.5, +0.3] | 3.6% |
| This design without Priced like this | 2.06 | 63.6% | 1.55 | -2.5% [-6.5, +1.5] | 3.3% |

- **Better by 1.4 points, and that could be luck** [-3.2, +5.7]. What is sure is smaller: the prices give up 3.6% instead of 4.3%.
- **It is not a profit**, and nothing on the site may suggest one.
- **The gain for members is the reason and the price**, not the return: about 6 in 10 picks have a signal behind them.
- **The "Spix's strongest" mark is dropped.** The fairly priced picks returned -2.8% [-8.8, +2.9] here, no better than the rest that
  can be told from luck. A mark would promise what the numbers do not show.
- At least one pick wins in 84% of matches against 97% today, because there are two and not three. All of them win in 44% against 32%.

## Goals

- Two picks on nearly every domestic match (99% in the replay), a third only when it is fairly priced.
- Every pick says why it is there, and from which odds it is worth taking.
- The same picks everywhere: match page, board, Fixtures and Live tabs, Telegram tracker, wins reel, scorecard, owner dashboard.

**Not in this:** Value and Best bets at higher odds, the parlays, European cups, player bets, new data requests. **It would be a
failure if** a pick's reason argued against its own bet, or the reel graded a pick members never saw.

## Approaches

- **A. Fairest price only.** Simplest, and returned the same (-3.4%). Its only reason is "the price", on every pick.
- **B. Price and signals (chosen).** The same return, and a football reason on most picks. Uses what the parlays already have.
- **C. Only fairly priced bets.** The least given up, but one pick a match and none on 4 in 10 matches. The owner needs volume.

## The rule, `SPIX_BEST_BETS=reasoned` (frozen on approval)

1. **Candidates.** Every half-line option of the read's markets, typical odds 1.30 to 1.90, that Pinnacle also prices; total cards may
   go without Pinnacle. Both teams to score, second-half bets and single-team cards have no Pinnacle price, so they are not picked.
2. **Market chance.** The middle of Pinnacle's fair chance and the other bookmakers' average fair chance (power method; double
   chance from Pinnacle's result prices). Total cards: as the parlays do, the others' average.
3. **Spix's chance.** Goals, team goals, first-half goals, result, double chance and handicap: moved by the parlays' eleven signals
   (D179), same weights. Total cards: moved by the referee only when strictness is above 0.25 (about 0.35 cards above the league,
   D182). Corners and card handicaps: the market chance.
4. **Floor.** Spix's chance at least 50%.
5. **Order.** Spix's chance x typical odds, best first; ties to the likelier.
6. **Keep** a bet that is from a family not used yet, can win together with those kept, is not the same bet twice, and can show Priced
   like this (D162).
7. **The first two are kept whatever their value; the third only from 2% below break-even.**

## What a pick carries

Additive fields in `recommendations.v1`, on each pick:

- `reason`: the parlays' kinds and fields unchanged (`strict_referee`, `form`, `scoreless`, `finishing`, `keeping`, `rest`,
  `nothing_to_play_for`, `price`), so the frontend can reuse D180's words. `price` when no signal pushes towards the bet.
- `good_at`: the lowest odds at which the bet breaks even at Spix's chance, rounded up. **Most picks' typical odds will be a little
  under it.** That is honest and it is Spix's promise ("know the real odds, never overpay"): a member sees when to look for a better
  price. No bookmaker is named.

The data key stays `most_likely`. The words, and where the two fields go on the card, are the frontend's, under its own number.

## How it works

- **The signals are worked out once a day** by a new step of the daily refresh, `pick_signals_file`, for the matches of the next five
  days, and written to `Index/pick_signals.sqlite3`: each match's signals, and each referee's strictness, because referees are often
  named after the morning. It reads the matches as the parlays' run does, and makes no request.
- **The worker stores them in the read** (`context.pick_signals`). A card is rebuilt each time it is served, so the read must hold
  everything the rule needs. Then the reel and the dashboard grade the picks that were shown.
- **One chooser.** `recommendations.block` gets the third rule beside `likeliest` and `fairest`. A read uses the rule it recorded, so
  matches already read keep their picks. Explore's "Spix's pick" mark follows the list, as since D164.
- **Picks can change before kickoff,** as today: reads start four days ahead and follow the odds.
- **When something is missing:** no signals file, or a match not in it: market chances and reason `price`. Referee unknown: cards at the
  market chance. No Pinnacle on a match: no picks but total cards, and the card says why with a new gap, `no_reference`. Priced
  like this unreadable: as today, empty.
- **Hidden record first.** `shadow_picks` already writes what candidate rules would pick on every read. The rule joins it with the
  first release, so there is a comparison on new matches before and after the switch.

## Checks before it can go live

1. The production rule gives the replay's picks from the same stored odds; every difference is explained.
2. Golden snapshots unchanged with the switch as it is today.
3. On the server's current reads: how many matches get 0, 1, 2 and 3 picks, how many have a reason other than `price`, the card's build
   time (at most 10 ms more), and the refresh step's time.
4. No reason argues against its bet, over every pick of the replay.

## Release and way back

Two steps, each with the owner's OK: the code with the switch unchanged, then `SPIX_BEST_BETS=reasoned` in the server's `.env` (the owner)
and a restart. The frontend's words go out before the switch. Way back: `SPIX_BEST_BETS=likeliest` and a restart; reads already made
keep their picks.

**After eight weeks** the scorecard compares it with today's rule on the same matches. If it returns less than today's rule did, the
backend recommends switching back.

## Decisions for the owner

1. **Build it, knowing the gain may be about one point?** Recommended, for the reasons and the price, not for the return.
2. **Keep Priced like this as a condition?** Recommended: yes. Dropping it returned 1 point more in the replay, within luck, and
   about 1 pick in 10 or more would then show no past matches.
3. **Two picks instead of three on most matches.** Three every time means a worse-priced third.
4. **Show `good_at` on every pick,** although typical odds are usually a little under it. Recommended.

Calls made by the backend: the name `reasoned`, the refresh step and its file, the gap `no_reference`, the eight-week comparison.
Evidence: `Research/picks-signals-2026-12-31/` (`picks.py`, `priced.py`, `out.txt`, `priced.txt`).
