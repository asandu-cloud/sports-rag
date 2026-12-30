# Parlays, version 2: the strongest signals decide: design (D179, backend)

**Status:** approved by the owner, 30 Dec 2026 ("i agree, build it"). Plan: `docs/superpowers/plans/2026-12-30-parlays-v2.md`. The
owner asked for more signals ("they are kind of trivial"), then chose the direction: "choose based on who has the
strongest signal ... there can be more markets included, based on the signals", and said to write this design.

## Goals

- Parlays that differ from day to day: winners, handicaps, goals and cards, whichever has the strongest signal.
- Better value than today, at typical odds, with no bookmaker named.
- A reason on every bet that a casual bettor can read and disagree with.

**Not in this:** corners, both teams to score, second-half bets, same-match parlays, injury news. **It would be a failure if**
the way signals are measured drifted from week to week, so that nobody could tell whether it works.

## Approaches

- **A. A fixed shape,** such as one winner and one card bet. Easy to explain; leaves good bets out on many days.
- **B. One pool, likeliest first.** Wins most often (49% of doubles); mostly Under goals, and less value (+5.0% expected).
- **C. One pool, strongest signal first (chosen).** Twice the value of today's doubles (+9.4% expected against +5.0% to +5.5%)
  and more varied; wins less often (43% in the test, 37% expected). Trebles stay likeliest first, because the strongest-first
  trebles won 26% and once lost 13 in a row.

## The signals

1. **Strict referees: exactly as today** (Over cards, same weights, same limits). Adding the teams' own cards and fouls did not
   improve it.
2. **The odds overreact to form.** Eleven signals replace today's single scoring run, which is the same effect measured one way.
   They move each side's expected goals; the scoreline grid turns that into every bet's chance, as today.

Each side's expected goals are multiplied by exp(sum of weight x (value - usual)), the sum held between -0.4 and +0.4. "Per 15"
is the sum over the last 15 matches divided by 19, from 4 matches; the last 5 likewise, divided by 9. A missing value counts as usual.

| Signal | What it is | Usual | Weight |
|---|---|---|---|
| Points | Points a match over the last 15 (from 10) | 1.3838 | -0.00645 |
| Opponent's points | The same for the opponent | 1.3838 | +0.01606 |
| Winning streak | Wins in a row | 0.7028 | -0.00400 |
| Scoreless run | Matches in a row without a goal | 0.3850 | +0.01327 |
| Finishing, 15 | Goals minus 0.31 x shots on target, per 15 | 0.0097 | -0.05353 |
| Finishing, 5 | The same, per 5 | 0.0082 | +0.01680 |
| Opponent's keeping, 15 | Goals let in minus 0.31 x shots on target faced, per 15 | 0.0059 | +0.00248 |
| Opponent's keeping, 5 | The same, per 5 | 0.0069 | -0.04545 |
| Short rest | Three days or fewer since the last match (1 or 0) | 0.1112 | +0.02122 |
| Opponent's short rest | The same for the opponent | 0.1112 | -0.03942 |
| Nothing to play for | Place between 35% and 70% of the table, with over 85% of the league season played (1 or 0) | 0.0485 | +0.07079 |

Matches of every competition count, except for the last signal, which is the league table's. Only earlier days count.

## The rules, version `parlays.v2` (frozen on approval)

- **Cards:** as `parlays.v1`: Over total cards, typical odds 1.25 to 1.90, break-even or better.
- **Goals, team goals, first-half goals, results, double chance, handicaps:** typical odds 1.25 to **2.60** (today 1.90), from 1%
  below break-even. Pinnacle and four others must price it, and odds 15% above Pinnacle's fair price are dropped, as today.
- **One pool.** One bet per match and pool, the one furthest above break-even. Different matches in a parlay, and **at most one
  card bet**; none is required.
- **Doubles, up to 3 a day:** at least 2% above break-even, best value first, from the 18 best-valued bets.
- **Trebles, up to 2 a day:** at least 3% above break-even, likeliest first, from the 18 likeliest bets.
- No match twice within a kind. "Good at", typical odds, the morning run and the results work as today.

## Evidence, and how far to trust it

**On older seasons (goals at the average odds; each season judged on the ones before it).** The eleven signals improved the odds'
expected goals in 5 of 7 seasons, 2016 to 2022; on unseen seasons the model is right in direction (t = 6.9) but a little too sure of
itself: about four fifths of the move it predicts turns up. Before the last signal was added, the other ten found 987 bets at
1.25 to 1.90 and break-even or better, against 245 for today's rule, returning +3.0% [-2.5, +8.3].

**This season, morning odds, 9 October to 28 December,** with the weights above, which never saw this season:

| | Made | Won | Expected to win | Odds | Expected return | Return | Likely range |
|---|---|---|---|---|---|---|---|
| Doubles | 127 | 43.3% | 36.8% | 3.06 | +9.4% | +30.4% | +1.2% to +58.8% |
| Trebles | 82 | 36.6% | 33.7% | 3.39 | +6.1% | +8.7% | -26.2% to +44.6% |

Of the doubles, 54% paired a winner or handicap with cards and 41% goals with cards. The longest losing runs were 10 and 8.

- **Expect less.** Over 400 signals and checks were tried on these data; the eleven were chosen on the same old seasons they were
  measured on, and the choice between B and C was made on this season. Half the expected return is a sober guess.
- **Losing spells are longer than today's.** With about 47 doubles a month, roughly 1 month in 3 ends behind even if +9% is right.
- The spring signal has never been seen on Spix's own odds; it first acts in April.
- Old seasons hold league matches only, so rest and form were learned without cups.

**Corrected while planning (30 Dec, after the approval).** The test behind the table above differed from this design in three ways. It
counted rest in hours (Wednesday night to Sunday afternoon was "three days"), while the weights were learned on calendar days;
it let in bets Pinnacle does not price; and its card bets were from before cards were counted right (D172). The design stands, chosen for those reasons and not for the returns. Tested as designed:

| | Made | Won | Expected to win | Odds | Expected return | Return | Likely range | Longest losing run |
|---|---|---|---|---|---|---|---|---|
| Doubles | 123 | 39.8% | 36.6% | 3.06 | +8.8% | +19.4% | -5.5% to +46.3% | 6 |
| Trebles | 83 | 37.3% | 33.0% | 3.43 | +5.9% | +12.7% | -21.2% to +46.6% | 8 |

What is expected barely moves; the doubles' return falls by a third, and its range now includes zero. That is how little 80 days can prove.

## Before it goes live

1. **The exam.** One run on seasons 2023 to 2025, everything above fixed first. Pass: the model's own move, fitted against what
   happened beyond the average odds, has a slope whose 95% range is wholly above zero. Reported beside it, for the owner: how today's
   rule does on the same matches, and the bets' returns. Those seasons were opened once, on 29 Dec, for today's scoring run; none of
   these signals or weights was chosen on them. If it fails, `parlays.v1` stays and this design comes back to the owner.
2. **The replay.** The production code must give this season's 123 doubles and 83 trebles (the test as designed) from the stored
   odds, every difference explained.

## Changing over

- `parlays.v2` is recorded from the first morning run after its release, and is what the site shows from that day. Days already
  published keep their parlays: the page shows each day's own version.
- **`parlays.v1` keeps being recorded, shown nowhere,** so the two can be compared on the same days. The report reads each version
  apart; the eight weeks and 200 card bets start again for version 2.
- No switch, `.env` line, migration or new server job. Way back: roll the release back (D159); the next morning runs version 1.

## What the page needs (frontend)

`parlays.v1`'s shape stays. A bet's `reason` gets new kinds beside `strict_referee`, the strongest signal behind that bet, and
`also` with the second strongest or null:

| `kind` | Example of what it can say | Numbers |
|---|---|---|
| `form` | "Leeds won their last 5; the odds expect too much more" | `points`, `matches`, `win_streak` |
| `scoreless` | "Wolves have not scored in 3 matches; the odds expect too little" | `matches_without_goal` |
| `finishing` | "Brighton scored 9 from shots worth 6" | `goals`, `shots_on_target`, `usual_goals`, `matches` |
| `keeping` | "Everton let in 9 from shots worth 6" | the same, let in |
| `rest` | "Napoli played three days ago" | `days` |
| `nothing_to_play_for` | "Celta are mid-table with little left to play for" | `place`, `teams` |

Each carries `team` ("home" or "away") and `raises` ("goals" or "fewer_goals"), the way it moves the match's goals, or
one side's when the bet is about that side's. When no signal backs a bet the kind is `price`. The strongest signal is
the one whose removal would change the bet's chance most; the two of finishing count as one, as do keeping, rest and form. A reason never names one that pushes against the bet.

## Left to the builder

File layout, names, and how the table before each match is worked out, as long as the replay matches.
