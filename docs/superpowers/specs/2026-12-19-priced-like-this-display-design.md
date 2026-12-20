# Priced like this display: design (D160)

Owner approved the look on 19 Dec 2026 ("a ok, good. i approve this"), from the mockup
https://claude.ai/artifact/C49zmehUx9vGmYFuCnzC3X (version 2, in the plain-wording look). This is step 5 of D156's
rollout (spec `2026-12-16-spix-picks-design.md`, sections 5.5 and 5.6): the frontend builds the display for
`pick-evidence.v2`. Its words come from the plain wording design (`2026-12-17-plain-wording-design.md`, the v2
section, approved 17 Dec, D157). Backend confirmed the payload reading on 19 Dec.

## Why

Today's rows (`pick-evidence.v1`) count how often a bet won in matches where the teams' win odds were alike. A short
price wins often, so almost every pick reads as a yes. Priced like this compares each pick with past matches where
the same bet was priced like tonight, and says whether it came in more often than the price said. It is an honest
comparison with the price, not a claim that Spix's picks do better: the study failed (D156), and the owner chose to
show it anyway.

## Goals and non-goals

- Goal: a match page card with `pick-evidence.v2` shows each Most likely pick's own rows, judged against the price,
  as in the mockup. A card with `pick-evidence.v1` (the live switch `on`) looks exactly as it does today.
- Goal: the owner can see it before the switch, through a link-only sample like D84's (`?preview=priced`).
- Non-goal: any backend or payload change; the `combined` reading (it is for the picker); the odds form of the range;
  the new markets' own display (D158), beyond not breaking on them.
- Anti-goal: anything that reads as a promise. The words say what past matches did.

## What a card shows (v2)

- Chance line as today: "72% chance" and the i.
- One sentence from the rows' states (plain wording design, v2 table), in this order:
  - all back it: "Past matches back this bet."
  - all against it: "Past matches went against this bet."
  - none backs it and none goes against: "Past matches went about as the price said."
  - one backs it, none against: "<row name> back this bet." (for example "Getafe's past matches back this bet.")
  - one against, none backs it: "<row name> went against this bet."
  - more back it than go against: "Most past matches back this bet."
  - more go against it: "Most past matches went against this bet."
  - as many each way: "Past matches point both ways."
  - a state other than the three known: the backend's `verdict` as it comes.
- The `detail` line when it is a non-empty string.
- Heading "How often it came in at this price", right side "Came in".
- Each row: name ("Villarreal's past matches", "Similar LaLiga matches", "Similar league matches" without a league),
  its tag ("Backs it" lime, "As priced" quiet text, "Against it" amber), "12 matches at 60–68%" (chances, owner's
  choice by default; one figure when both ends round the same), the count "11 of 12" with "price said 7.7", and a bar
  with a short upright mark where the price said. A row opens its sheet.
- A legend under the Most likely heading when any pick has v2 rows: "came in", "what the price said", "Backs it: beat
  the price by more than luck", "Against it: fell short by more than luck".
- A pick on a v2 card without rows: "Not enough past matches priced like this yet." and, for a corners pick, "Corners
  prices go back only to 9 Oct." (backend, 19 Dec).

## The sheet (v2)

- Label "Evidence for <pick>", title "<row name> at this price".
- "<Team>'s league matches since August 2024 where this bet was priced closest to this match's chance of 70%. In
  these matches it was priced at 69–71%." The league row reads "<League> matches since …". The start is the pick's own
  `evidence.since` when present, else the card's; a corners pick starts no earlier than 9 Oct 2026 and shows the day.
- "This bet came in 9 times out of 12: <means>. The price said about 8.4." (`means` may be null or "").
- One line by state: more than the price said by more than luck / fewer than the price said by more than luck / "That
  is about what the price said."
- Table: date, match (team rows from the team's side: "v Burnley", "at Leeds"), chance, the number behind the result
  (goals, corners or the score; none for markets outside today's five), and "Came in?". A footer adds the chances.

## The Fixtures tab

It gets only the backend's sentence. Under v2 the new string "In line with the price." maps to "Past matches went
about as the price said."; the other v2 strings are v1's and keep their D157 mapping *(builder's call: the Fixtures
tab has no states, so its one-row case reads "Some past matches back this bet.")*.

## Approaches considered

1. Branch inside today's v1 functions. Rejected: v1 and v2 differ in where groups live (shared vs per pick), what a
   row shows and what the sheet shows; one function per version keeps the live path untouched.
2. **Separate v2 reader, row and sheet, chosen by `block.evidence.version`** (chosen). v1 code does not change, so
   the live switch is unchanged by construction.
3. Ask backend for display-ready strings. Rejected: the words are the frontend's, already approved.

## Payload (confirmed by backend, 19 Dec)

`block.evidence = {version: "pick-evidence.v2", since, competition, alpha}`, absent when no pick has groups.
`most_likely[i].evidence = {verdict, detail, groups, combined}` (and, for new markets later, `since`). Each group:
`{key: home|away|league, team|null, won, of, expected, state, chance_from, chance_to, means, matches}`, in that order,
2 or 3 groups. Each match: `{date, season, competition, home, away, home_goals, away_goals, corners, venue (team
groups, "H"|"A"), chance (3 decimals), won: bool}`, newest first. New-market picks (D158, behind `SPIX_NEW_MARKETS`)
carry `detail` and `means` as null and no stat.

## Left to the builder

Class names (checked against every stylesheet and script first), the exact CSS, the tests' fixtures, and the
preview's JSON (written by backend's production code, copied into `static/preview/`).
