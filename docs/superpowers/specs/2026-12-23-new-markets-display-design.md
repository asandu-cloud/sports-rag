# New markets display: Explore the match, option A (D161)

Short design, 23 Dec 2026. Frontend branch. Refers back to D158 (`2026-12-17-new-markets-design.md`, section 7.5.1
for the data). Owner approved option A on the canvas "Explore the Match: Rounded"
(https://claude.ai/artifact/UP6TBfhqHJMjTZu4Hgk6kG, board A) on 23 Dec and asked to see it on staging.

## Intent

With `SPIX_NEW_MARKETS=on` a read lists 19 markets. Today's Explore the match would show them as 16–19 sideways tabs,
ten named in code, all saying "Spix's pick". The owner wants the wide list read as families, then the market, in a
roomier, rounded look, and wants to try it on staging before anything is released.

## Goals

- When the block carries `options_list: "wide.v1"`, Explore the match shows six families (Result, Goals, Both teams to
  score, Handicap, Corners, Cards), then the markets of the open family, then the market itself.
- A block without `options_list` (every read today) draws exactly as now.
- `/app?preview=markets` shows it on a saved real card on today's board, in that browser tab only, labelled as a
  preview, writing nothing, as `?preview=evidence` and `?preview=priced` do.

## Non-goals

- No switch change and no release: `SPIX_NEW_MARKETS` stays off. Staging (8100) shares `.env` with the live site.
- Most likely, Value and the Priced like this rows keep their look. The only change outside Explore: market names for
  the new markets (Most likely's label, the slip, Tracked), so no raw key such as `double_chance` ever shows.
- Ideas 1 (line pills) and 2 (the ladder) from the canvas are not built.
- The rounded look stays inside Explore the match (owner, 23 Dec). Tabs elsewhere keep D145's timetable style, and
  DESIGN.md is not changed.

## Anti-goals

- A new market saying "Spix's pick" or anything that suggests Spix reads it better than the bookmakers. The 22 Dec
  bench found no Spix model beats the books on any of the 14 new markets.
- A raw market key, an empty market, or a family with nothing in it on screen.
- Any change to the live site or the database.

## Approaches

1. **Preview link with a saved card (chosen).** A full card for Everton v Chelsea (17 Oct), built by the production
   code with `SPIX_NEW_MARKETS=on` for that one call, saved under `static/preview/`. Same mechanism as D84/D160.
2. Turn the switch on for staging: rejected, `.env` is shared, so the live site would change too.
3. The server's staging (D149): rejected for now, not set up yet and needs the owner's root steps.

## The design (as approved on board A)

**Structure.** Family pills in one sideways row. Under them, for a family with more than one market, a soft tray of
market choices (it wraps to a second line when needed). Families with no market on this match are left out; a family
with one market shows no tray. The open family and market are remembered per match while the page is open, as the
open tab is today. Then the market's name, one summary line, the line stepper, and the options.

**Names.** Families from `new_markets.FAMILY`. Market choices: Result (Full time, Double chance, First half, Second
half); Goals (Match, {home}, {away}, First half, Second half); Corners (Match, {home}, {away}, Handicap); Cards (Match,
Handicap, {home}, {away}). Headings as in 7.5.1 ("Everton's goals", "Cards handicap", "First-half result").

**Wording.** `spix_leans: true` (today's five): "Spix's pick here: …" and the "Spix's pick" mark, as now. `false`: "More
likely: …" and a "More likely" mark. No suggestion: "Nothing stands out here. Every option can still be added."

**Lines.** The stepper serves every line market: totals and team totals by line; the three handicaps (`spreads`,
`corners_spreads`, `cards_spreads`) by the home side's line, each paired with the away side's opposite line. The line
reads "3.5 goals", "Everton +1.5 corners", "Fulham −0.5 cards".

**Explainer notes**, a soft 12px box under the summary, plain words, built from the line shown:
- Cards handicap: "Fulham −0.5 wins if Fulham get more cards than Brentford. Brentford +0.5 wins if Brentford get as
  many cards as Fulham or more." Other lines: "Fulham −1.5 wins if Fulham get at least 2 more cards than Brentford.
  Brentford +1.5 wins if Fulham get no more than 1 more card than Brentford." It is graded exactly as the goals
  handicap, with cards counted instead of goals (`bet_tracker_rules`, checked 23 Dec; the sample's 36% and 64% add
  up). What reads the other way round is only that the minus side is the team expected to be booked more. Corrected
  23 Dec from "or fewer", which was wrong (the same slip is in D158's 7.5.1 and was on the canvas, now fixed).
- Corners handicap: the same sentences with corners ("Everton −1.5 wins if Everton get at least 2 more corners than
  Chelsea. Chelsea +1.5 wins if Everton get no more than 1 more corner than Chelsea.").
- Team corners and team cards: "Only Everton's corners count." / "Only Fulham's cards count."
- Cards (total, handicap, team): "A yellow card counts 1 and a red 2, at most 3 a player. Most bookmakers count the
  same way; check yours." (the grading rule in D158 section 6).

**Options.** Two options: two tiles side by side. Three options (result, double chance, half results): one row each,
so no tile sits alone. Each option: label, price, "64% chance" (with "A long shot:" as now), a thin chance bar, and
Add. Add works as today (slip, Follow these legs).

**Look, inside `.recs-explore` only.** Pills for family and market choices, the stepper's − / + and Add; 16px tiles;
12px notes. Spacing on a 4px scale: 16 from the title to the families, 12 to the tray, 28 to the market name, 6 under
it, 20 to the stepper, 16 to the options, 10 between tiles. Colours from today's tokens, so Chalk and Floodlit both
work. New class names are checked against every stylesheet and `app.js` first (the D144 lesson).

**Preview.** `PREVIEW_CARDS.markets = '/static/preview/new-markets-card.json'`. The preview note names that card's own
match and date ("Everton v Chelsea was played on 17 Oct …"), not the 8 Nov text. On that match the bookmakers shared
no line for the cards handicap or team cards, so the Cards family shows total cards only: the real data, not a fault.

## Constraints

- Display only; `recommendations.v1` and `wide.v1` are read as the backend writes them (section 7.5.1).
- A checkpoint commit before the visual change; cache tags bumped in every commit that changes a served file.
- All 31 JS tests (`for t in Scripts/tests/*.js`) plus new tests for the wide drawing; the Python suite and golden
  unchanged.
- Real-data screenshots (phone and desktop, Chalk and Floodlit) before calling it done; 8100 only while showing.

## Left to the builder

- Exact tests and file split (the plan).
- The saved card: the backend builds it (they own the block); if that is not possible, the frontend assembles it from
  the golden Everton v Chelsea card and the sample block, and says so in the preview's notes.

## Way back

Nothing shows without `options_list: "wide.v1"`, which no live read carries while the switch is off. Reverting the
D161 merge removes it.
