# Most likely only with Priced like this: design (D162)

Owner approved 26 Dec.

Owner, 26 Dec 2026: "lets keep gathering and saving data for each market that we are currently using, but do not
recommend picks that cannot display priced liked this".

## The owner's answers (26 Dec)

- **A gap is filled.** When a likely bet cannot show Priced like this, the next likeliest bet that can takes its place.
  Most likely still shows up to 3.
- **No Most likely in the European cups.** Priced like this exists only for the 10 domestic leagues, so Champions
  League, Europa League and Conference League matches show no Most likely list. Explore the match and Value stay.
- **Every pick.** The rule covers today's five markets as well as the new ones.

## Gathering data: no change

The daily refresh keeps saving prices and results for all 19 markets: `price_table_file`, `market_results_file`,
`priced_markets_file` (while `SPIX_NEW_MARKETS` is on) and the priced-history step. None of them reads the Most likely
list, so hiding a pick never stops its market's data being saved. The rows a market lacks today fill in on their own.

## Approaches

- **A. Hide picks on the website only.** Drop a pick without rows after the evidence is built. Cheap, but the wins
  reel, the before-kickoff file and the owner dashboard rebuild Most likely without Priced like this. They would grade
  and count picks the site never showed. Rejected.
- **B. One chooser used everywhere (chosen).** Most likely is chosen from the ranked candidates by asking Priced like
  this about each candidate in turn. The website card, the wins reel and before-kickoff file (`shown_at_kickoff`) and
  the owner dashboard all use the same chooser, so every place counts the same picks.
- **C. Store the list in the read.** The worker would choose at evaluation time and every consumer would read the
  stored list. But the worker would need the history files and team ids, and a read's list would freeze evidence
  that changes daily. More invasive for no gain. Rejected.

## Design

- **Switch `SPIX_MOST_LIKELY_PRICED`** (`off` by default; `on` turns the rule on). It is an engine switch, so each read
  records it: a card already shown keeps its list, and the reel and dashboard grade past weeks as they were shown.
  Golden stays unchanged with it off.
- **Candidates and order.** The candidates are each market's suggestion: the likeliest option at 50% or more and
  priced 1.30 or more, the same option Explore the match marks. They are taken by chance, with today's checks: one
  bet a family on a wide read (one a market otherwise), all able to win together (on halves for a wide read), never
  the same bet twice. A candidate is kept only when Priced like this finds at least 2 rows for it (the existing rule
  for showing evidence). The first 3 kept are Most likely. *Builder's call:* other lines in the same market are not
  tried, so Most likely and Explore's mark never disagree.
- **Outside the 10 domestic leagues**, or when the teams are unknown, Most likely is empty.
- **When Priced like this cannot be read** (history file missing, or the database busy while the refresh writes, so
  the team ids cannot be looked up), Most likely is empty for that card. It fails closed, as the price check does.
  Team ids are cached per match once found, so this touches only cards first loaded during the refresh.
- **The fairest rule** (`SPIX_BEST_BETS=fairest`, off) gets the same check, in its own order.
- **Value is unchanged.** Value picks do not show Priced like this.
- **The kept picks carry their evidence** as today. The board's suggestion count follows the list.
- **An empty list says why** (orchestrator's question, 26 Dec). With the rule on and no pick kept, the block carries
  `most_likely_gap`, so the frontend never shows "The bookmakers haven't priced this match yet" when they have:
  - `not_domestic`: a European cup match (Priced like this is not built there);
  - `no_priced_rows`: there were likely bets, but none had enough past matches priced like tonight;
  - `unavailable`: Priced like this could not be read for this card just now (fails closed).
  With no likely bet at all, there is no key and today's message stands. With the rule off, the key never appears.
  The frontend writes the words.
- **A read made before the switch keeps its old Most likely** (orchestrator's question, 26 Dec). Most likely is
  rebuilt each time a card is served, so a code change reaches old reads, as the all-markets rule did on 24 Dec. This
  rule is different: it applies only when the read itself recorded `SPIX_MOST_LIKELY_PRICED=on`, as `SPIX_BEST_BETS`
  does. A read made before the switch recorded nothing and is served as today. A read made with it on is checked
  when served, against past-price files the daily refresh rewrites (corrected 26 Dec, orchestrator). Only matches
  dated before kickoff day count, so before then a bet can gain rows after a refresh and join Most likely (or, rarely,
  lose them). Matches from kickoff day on never count, so once the kickoff-day refresh has run the list holds, and the
  reel and the dashboard, built later, grade the list shown at kickoff. The exception is a kickoff before that day's
  refresh finishes (about 07:15–10:00 local, Sunday 11:30 kick-offs at most), when the list can still move once.

## Way back

`SPIX_MOST_LIKELY_PRICED=off` and a website restart. Reads made while the switch was on keep its list, and later
reads go back to today's rule. Or go back to the release before this one.

## Measured before release (26 Dec)

On the 87 domestic matches of 18–22 Dec, with the server's past-prices files (copies of 23 Dec) and the website's own
check: every match keeps 3 picks, and Most likely changes on 19. The bets that give way are corners handicaps (17),
first-half goals (1) and away corners (1); total corners (12), goals (2), handicap (2), away corners, double chance and
both teams to score (1 each) take their place. The check takes about 16 ms a card the first time and 0.1 ms after, its
answers kept until the past-prices files change. The European cups are not in that sample.
