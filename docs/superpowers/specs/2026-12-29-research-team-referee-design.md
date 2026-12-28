# Research Area: team and referee pages

**Status:** the owner approved the mockup on 29 Dec ("looks good. go ahead"): "Team and Referee Pages",
https://claude.ai/artifact/81cGQM6GA7Mti5xmuLhHKw, version 2.
**Decisions:** D168 (frontend: the pages), D169 (backend: the data below).

## What

Both pages follow the player page (D166): the next match first, then one bet at a time on a chart whose line drags.

- **Team:** the season's matches in every competition. Next three matches as buttons, Spix's picks for the chosen one;
  bets Goals, Both score, Win, Corners, Cards, On target; over or under; the match, the team or the opponent; last 5,
  last 10, season; home, away; Spix's chance and price for the chosen line; the tapped match, with its full report
  (D121) for a competition's last ten; the next opponent on the same bet; two bets together; season so far. Squad leaders
  and expected goals fold at the bottom (owner). League ranks go (owner).
- **Referee:** the next match with Spix's card lines; bets Cards, Home team, Away team, Red card, Fouls; last 5, 10, 20
  over this season and last; by competition; the tapped match; players booked most often in the next match; the two
  teams' cards; season by season. Ranks go.
- **Lines** stay where the matches are. Over runs from the lowest total to the highest, less a half; Under the same, plus
  a half. The drag, the keys and the buttons all stop there.
- Spix's chance stands beside the past count even when they disagree, and the page says it is for that match only (owner).

Approaches: one bet at a time on a dragged line (picked by the owner, as on the player page), or one table of all bets.

## Data

Already there: `/teams/{id}` and `/teams/{id}/upcoming`, `/referees/{key}` for two seasons and its `/upcoming`, and
`/matches/{event_id}` for chances, prices, both teams' last ten and the referee's.

From the backend (D169), additive; each part hides, or falls back, while its field is missing or null:

1. `/matches/{event_id}` → `read.picks`: that read's `recommendations.most_likely`, exactly as `/players/{id}/next`
   returns `picks`. `[]` while there is none. Without it the page shows what Spix expects.
2. `/matches/{event_id}` → `teams.home|away.booked_lately`: up to 6 players of that team, most bookings first, then most
   fouls: `{"player_id", "name", "photo_url", "scope", "values": [0 or 1, up to 10, oldest first], "hits", "of", "fouls"}`.
   `values`: the player's last ten appearances for the team this season in every competition stored, 1 when booked
   (yellow or red). At least 6 appearances, one booking or more, and an appearance in the last 21 days.
3. `/teams/{id}` → `match_log[].values.opponent_fouls`: the opponent's fouls, null when unknown.

## Progress

| Task | Status | Commits | Tests |
|---|---|---|---|
| 1. The shared line and the team page | Done | c80342e, 2c114dd | 34 JS files, 48 static Python |
| 2. The referee page | Done | 6b5d9fa, this one | 34 JS files, 48 static Python |

## Checks

JS tests on real profiles: merge, limits, counts, prices, missing fields. Real-data screenshots on desktop, phone and
dark; drag, tap, keyboard; reduced motion.
