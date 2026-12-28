# Research Area redesign: the next bet first

**Status:** the owner approved the mockup on 28 Dec ("looks good, lets implement this"): "Research Area Redesign",
https://claude.ai/artifact/PqxLZLucVTZtxFR8Wp9gcM, version 3, the "New" player page.
**Decisions:** D166 (frontend: the pages), D167 (backend: the data below).

## Why

A bettor comes here to check a bet, then for fun. The main page said "this weekend" for midweek matches and left the
Champions League out. The player page led with ranks against players in the same position, which says nothing about a bet.

## Goals

- **Main page:** "Next matches" grouped by day; Matchday's search box (48px, 560px, radius 14); round league and bet
  buttons; "Most often lately", the last 10 matches of regular starters and teams with a match in the next 7 days;
  season leaders folded away.
- **Player page:** the name line, the next match with Spix's picks and Add, then one bet at a time: a chart with a line
  you drag, last 5 / last 10 / season, home / away, a tapped match's numbers, starts against the next opponent as faces,
  two bets together, the referee for fouls and cards. Season totals at the bottom.
- No rank or same-position comparison on the player page.

## Not in this

- Odds for player bets: Spix has none, and the page says so.
- The team and referee profile pages. Match-by-match chart routes keep working from old links.

## Approaches

- **One bet at a time, playable** (picked by the owner): one clear answer, detail on demand.
- All bets in one table: more at once, but the owner found one bet at a time better.

## Data

Without the backend: the player's season across competitions comes from the profile route, one request per competition in
`available_scopes` for the current season, merged by date. The next match comes from `/teams/{id}/upcoming`.

From the backend, additive. The page hides each part while its field is missing or null.

### 1. `GET /api/research/players/{player_id}/next` (new, behind `read_gate()`)

```
{"schema_version": "research-player-next.v1",
 "match": <the entry `/teams/{id}/upcoming` returns, for the club's next match> | null,
 "picks": <that read's `recommendations.most_likely`, as the match page gets it, same priced check> | [],
 "opponent": {"id", "name", "position": "F", "position_label": "Forward", "matches": 20,
   "starts": [{"player_id", "name", "photo_url", "team", "date", "minutes", "shots", "shots_on_target", "goals",
               "assists", "fouls_committed", "fouls_drawn", "tackles", "cards"}]} | null,
 "referee": {"name", "referee_key", "last": [{"date", "cards"}]} | null}
```

`starts`: this season, every competition stored, players of the same position who started against the opponent and played
45 minutes or more, newest first. `cards` counts yellow and red, as the profile's does. `referee.last`: up to 10, oldest
first. No club or no next match: `match` null, `picks` [], the others null, status 200.

### 2. `GET /api/research/home`: additive fields

- `league=top`: the top five leagues and the Champions League. `top5` keeps working.
- `weekend.fixtures`: each entry gains `event_id`. For players, each side gains `on_target`:
  `{"player_id", "name", "photo_url", "scope", "hits", "of"}`, the regular starter with most matches with a shot on
  target in the last 10. For teams, each side gains `over_2_5`: `{"hits", "of"}` over the last 10. For referees,
  `referee.last`: up to 10 card totals, oldest first.
- `runs`: `{"players": {...}}` or `{"teams": {...}}` for the asked type, null for referees. Lists of up to 6 rows by key:
  - players: `on_target` (1+), `shots` (3+), `goals` (1+), `fouls` (2+), `booked`;
  - teams: `over_2_5` (match goals 3+), `corners` (own, 5+), `cards` (own, 2+), `scored` (1+).
  - row: `{"id", "name", "image_url", "scope", "team" (players), "hits", "of": 10, "line", "values": [10, oldest first],
    "next": {"event_id", "kickoff", "opponent", "venue"}}`.
  - who: 10 matches this season in every competition stored, a match in the next 7 days in the selected leagues; players
    started 8 or more of the 10 and played in the last 10 days. Order: hits, then hits in the last 5, then the total.

## Checks

JS tests for the merge, filters, counts, line, pairs and missing fields; screenshots on real data, desktop, phone and
dark; keyboard use of the line; reduced motion.
