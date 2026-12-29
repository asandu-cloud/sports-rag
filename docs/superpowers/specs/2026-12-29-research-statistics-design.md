# Research Area: sixteen more statistics

**Status:** the owner approved the renders on 29 Dec ("LGTM lets go. start building"): "Research Area renders",
https://claude.ai/artifact/3UynDVNkZh8mMjH1hCCE5c, with the minutes inside the chart.
**Decisions:** D173 (frontend: the pages), D174 (backend: the data below).

## What

No new block on any page. Each statistic is a version of a bet, a second way to look at the chart, or one short fact.

- **Team.** Goals and Cards: Full match, 1st half, 2nd half (Spix's `h1_goals` and `h2_goals` chance and price for the
  match total). Both score: Both score, Clean sheet, Failed to score. Win: Win, Win or draw, Win by 2+ (`double_chance`,
  `spreads` at -1.5). "By minute" turns the goals or cards chart into six 15-minute columns: tap one for its matches; who
  scored first, and how those matches ended, takes the price row's place. The expected goals fold gives its answer
  before it is opened. The next-match card says when a team played three days before or fewer.
- **Player.** Facts under the name: starts, usual minutes, penalties, share of the team's shots. Goals, Assists and
  Booked by minute, penalties marked P. Passes: a new bet, ten at a time. Goalkeepers: Saves, which opens first.
- **Referee.** Facts under the name: fouls per card, penalties given. Cards by half and by minute.

Approaches: the minutes inside the chart (picked by the owner), or in a block of their own (550 to 760 px more page).

## Rules

- Minutes exist from 4 August 2026 only (D174). A match without them is left out of the halves and the minutes, never counted as 0,
  and the switches hide when no match in the log has them.
- Added time counts in 31–45 and 76–90. Extra time counts in the full match only.
- An own goal belongs to the team it counted for. A player sent off for a second yellow is one red card.
- Each part hides while its field is missing or null, so the pages work before and without D174.
- A fact shows only with enough behind it: 5 matches for starts, usual minutes, shots and penalties given; one penalty taken.
- Rest: only teams with three days or fewer. Longer rests are not shown, because Spix does not store every cup.

## Data (D174, additive)

1. **`events`** on each entry of `match_log` (`/teams/{id}`, `/players/{id}`, `/referees/{key}`) and of
   `/matches/{event_id}` → `teams.home|away.last_matches`: null when the match has no stored events, or its goals do not
   add up to the score.
   `{"goals": [{"minute", "extra", "side", "kind", "player", "assist"}], "missed_penalties": [{"minute", "extra", "side", "player"}],
   "cards": [{"minute", "extra", "side", "colour", "player"}]}`, each in match order.
   `side`: "home" or "away", for a goal the team it counted for. `kind`: null, "penalty" or "own_goal". `colour`: "yellow" or
   "red". `player`, `assist`: `api_football_id` or null. Shootouts are left out. `extra`: added minutes or null.
   `cards` counts as the page's own `values.cards` does (a second yellow and its red are one red; D172's rule for who
   counts), and is null when the two disagree.
2. **`/players/{id}` → `match_log[].values`:** `saves` (goalkeepers; null when unknown, or when two keepers shared the match
   and only the team's total is stored) and `team_shots` (the player's team's shots in that match).
3. **`/players/{id}` → `club_matches`:** finished matches of the player's club in this profile's competition and season,
   from the player's first appearance for the club. Null when they played for two clubs in it.
4. **`rest`** beside `fixture_id` in the match of `/teams/{id}/upcoming` and `/players/{id}/next`:
   `{"home": days, "away": days}`, whole calendar days (UTC) since that team's last stored match of any competition, null when
   there is none in 14 days.

## Progress

| Task | Status | Commits | Tests |
|---|---|---|---|
| 1. The team page | Done | 1cdb441, a1614ef | 36 JS files, 48 static Python |
| 2. The player and goalkeeper page | Done | 2990ff0, a131861 | 36 JS files, 48 static Python |
| 3. The referee page | Done | 1b4897b, a296e79 | 36 JS files, 48 static Python |
| 4. Checked against D174 | Done | 3f886b4, this one | 36 JS files, 26,256 page states |

## Checks

JS tests on real profiles with real minutes: halves add up to the match, missing minutes, prices per half and version, the
line's limits per half. Real-data screenshots on desktop, phone and dark; drag, tap, keyboard.
