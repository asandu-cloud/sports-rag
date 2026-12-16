# Spix's picks — design (D156)

**Status: approved by the owner on 16 Dec 2026 as a plan, with no code yet.** This is the plan page "Spix's picks"
(https://claude.ai/artifact/MbauoNs8RdrbEtNCCBnQUq, version 3) written down for builders. Part 1 below is the first
build ("Priced like this"), with its plan in `docs/superpowers/plans/2026-12-16-priced-like-this.md`. The other parts
get their own designs or plans when their turn comes, and several wait for the owner's decisions (section 7).

Calls the builder made, not the owner, are marked *(builder's call)*. The owner can overturn any of them.

## 1. Intent and why

The owner has two launch priorities (16 Dec):

1. **An engine of Spix's own** that decides whether Spix agrees with a bet. Most likely becomes **Spix's picks**,
   and it should feel tailored to the match, not like the likeliest options at the price floor.
2. **More market variety**: cards, team goal totals, team corners, double chance, draw no bet and, later, players.

The engine never claims to beat the market (D77 and D128 stand). It gathers evidence about each bet from what Spix
knows: the price, the teams' past matches at similar prices, and later its own models of cards, corners, shots and
players. It then picks 2 or 3 bets a match, each with its reason. Spix recommends and the bettor decides
(`docs/identity.md`, section 6).

The owner's favourite piece of the site is the groups check under each Most likely pick (D82): "a good indicator of
whether the bet is good or not". Today its groups are chosen by the teams' win odds, whatever the bet. A corners pick
is judged against matches that were only alike in who was favourite. **The owner wants the groups made of past
matches priced like the bet itself**, and judged against what that price said. That is Part 1, and it goes first.

## 2. What the owner decided (16 Dec)

- **2 or 3 picks on every match** with prices, never fewer than 2 and never more than 3 (the card's row holds 3).
  Since 21 Sep, all 907 finished matches in the owner dashboard's log had 3 options that passed the floors, so 2 can
  always be filled.
- **The groups check grows into "Priced like this":**
  - **The rows:** each team's own matches where the same bet was priced like tonight. The rows fit the market: for
    cards, the referee's matches priced like this; for a player bet, the player's own matches.
  - **When a group agrees:** the bet came in more often than its price said, by more than luck explains for a group
    that size. The verdicts keep today's wording, and the middle one becomes "In line with the price".
  - **In the picker:** all the groups add up to one reading, with bigger groups counting more, so one lucky group of
    12 can't choose a pick on its own. The card still says how many groups agree. Price movement sits beside the
    groups.
  - **To test:** "teams like these, priced like this" as the third row instead of the 40 league matches.
  - **Comes with phase 2:** "matches like this, by how the teams play", from the corners and cards models.
  - **Dropped:** win-odds groups with only a new bar, beating the price by any amount, the last 10 matches and
    head-to-head. Spix's own record on bets like this comes later, once enough picks are logged.
- **The price archive may be used for building and testing.** When the archive was set up on 6 Oct, its contract
  said "prospective quote observation only, training not authorised"
  (`Index/odds_archive/odds.sqlite3`, `archive_metadata`). The owner lifted that for this work on 16 Dec. The archive
  file itself is not changed. The decision is recorded in the tracker (D156).

## 3. Goals, non-goals, anti-goals

**Goals**
- Every pick carries evidence the bettor can open and check match by match.
- The groups judge a bet against its own price, so "agree" means more than "the price was short".
- Each part earns its place on past data before it affects a pick, and is judged at the Monday scorecard once live.

**Non-goals (for now)**
- A claim that Spix beats the market. The chance shown stays the market's until a family passes the scorecard
  (`identity.md`, section 7).
- Player picks before their models pass their tests and before the owner lifts D128's rule.
- Changing the card's or the match page's design beyond what the new groups need. Any card change starts with a
  mockup made from real matches.

**Anti-goals (a failure even if it works)**
- A verdict that mostly repeats the price. Today's fixed 6-in-10 bar does this: with an honest 70% price, two of three
  groups reach 6 in 10 about 90% of the time.
- A pick chosen by one lucky group of 12.
- Anything that pushes people to bet more, or that needs betting maths to understand.

## 4. Constraints

- **The stage rule (D26, D29).** Only one change that alters published picks goes live a week, judged at the Monday
  scorecard. Part 1 changes no pick. It goes live as a display change behind a switch.
- **The golden check stays unchanged** with every switch at its default, and every engine switch keeps its default in
  the tests (`Scripts/tests/conftest.py`).
- **Data rules.** `platform.db` is read only inside `data_access()` or `read_gate()`, never while the refresh writes.
  New data goes in its own file, never in `platform.db`. The live data has been on the server since 7 Dec, and the
  Mac's copies are stale. Development and studies run on the Mac's copies or a fresh nightly copy, never on the live
  file.
- **`recommendations.v1`** changes only on the backend branch. The frontend builds the display from the payload
  this design fixes (section 5.6).
- **Public copy.** "Statistical models", never "AI". No profit or win-rate promises, no tipster words, 18+ and help
  lines.
- **API-Football** must stay active. Renew it before about 2 Jan 2027.

## 5. Part 1: Priced like this

### 5.1 What changes on the card

Each Most likely pick in the 10 domestic leagues gets its own groups, chosen by that pick's own price, instead of the
three shared win-odds groups:

| Row | Today (D82) | Priced like this |
|---|---|---|
| Home team | Its 12 matches with its own win odds closest to tonight's | Its 12 matches where the same bet's chance was closest to tonight's |
| Away team | The same, for the away team | The same, for the away team |
| League | The league's 40 matches with home and away odds closest | The league's 40 matches where the same bet's chance was closest |
| Agrees | Won 6 in 10 or more | Came in more often than the price said, by more than luck |
| Row shows | "7 of 12" and a fixed 60% mark | "8 of 12", what the price said for those matches (about 8), and its verdict |

"The same bet" means the same market, side and line, seen from tonight's roles (5.3). The "How Spix reads it" lead,
the detail line and the sheet of matches behind each row stay as they are, built from the new groups. The verdict
sentences keep today's wording, and "The groups don't settle it." becomes "In line with the price." (5.4).

Part 1 covers the five markets Most likely has today: result, goals, both teams to score, handicap and corners. Cards
and the referee row join with the cards market (phase 1, after D128 is lifted). Player rows join with player picks
(phase 2).

### 5.2 The past prices

A past match can join a group only if its chance for the bet is known from prices taken before kickoff.

| Bets | Where the chance comes from | Seasons |
|---|---|---|
| Goal bets (result, goals, both teams to score, handicap) | The market's goal model (M1, `market_goals.solve`), fitted to that match's 1X2, over/under 2.5 and main handicap. Each bet's chance comes from the fitted goal means. This is the same computation the engine uses for tonight's card. | football-data's pre-closing averages, 2012/13–2025/26: BetBrain average to 2018/19, then the market average. This season: each match's final pre-kickoff snapshot in `platform.db`, through the engine's own option extraction and `market_goal_model.solve`. |
| Corners (match total) | The median across bookmakers of each one's fair chance for that exact line (margin removed as the engine removes it), from the last archived update before kickoff | The price archive, from 6 Oct 2026 |

- **Results:** goals and corners from football-data for past seasons, and from `platform.db` (`fixtures`,
  `fixture_team_stats`) for this season, as today.
- **Matches without a usable fit are left out:** the fit's squared error over 0.005 (the engine has no cut-off of its
  own) *(builder's call; task 3 reports how many fall out)*, or a missing 1X2 or a missing over/under 2.5 and
  handicap. Past handicap lines are stored from the home side's view, as the engine's targets expect (checked:
  home favourites carry the negative lines).
- **The window** is as today: from 1 August two seasons back (2024-08-01 until 31 Jul 2027). The studies apply the
  same rule as of each match's date. *(builder's call: keeps the card's groups as fresh as today's)*
- **Corners have little history yet.** A team adds about one league match a week, so for now a corners team group is
  most of its matches since 6 Oct, and it shows its real size ("Brentford's 9") until it reaches 12.

### 5.3 Choosing a group

- **Tonight's chance** is the pick's own `chance` on the card (the market's chance since stage 4).
- **A past match's distance** is `|logit(p_past) − logit(p_tonight)|`. Ties go to the newer match. *(builder's call:
  the logit treats 50% against 55% like 90% against 92.6%, which a plain difference would not)*
- **Roles, as today (`pick_evidence.roles`).** In the home team's group, that team plays tonight's home side; in the
  away team's group, that team plays tonight's away side; in the league group, the venue decides. A handicap or
  result bet is therefore read from the right side in every past match: "Arsenal −1.5" becomes "Brentford's opponent
  −1.5" in Brentford's group.
- **Sizes and minimums.** Team groups have 12 matches (minimum 8 for goal bets, 6 for corners *(builder's call:
  corners history is short)*). The league group has 40 matches (minimum 20). A pick needs at least two groups, as
  today.
- **Only half lines exist** in picks (`recommendations._half_line`), so no past match is a push.

### 5.4 When a group agrees

For a group of `n` matches with past chances `p_1 … p_n` for the bet, `expected = Σ p_i` ("the price said about
8") and `won` is how many times the bet came in. The count the price predicts follows a Poisson-binomial
distribution.

- **Agrees:** `P(X ≥ won) ≤ ALPHA`, meaning luck alone would rarely give this many.
- **Leans against:** `P(X ≤ won) ≤ ALPHA`.
- **In line with the price:** anything else.
- **`ALPHA` starts at 0.10.** The study (5.7) chooses it from {0.05, 0.10, 0.20} on the tuning seasons only, before
  the locked run. *(builder's call)* For a group of 12 at 70%, 0.10 and 0.20 both mean 11 or 12 wins agree (10 or more would happen 25% of the
  time by luck), and 0.05 means only 12. Five or fewer wins lean against at 0.10.

**The card's sentence** is built from the groups' states:
- All agree: "All three groups agree." / "Both groups agree."
- All lean against: "All three groups lean against it." / "Both groups lean against it."
- Two of three lean against: "Two of the three groups lean against it."
- Two of three agree: "Two of the three groups agree."
- At least one agrees and one leans against: "The groups are split."
- One agrees and the rest are in line: "Only one group clearly agrees."
- Otherwise: "In line with the price."

**The combined reading** is calculated and stored, but not shown in Part 1. It takes every match in the pick's
groups, each counted once, and compares the total `won` with the total `expected` using the same tail test, along
with `(won − expected) / sqrt(Σ p(1 − p))`. Larger groups count for more. The picker (Part 3) and the tests use it.

### 5.5 Switch and rollout

- **Switch.** `SPIX_PICK_EVIDENCE=priced` shows Priced like this. `on` keeps today's groups, and empty keeps none.
  The website must be restarted after the switch changes.
- **Graceful failure.** If the history file is missing or unreadable, the card keeps what it had and the picks show
  no evidence, as today. While the frontend still reads only `pick-evidence.v1`, a `v2` card shows no groups at all.
  So setting the switch before the display ships hides the groups rather than breaking the card.
- **Order:**
  1. The backend builds behind the switch.
  2. Real cards are written out for the mockup.
  3. The frontend draws the mockup from them.
  4. The owner chooses.
  5. The frontend builds the display.
  6. The owner adds the `.env` line, and the website restarts after a release.
- **The study comes first.** The owner sees the study (5.7) before the switch is flipped. If it fails, the owner
  decides whether the card shows Priced like this anyway (it is still an honest comparison with the price), but it
  gets no say in the picker.

### 5.6 The payload (`pick-evidence.v2`)

`recommendations.v1` gains no new top-level keys. With `priced`:

- `block["story"]` is as today.
- `block["evidence"] = {"version": "pick-evidence.v2", "since": "<window start>", "competition": "<league>", "alpha":
  <ALPHA>}`. There are no shared groups, because each pick has its own.
- `block["most_likely"][i]["evidence"]`:

```json
{
  "verdict": "Two of the three groups agree.",
  "detail": "Similar matches averaged 10.1 corners.",
  "groups": [
    {"key": "home", "team": "Brentford", "won": 8, "of": 12, "expected": 8.3, "state": "in_line",
     "chance_from": 0.66, "chance_to": 0.74, "means": "the match had 9 or more corners",
     "matches": [{"date": "2026-11-29", "season": "2026/27", "competition": "EPL", "home": "Brentford",
                  "away": "Burnley", "home_goals": 2, "away_goals": 0, "corners": 11, "venue": "H",
                  "chance": 0.71, "won": true}]}
  ],
  "combined": {"won": 53, "of": 64, "expected": 45.2, "z": 2.4, "state": "agrees"}
}
```

- `state` is one of `agrees`, `in_line` or `leans_against`. `venue` appears only in team groups.
- How the row shows the price range (as chances or as prices) is decided in the mockup. *(open for the owner, at the
  mockup)*

### 5.7 The study: do the groups mean anything?

The question: **on matches the groups never saw, do bets they agree with come in more often than their price said,
and bets they lean against less often?**

- **Bets:** for every past domestic match, the goal bets Most likely could pick: result (home, draw, away), goals
  over/under 1.5, 2.5 and 3.5, both teams to score yes/no, and handicap ±0.5 and ±1.5 for each side. Only bets with a
  chance from 50% to 77% are kept (a typical price of about 1.30 to 2.00, Most likely's range).
- **Groups** are built as of each match's date, from earlier matches only, with the card's exact rules.
- **Season blocks, as on the game-read bench (D77):**
  - tuning seasons 2013/14–2022/23 (2012/13 only serves as earlier history);
  - locked 2023/24–2025/26, run once per version;
  - this season as the last check, pointing the same way.
- **Measures**, for each verdict state and each group row:
  - how many bets;
  - the average chance;
  - the hit rate;
  - hit minus chance, with a 95% interval from a bootstrap over matchdays.
  
  The combined reading is measured the same way.
- **Pass:** on the locked seasons, bets the groups agree with beat their chance (interval above zero), and bets they
  lean against don't. This season points the same way. The locked run happens once and is not rerun for this
  version.
- **Also reported, not judged:**
  - corners since 6 Oct (too short to judge);
  - how often each verdict appears, so the card does not say "In line with the price" on almost every pick;
  - "teams like these, priced like this" is measured later, in phase 2, not here.
- **Report:** `Research/priced-groups-<date>/report.md`, summarised for the owner in plain words.

### 5.8 Where it runs

- **History file.** `Index/priced_history.sqlite3` is its own file, read only by the website. It holds one row per
  past match (teams, date, result, corners, goal means, fit error) and the corners chances per line.
  - Built by `python -m Scripts.data_platform priced-history`. The football-data part is rebuilt only when that file
    changes (about 44,000 fits, about 3 minutes at 4 ms each).
  - This season's part is rebuilt by a best-effort daily refresh stage, `priced_history_file`, which reads
    `platform.db` through the gate. A failure is a warning, and the website keeps yesterday's file. The stage runs
    while `SPIX_PICK_EVIDENCE` is `on` or `priced`, so the file is ready before the owner flips to `priced`. It
    writes only its own file and changes nothing on the site. *(builder's call)*
  - It is written to a temporary file and swapped in, like the stats file (D94).
- **The website** reloads the file when its modification time changes, at most once an hour, and does no database
  reads for the groups.

## 6. The rest of the plan (summary; designs to follow)

1. **Phase 0, to about 31 Dec — groundwork, nothing on the site changes:**
   - a price table from the archive (all markets and bookmakers, player names matched);
   - results for every market;
   - match details as they stood before kickoff;
   - line-ups saved when they're announced (start early: those days can't be recovered later);
   - the picks test, with today's Most likely and the fairest rule (D129) as baselines;
   - shadow recording.
2. **Phase 1, early January:**
   - Priced like this on the cards (Part 1);
   - then cards, team goal totals, team corners, double chance and draw no bet join the options, priced by the
     market and picked by the fairest rule (needs D128 lifted);
   - player markets appear in Explore the match at one bookmaker's price.
3. **Phase 2, late December to January — Spix's models, each through the three tests:**
   - cards, then corners, then player shots and shots on target, then scorer, then the line-up adjustment;
   - the groups' own test, with "teams like these" as the third row;
   - "matches like this, by how the teams play".
4. **Phase 3, from mid-January — Spix's picks go live (Part 3):**
   - The picker replaces Most likely with 2 or 3 picks a match.
   - Bets the combined reading backs go first. A bet it leans against takes no slot while another bet can.
   - Price movement sits beside the groups.
   - Families move up one at a time, one change a week, each judged at the scorecard.
5. **Phase 4, February:** member preferences, and the bet builder with honest combined chances.

## 7. Open owner decisions, and when they are needed

| Decision | Needed before |
|---|---|
| Renew API-Football | about 2 Jan 2027 |
| Lift D128's "no new markets, no player props" rule | new markets join, early January |
| One list: Spix's picks replace both Most likely and Value, keeping "Worth it at" (recommended; Value has published nothing since 18 Nov, D142) | phase 3, mid-January |
| `docs/identity.md` sections 5 and 10 (only the owner edits it) | phase 3 |
| Player prices: bet365 alone, labelled, or OddsPapi for Superbet and Betano (about $50 a month) | player picks, February |
| The public line | launch |
| How a row shows its price range, and whether Priced like this shows if the study fails | the mockup and the study |

## 8. Approaches considered for Part 1

| Approach | Trade-off | Outcome |
|---|---|---|
| **Groups by the bet's own price, judged against that price** | Needs a past chance for every bet. Goal bets have 14 seasons through M1; corners have only since 6 Oct. | **Chosen by the owner** |
| Today's win-odds groups with only a new bar | Ships in days, but the groups still aren't about the market | Dropped |
| Beat the price by any amount | Luck alone does that about half the time | Dropped |
| Last 10 matches | Ignores who they played and at what price, so it mostly repeats the price | Dropped |
| Head-to-head | Too few matches, often with old squads | Dropped |
| Spix's own record on bets like this | Needs more logged picks (about 2,700 by 1 Dec) | Later |

## 9. Left to the builder

- Internal structure, names and the file schema beyond what section 5 fixes.
- Changing the fit-error cut-off (0.005) if task 3's report shows it leaves out too many matches, with a ruling.
- Caching and memory use in the website, within "no database reads for the groups".
- How the history file is written and swapped, following the stats file's pattern.
