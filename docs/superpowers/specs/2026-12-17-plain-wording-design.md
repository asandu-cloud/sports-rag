# Plain wording for chances and past-match verdicts — design (D157)

**Status:** approaches chosen by the owner on 17 Dec 2026 (chances: "A with an i"; groups: "A"). Mockup:
"Plain Wording" (https://claude.ai/artifact/GYUm3ewYT9atEcbRPB821q), drawn on the real Priced like this cards
(`Research/priced-groups-cards-2026-12-16/`). Calls marked *(builder's call)* were made by the frontend, not the
owner, and the owner can overturn any of them.

## Intent and why

Members have complained that they don't understand two things on the pick cards:

- **Chances shown as fractions** ("about 3 in 4"). The card shows the fraction beside the percentage, so the same
  number appears twice, and neither says what it is a chance of or where it comes from.
- **The "groups" verdicts** ("Only one group clearly agrees"). "Group" is Spix's internal word for a set of past
  matches. It means something to the owner, not to a bettor.

The owner wants wording an average bettor understands at once, without the cards growing.

## Goals, non-goals, anti-goals

- **Goals:**
  - every chance reads as one number with its name ("64% chance");
  - an "i" on the match page explains where a chance comes from;
  - every verdict says what the past matches did, in plain words;
  - every row of past matches is named for what it holds.
- **Non-goals:**
  - changing any number, pick or rule;
  - changing the backend's sentences or the `recommendations.v1` / `pick-evidence` payloads;
  - building the Priced like this (v2) display, which waits for the owner's go-ahead (D156). When it is built, it uses
    this wording.
- **Anti-goals:**
  - a card that grows taller to explain itself;
  - wording that promises a win or pushes people to bet (public copy rules);
  - a key or legend the reader must learn first.

## Approaches (chosen 17 Dec)

| Part | Options shown | Chosen |
|---|---|---|
| Chance | A: "64% chance". B: "Comes in about 2 times in 3". A with an "i" that explains it. | **A with an "i"**: shortest on the card, explanation one tap away. B rounds (70% and 75% both read "3 in 4"). |
| Groups | A: say what they are (plain verdict, rows named for their matches). B: one line, rows behind a link. C: a dot per row with a key. | **A**: same space as today. B hides the evidence the owner values most; C needs a key, so it brings the problem back. |

## The design

### 1. Chances

Every place that shows `chanceWords()` shows the percentage with the word "chance" instead. The fraction goes.

| Where | Today | New |
|---|---|---|
| Most likely and Value cards (match page) | about 2 in 3 · 64% | **64% chance** ⓘ |
| Explore the match: options | about 2 in 3 · 64% | 64% chance |
| Explore the match: summary | Spix's pick here: X, about 2 in 3. | Spix's pick here: X, 64% chance. |
| Matchday board card | about 2 in 3 · 64% | 64% chance |
| Best Bets list | about 2 in 3 · 64% | 64% chance |
| Bet slip | Chance both land: about 1 in 2 · 48% | Chance both land: 48% |
| Fixtures tab: picks | about 2 in 3 · 64% · verdict | 64% chance · verdict |
| Fixtures tab: after kickoff | about 2 in 3 before kickoff | 64% chance before kickoff |
| Fixtures tab: both teams score | 59% / about 3 in 5 | 59% / chance both teams score *(builder's call)* |
| Research Assistant: next match | Spix's pick for that match: X, about 2 in 3, at 1.45. | …X, 64% chance, at 1.45. |
| A long shot (under 25%) | A long shot, about 1 in 6 | A long shot: 17% chance |

- **The "i"** sits beside the chance on the match page's Most likely and Value cards only, where there is room
  *(builder's call)*. Tapping it opens a short line inside the card and pushes nothing aside until opened: "This is
  the bookmakers' view, with their margin taken out. Out of 100 matches like this one, about 64 would go this way."
  It closes on a second tap. It is a real button, reachable by keyboard and announced to screen readers.
- The bet slip already labels its line ("Chance both land"), so it drops the fraction and gets no "i" *(builder's
  call)*.
- The percentage keeps today's rounding (1% to 99%).

### 2. Past-match verdicts and rows

The frontend turns the backend's verdict into plain words. The backend is unchanged. An unknown sentence is shown
as it comes.

**Today's live evidence (`pick-evidence.v1`, groups by win odds):**

| Backend sentence | Shown |
|---|---|
| All three groups agree. / Both groups agree. | Past matches back this bet. |
| Two of the three groups agree. | Most past matches back this bet. |
| Only one group clearly agrees. | Some past matches back this bet. |
| The groups are split. | Past matches point both ways. |
| The groups don't settle it. | Past matches don't settle it. |

**Priced like this (`pick-evidence.v2`), when its display is built**, from each row's `state`, as in the mockup:

| Rows | Shown |
|---|---|
| All back it | Past matches back this bet. |
| Two or more back it, more than go against | Most past matches back this bet. |
| One backs it, the rest as priced | Getafe's past matches back this bet. (that row's name) |
| All as priced | Past matches went about as the price said. |
| Some back it, as many go against | Past matches point both ways. |
| One goes against, the rest as priced | Brentford's past matches went against this bet. |
| Two or more go against, more than back it | Most past matches went against this bet. |
| All go against | Past matches went against this bet. |

Row tags in v2: "Backs it", "As priced", "Against it".

The v2 sentences read the `pick-evidence.v2` payload, which is backend's format (D156). They are agreed with the
backend before the v2 display is built (orchestrator, 17 Dec).

**Row names (both versions):**
- A team's row: "Brighton's past matches". The line under it says how many and at what price: today "12 matches,
  win odds 1.85–1.99"; in v2 "12 matches at 71–75%".
- The league row: "Similar Premier League matches", with "40 matches, closest home and away odds" (v2: "40 matches at
  72–74%").
- The heading over the rows: today "Past matches at similar odds"; v2 "How often it came in at this price".
- The sheet behind a row is titled the same way ("Brighton's past matches at similar odds"), and its tally reads
  "It won 10 times out of 12".

The v2 range is shown as chances, since the owner chose the chance wording and the row then matches the pick's own
percentage *(builder's call; the D156 mockup's open choice between chances and odds)*.

## Constraints

- Frontend only (`Scripts/web_app/static`): `app.js`, `fixtures-tab.js`, `style.css`, `fixtures-tab.css`,
  `index.html`. Every changed served file gets a new cache tag.
- Public copy rules: no promises, no tipster words. "Back this bet" says what past matches did, not what will happen.
- One checkpoint commit before the visual change and a revertible commit after, with real-data screenshots at
  desktop and phone widths, light and dark.
- JS tests run with `/usr/local/bin/node`. The tracker gets the D-number's entry in the same commit as the work.

## Left to the builder

- Where the verdict mapping lives (one shared function for the match page and the Fixtures tab) and its name.
- The "i" button's exact look, within the site's tokens.
- Removing `chanceWords()` once nothing calls it, and updating the tests that pin today's wording.
