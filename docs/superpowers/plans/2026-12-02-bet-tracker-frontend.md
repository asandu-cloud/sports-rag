# Bet tracker: the slip's switch and the Tracked page (D143 phase 4, frontend)

**Goal:** a signed-in member turns on "Follow these legs" in the slip, and follows the bet's legs on a new Tracked
page, as in the owner's chosen mockups (https://claude.ai/artifact/9xHwbHpaEreXiddNytZvyh, version 7: slip option B,
Tracked option A, the tab named "Tracked").

**Owner, 2 Dec:** "go ahead, build the switch and Tracked page". The Telegram connect screen and the settings screen
come later, on their own go.

**Data:** `bet-tracker.v1` from `/api/bets` (backend, merged to main). The routes answer 404 while
`SPIX_BET_TRACKER` is off, so the switch and the tab stay hidden. `GET /api/telegram` (cyber, 404 while
`SPIX_TELEGRAM_BOT` is off) only changes one line of wording.

## Decisions taken in the build (frontend's calls, stated to the owner)

- **The bet's name.** The name field opens once the switch is on. Left empty, the slip sends the day of the first
  kickoff ("Wednesday night" from 17:00 London, otherwise "Wednesday"), so the bot and the page show the same name.
  Renaming later is a PATCH.
- **Changing the slip while following.** Turning the switch on follows the legs in the slip at that moment.
  - If a leg is added or removed before any kickoff, the bet is replaced: DELETE removes an unstarted bet, then POST
    the new legs.
  - After a kickoff, or when the slip is cleared (the bet placed, the slip emptied), the slip lets go: the switch turns
    off, and the bet stays on the Tracked page.
- **Legs from the older lists** (Best Pick, Market) carry no market or side, so a slip holding one can't be followed.
  The row says so.
- **Without Telegram** (bot off or not linked), following still works on the Tracked page, and the wording leaves
  Telegram out.
- **Mute** shows only when Telegram is linked, since it only quiets messages.

## Global constraints

- No price, payout, cash-out or bookmaker link on the Tracked page. 18+ and GamCare on it.
- Cache tags bumped in every commit that changes a served file.
- No writes to any database from the frontend. Staging (8100) points `SPIX_BET_TRACKER_DB` at a scratch copy.

## Tasks

| # | Task | Status | Commits | Tests |
|---|------|--------|---------|-------|
| 1 | Tracker helpers: a leg's chip, meter and line; the bet's summary; the default name; error words; the slip row, bet, list, detail and empty states | Done | d9051ef, this | test_bet_tracker_web.js passes; all JS tests pass |
| 2 | The slip's switch: follow, name, replace or let go on change, sign-in and limit | Done | e661ac7, this | all JS tests pass; staging 8100 with scratch files: on, rename, a leg removed (replaced), cleared (kept), free limit |
| 3 | The Tracked page: tab, Live and Finished, list and detail, rename, mute, stop, 60 s refresh | Done | 51db629, this | all JS tests pass; staging 8100 with 28–29 Nov matches replayed through the real tracker: live, finished, stop, rename, phone, dark, signed out |

### Task 1: helpers (`app.js`, inside the pure render helpers)

- `trackerLegChip(leg)`, `trackerLegMeter(leg)`, `trackerLegLine(leg)`, `renderTrackerLeg(leg)`: the nine states,
  plus a live leg with `count: null` (a greyed meter, "Waiting for the first … figures", never 0).
- `trackerBetSummary(bet)`: "1 won · 3 open", "Lost · 2 of 3 legs won", "Won · all 3 legs", "Stopped".
- `trackerDefaultName(kickoffISO)`: London day, plus " night" from 17:00.
- `trackerError(data, status)`: the API's `detail.message`, or one plain line.
- `trackerSlipLegs(legs)`: the POST body's legs, or null when a leg has no market.
- Test: `Scripts/tests/test_bet_tracker_web.js`, with the backend's real `bet-tracker.v1` shape.

### Task 2: the switch (`index.html`, `app.js`, `style.css`)

- A row under the slip's title, hidden while the tracker is off.
- Signed out: tapping opens sign-in. On: POST, then the name field. Off: DELETE.
- 403 `limit` and the other refusals show their message under the row.
- `fixtureId`, `home`, `away`, `kickoff` and `league` reach every slip leg that carries a market.
- Test: switch state helpers in the same test file.

### Task 3: the Tracked page (`index.html`, `app.js`, `style.css`)

- The nav tab and the mobile menu entry, `#tracked`, shown while the tracker is on.
- Live (tracking) and Finished (finished and stopped).
  - Desktop: a list beside the chosen bet, with its updates so far.
  - Phone: every bet open.
- Rename inline; Mute (when Telegram is linked); Stop following, with an in-page yes or no.
- The page refreshes every 60 s while it is open and a bet is live.
- Test: list and detail render in the same test file; screenshots on 8100 with a scratch tracker file.
