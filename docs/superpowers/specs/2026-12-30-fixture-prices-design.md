# Fixtures tab: the Prices tab with every market

**Status:** the owner approved the mockup on 30 Dec ("dropdown version looks good, go ahead and build it"): "Fixtures
Prices Tab", https://claude.ai/artifact/BSS9Ggvz55epLceqRrhLFv, the "Drop-downs" design.
**Decisions:** D176 (frontend: the tab), D177 (backend: the data below).

## What

Before, during and after a match, the tab shows what the bookmakers' prices were and how they moved: 19 markets and their
lines (about 200 prices) in place of four markets with one line each.

- **One chart at the top** follows the price that was tapped. It opens on the match's biggest move: the main bet with five
  bookmakers or more now, and three at first, whose chance (1 / price) grew most. The band runs from the lowest to the
  highest bookmaker. It stays in view while the lists scroll.
- **Time.** Dragging along the chart, or the arrow keys, sets every price on the tab to that moment. "Replay" plays the run
  to kickoff; with reduced motion it only goes to the start.
- **Six markets as rows:** Result, Goals, Both teams score, Handicap, Corners, Cards. Closed, a row shows its main bet, its
  small line and first and last price. One is open at a time, with a menu for its versions (both teams, one team, a half,
  handicap) and five lines around the main one, or all.
- **The score.** Bets the score has decided are marked: in lime with a check when in, quiet when lost. During a match that is
  goals only; corners and cards wait for full time. Nothing is marked after extra time, since bets settle on 90 minutes.
- **First price:** the first update with three bookmakers, or as many as ever priced that bet.
- Prices stop at kickoff. Spix does not store prices during a match.

Approaches: rows that open (picked by the owner), or six buttons with one market showing.

## Data (D177)

`GET /api/fixtures-tab/match/{event_id}/prices`, asked when the tab is opened. 404 as the match route does; `markets: {}`
when nothing is archived.

```
{"schema_version": "fixture-prices.v1", "event_id", "kickoff", "frozen": bool, "times": ["2026-12-20T04:10:28+00:00", …],
 "markets": {"goals": {"2.5": {"over": [[0, 1.91, 1.85, 1.95, 6], [3, 1.75, 1.68, 1.81, 8]], "under": […]}},
             "moneyline": {"": {"home": […], "draw": […], "away": […]}}, …}}
```

- `times`: every archived update with quotes, up to kickoff once it has passed, oldest first. No thinning.
- Markets: `moneyline`, `goals`, `btts`, `spreads`, `corners` and the 14 of `new_markets.MARKETS`, under those names and sides.
- Lines: totals at half lines only (0.5, 1.5, …); handicaps at half lines and 0, keyed by the **home** side's line ("-0.5",
  "0", "1.5"), the away side being its opposite. `""` for a market without lines.
- A side's list holds changes only: `[index in times, middle, lowest, highest, bookmakers]`, a new entry when any of the four
  changes. Between entries the last one stands, also when an update left the bet out.
- Only lines whose every side is priced in the last update.
- `half_time` in the match route: also during the second half, not only at full time.

The match route's `prices.markets` and `prices.history` are unused once this ships; they can go in a later release.

## Progress

| Task | Status | Commits | Tests |
|---|---|---|---|
| 1. The Prices tab | Done | 250f959, this one | 37 JS files |
| 2. Checked against D177 | Done | this one | 91 matches, 37,926 states |

## Checks

JS tests on three real matches: main line, biggest move, first price, what a score decides, extra time, moving in time,
missing data. Real-data screenshots on desktop, phone and dark; drag, keyboard, replay, a live refresh with a menu open.
