# Timetable controls (D145) Implementation Plan

> Executed inline by the frontend session (owner, 4 Dec: "looks good, lets implement these into the website").

**Goal:** One square "timetable" look for every row you choose from: day strips become large date numbers grouped by
week (D4 + D5), and every tab, filter and toggle becomes small capitals with one cobalt bar under the chosen item.

**Spec:** the owner-approved mockup https://claude.ai/artifact/BwtUWhN1mhS8QhtrsZTgx5 (default state: "D4 + D5",
"New"), with the variations at https://claude.ai/artifact/QKdC15mGDbjDJTfQz1VnKn (D4, D5).

**Architecture:** Shared values as tokens in `style.css` (`--tt-size`, `--tt-weight`, `--tt-track`, `--tt-bar`); custom
properties inherit into the Research Area's shadow root, so its rules use the same tokens. The day strips share
`timetable.js` (week grouping and the day cell, plain globals like `lineups.js`) and `timetable.css`. Every other
control keeps its class and its JS and is restyled in its own stylesheet.

## Global constraints

- Display only: no route, data or pick changes. No `.env` change.
- Class prefix `tt-` (checked unused on 4 Dec across every static .css, .js and .html).
- Colours from tokens only; both themes; phone width with no page overflow.
- Tap targets stay at least 44px high.
- Weeks start on Monday. Week names: "Last week", "This week", "Next week", otherwise "Week of 14 Dec".
- A chosen day keeps `aria-pressed="true"`; each day button carries a full spoken label ("Today, Fri 4 Dec").
- Bump the cache tag of every served file a commit changes.

## Review focus

1. A strip that starts mid-week (Matchday opens on Friday): the first group has only the days left in that week.
2. Fixtures' strip crosses a month (27 Nov to 11 Dec): numbers 30, 1 sit side by side under one week name.
3. The chosen day is scrolled into view on phones in both strips.
4. Long market names ("Shots on target", "All competitions") do not wrap inside a tab.
5. The Research Area's shadow root sees the `--tt-*` tokens.

## Tasks

1. **Shared day strip:** tokens in `style.css`, `timetable.js` (`ttWeekName(iso, todayIso)`,
   `ttWeeks(isos, todayIso)`, `ttDayCell(iso, todayIso)`), `timetable.css`, loaded in `index.html`. Test
   `test_timetable_web.js`.
2. **Matchday and Best Bets:** the date strip (shared by both) on `ttWeeks`/`ttDayCell`; the league filter and the match
   page's market tabs in the tab look; the search box square.
3. **Fixtures:** the day strip on `ttWeeks`/`ttDayCell`; the league list as square rows with a cobalt edge; the panel
   tabs in the tab look; the search square.
4. **Research Area:** section tabs, name suggestions as links, competition filter, season-leader and statistic tabs,
   period/venue/count toggles, the line as large numbers, team-page and match-page market tabs, the played-match strip
   and its market tabs, the search square. One new research cache tag across its files.
5. **Tracked:** the Open/Settled tabs in the tab look.

## Progress

| Task | Status | Commits | Tests |
|---|---|---|---|
| 1 Shared day strip | Done | 1adb0e2, done | test_timetable_web.js ok; 27/27 JS files |
| 2 Matchday and Best Bets | Done | d1abbad, done | test_timetable_web.js Matchday block; 27/27 JS files |
| 3 Fixtures | Done | 0bf7e9d, done | test_timetable_web.js Fixtures block; 27/27 JS files |
| 4 Research Area | Done | 5456d10, done | test_timetable_web.js Research Area block; 27/27 JS files |
| 5 Tracked | Done | c9019c7, done | test_timetable_web.js Tracked block; 27/27 JS files |
