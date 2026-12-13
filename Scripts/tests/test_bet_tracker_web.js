// The bet tracker's slip switch and Tracked page (D143 phase 4): a leg's chip, meter and line in each
// bet-tracker.v1 state; the bet's summary; the default name; the API's errors; the slip's legs as the POST body.
// No browser or network.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../web_app/static/app.js'), 'utf8');
const esc = value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const helpersStart = source.indexOf('// ----- Pure render helpers');
const helpersEnd = source.indexOf('// ----- End of pure render helpers -----');
assert.ok(helpersStart >= 0 && helpersEnd > helpersStart);
const h = Function('esc', source.slice(helpersStart, helpersEnd)
  + 'return { trackerLegChip, trackerLegMeter, trackerLegLine, renderTrackerLeg, trackerBetSummary, trackerDefaultName,'
  + ' trackerError, trackerSlipLegs, trackerSlipRow, renderTrackerBet, renderTrackerList, renderTrackerDetail, renderTrackerEmpty };')(esc);
const text = html => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();

// A leg as the backend's store returns it (bet_tracker_store._leg).
const leg = over => ({ id: 1, event_id: '1557495', league: 'EPL', home_team: 'Newcastle', away_team: 'Manchester United',
  kickoff: '2026-12-02T20:15:00+00:00', market: 'cards', side: 'over', line: 3.5, label: 'Cards over 3.5', state: 'waiting',
  count: null, needed: null, minute: null, match_status: null, score: { home: null, away: null }, decided_at: null, note: null,
  ...over });

// Waiting: the kickoff, in London time.
const waiting = leg({});
assert.match(text(h.trackerLegChip(waiting)), /^Wed 20:15$/);
assert.match(h.trackerLegLine(waiting), /Kicks off Wed 20:15/);
assert.equal(h.trackerLegMeter(waiting), '', 'no count yet, no meter');

// Live Over: the minute in the chip, boxes for what it needs, "1 more card wins it".
const live = leg({ state: 'live', count: 3, needed: 4, minute: 52, match_status: '2H', score: { home: 1, away: 1 } });
assert.match(text(h.trackerLegChip(live)), /Live · 52'/);
assert.equal((h.trackerLegMeter(live).match(/<i class="f">/g) || []).length, 3);
assert.equal((h.trackerLegMeter(live).match(/<i/g) || []).length, 4);
assert.match(text(h.trackerLegLine(live)), /^3 of 4 · 1 more card wins it · 1–1$/);
// Half time reads HT.
assert.match(text(h.trackerLegChip(leg({ state: 'live', count: 5, needed: 12, minute: 45, match_status: 'HT' }))), /Live · HT/);

// Live with no count yet: a greyed meter and words, never 0.
const noCount = leg({ market: 'corners', label: 'Corners over 8.5', line: 8.5, state: 'live', count: null, needed: 9, minute: 9,
  match_status: '1H', score: { home: 0, away: 0 } });
assert.match(h.trackerLegMeter(noCount), /tk-meter wait/);
assert.equal((h.trackerLegMeter(noCount).match(/<i class="f">/g) || []).length, 0);
assert.match(text(h.trackerLegLine(noCount)), /Waiting for the first corners figures/);
assert.doesNotMatch(text(h.trackerLegLine(noCount)), /\b0 of\b/);

// Live Under: the room it has left.
const under = leg({ market: 'corners', side: 'under', line: 11.5, label: 'Corners under 11.5', state: 'live', count: 5, needed: 12,
  minute: 45, match_status: 'HT', score: { home: 1, away: 0 } });
assert.match(text(h.trackerLegLine(under)), /^5 so far · wins at 11 or fewer, 6 to spare · 1–0$/);
assert.equal((h.trackerLegMeter(under).match(/<i/g) || []).length, 12, '11 boxes of room and the one that loses it');

// Both teams to score: which side has scored.
const btts = leg({ market: 'btts', side: 'yes', line: null, label: 'Both teams to score: yes', state: 'live', count: 1, needed: 2,
  minute: 52, match_status: '2H', score: { home: 1, away: 0 }, home_team: 'Aston Villa', away_team: 'Everton' });
assert.match(text(h.renderTrackerLeg(btts)), /Aston Villa ✓/);
assert.match(text(h.trackerLegLine(btts)), /1–0 · Everton need a goal/);

// Decided legs.
const won = leg({ market: 'corners', label: 'Corners over 8.5', state: 'won', count: 9, needed: 9, minute: 90, match_status: 'FT',
  score: { home: 2, away: 0 }, decided_at: '2026-12-02T20:56:00+00:00' });
assert.match(text(h.trackerLegChip(won)), /^Won$/);
assert.match(text(h.trackerLegLine(won)), /^9 corners · needed 9 · 2–0$/);
const lost = leg({ market: 'corners', label: 'Corners over 9.5', state: 'lost', count: 7, needed: 10, match_status: 'FT', score: { home: 0, away: 2 } });
assert.match(text(h.trackerLegChip(lost)), /^Lost$/);
assert.match(h.trackerLegMeter(lost), /tk-meter lost/);
for (const [state, words] of [['half_won', 'Half won'], ['half_lost', 'Half lost'], ['stake_back', 'Stake back'], ['void', 'Void'], ['unknown', "Can't follow"]]) {
  assert.match(text(h.trackerLegChip(leg({ state }))), new RegExp(`^${words}$`));
}
const handicap = leg({ market: 'spreads', side: 'away', line: 0.5, label: 'Newcastle +0.5', state: 'won', count: 1, needed: null,
  match_status: 'FT', score: { home: 0, away: 1 } });
assert.equal(h.trackerLegMeter(handicap), '');
assert.match(text(h.trackerLegLine(handicap)), /^0–1 at full time$/);
// A leg decided before full time keeps the score and count of that moment, said with its minute, never "at full time".
const earlyBtts = leg({ market: 'btts', side: 'yes', line: null, label: 'Both teams to score: yes', state: 'won', count: 2, needed: 2,
  minute: 18, match_status: '1H', score: { home: 1, away: 1 } });
assert.equal(text(h.trackerLegLine(earlyBtts)), "1–1 at 18'");
const earlyCorners = leg({ market: 'corners', label: 'Corners over 8.5', state: 'won', count: 9, needed: 9, minute: 60, match_status: '2H',
  score: { home: 1, away: 1 } });
assert.equal(text(h.trackerLegLine(earlyCorners)), "9 corners by 60' · needed 9");
// A note from the server is shown as it comes.
const calledOff = leg({ state: 'void', match_status: 'ABD', note: 'Called off: most bookmakers void this leg.' });
assert.equal(text(h.trackerLegLine(calledOff)), 'Called off: most bookmakers void this leg.');
const postponed = leg({ state: 'waiting', match_status: 'PST', note: 'Postponed. This leg waits for the new date.' });
assert.equal(text(h.trackerLegLine(postponed)), 'Postponed. This leg waits for the new date.');
assert.match(text(h.trackerLegChip(postponed)), /^Postponed$/);
// Names are escaped.
assert.match(h.renderTrackerLeg(leg({ home_team: '<b>X</b>' })), /&lt;b&gt;X/);

// The bet's summary.
const bet = (over, legs) => ({ version: 'bet-tracker.v1', id: 7, name: 'Wednesday night', status: 'tracking', muted: false,
  created_at: '2026-12-02T19:12:00+00:00', updated_at: '2026-12-02T21:22:00+00:00', finished_at: null,
  summary: { legs: legs.length, won: legs.filter(l => l.state === 'won').length, lost: legs.filter(l => l.state === 'lost').length,
    void: 0, open: legs.filter(l => !['won', 'lost'].includes(l.state)).length }, legs, updates: [], ...over });
assert.equal(h.trackerBetSummary(bet({}, [won, live, btts, under])), '1 won · 3 open');
assert.equal(h.trackerBetSummary(bet({}, [live])), '1 open');
assert.equal(h.trackerBetSummary(bet({}, [waiting])), 'Waiting · 1 leg');
assert.equal(h.trackerBetSummary(bet({ status: 'finished' }, [won, won, lost])), 'Lost · 2 of 3 legs won');
assert.equal(h.trackerBetSummary(bet({ status: 'finished' }, [won, won])), 'Won · all 2 legs');
assert.equal(h.trackerBetSummary(bet({ status: 'stopped' }, [won, live])), 'Stopped · 1 won');
assert.equal(h.trackerBetSummary(bet({ muted: true }, [live])), '1 open · muted');

// The default name: the first kickoff's London day, "night" from 17:00.
assert.equal(h.trackerDefaultName(['2026-12-02T20:15:00+00:00', '2026-12-02T19:30:00+00:00']), 'Wednesday night');
assert.equal(h.trackerDefaultName(['2026-11-29T12:00:00+00:00']), 'Sunday');
assert.equal(h.trackerDefaultName(['2026-08-15T16:30:00+00:00']), 'Saturday night', 'London summer time: 17:30');
assert.equal(h.trackerDefaultName([]), 'My bet');

// The API's errors: its own message, or one plain line.
assert.deepEqual(h.trackerError({ detail: { kind: 'limit', message: 'A free account follows one bet at a time. Stop the one you have to follow this one.' } }, 403),
  { kind: 'limit', message: 'A free account follows one bet at a time. Stop the one you have to follow this one.' });
assert.deepEqual(h.trackerError({ detail: [{ msg: 'bad' }] }, 422), { kind: 'error', message: "Spix couldn't follow this bet. Please try again." });
assert.deepEqual(h.trackerError(null, 0), { kind: 'offline', message: "Spix couldn't be reached. Check your connection and try again." });

// The slip's legs as the POST body; a leg from the older lists (no market) can't be followed.
const slipLeg = { key: 'a', fixture: 'Newcastle vs Manchester United', fixtureId: '1557495', pick: 'Over 3.5 cards',
  leg: { market: 'cards', side: 'over', line: 3.5, chance: 0.6 },
  match: { home: 'Newcastle', away: 'Manchester United', kickoff: '2026-12-02T20:15:00+00:00', league: 'EPL' } };
assert.deepEqual(h.trackerSlipLegs([slipLeg]), [{ event_id: '1557495', market: 'cards', side: 'over', line: 3.5,
  home_team: 'Newcastle', away_team: 'Manchester United', kickoff: '2026-12-02T20:15:00+00:00', league: 'EPL' }]);
assert.equal(h.trackerSlipLegs([slipLeg, { key: 'b', fixture: 'A vs B', fixtureId: '9', pick: 'Over 2.5 Goals', leg: null }]), null);
assert.equal(h.trackerSlipLegs([]), null);
assert.equal(h.trackerSlipLegs([{ ...slipLeg, fixtureId: 'Newcastle vs Manchester United' }]), null, 'only a numeric event id');

// The slip's row in each state.
const row = state => text(h.trackerSlipRow(state));
assert.match(row({ on: false, telegram: false }), /^Follow these legs Spix keeps count on the Tracked page\.$/);
assert.match(row({ on: false, telegram: true }), /messages you on Telegram/);
assert.match(h.trackerSlipRow({ on: false }), /role="switch" aria-checked="false"/);
assert.match(h.trackerSlipRow({ on: true, bet: { id: 7, name: 'Wednesday night' } }), /aria-checked="true"/);
assert.match(h.trackerSlipRow({ on: true, bet: { id: 7, name: 'Wednesday night' } }), /value="Wednesday night"/);
assert.match(row({ on: true, bet: { id: 7, name: 'Wednesday night' } }), /Name this bet/);
assert.match(row({ on: false, blocked: 'old' }), /can't be followed/);
assert.match(h.trackerSlipRow({ on: false, blocked: 'old' }), /disabled/);
assert.match(row({ on: false, error: { message: 'A free account follows one bet at a time.' } }), /A free account follows one bet at a time\./);
assert.match(h.trackerSlipRow({ on: false, busy: true }), /aria-busy="true"/);

// A whole bet, the list and the detail; never a price, payout or bookmaker link.
const wed = bet({ updates: [{ at: '2026-12-02T19:12:00+00:00', kind: 'started', text: 'Following Wednesday night: 4 legs.' },
  { at: '2026-12-02T20:56:00+00:00', kind: 'leg_won', text: "Leg won · Liverpool v Sunderland: the 9th corner at 71'." }] }, [won, live, btts, under]);
const card = h.renderTrackerBet(wed, { telegram: true });
assert.match(text(card), /Wednesday night 1 won · 3 open/);
assert.equal((card.match(/class="tk-leg"/g) || []).length, 4);
assert.match(card, /data-tk-stop="7"/);
assert.match(card, /data-tk-mute="7"/);
assert.doesNotMatch(h.renderTrackerBet(wed, { telegram: false }), /data-tk-mute/, 'mute only with Telegram');
assert.doesNotMatch(text(card), /£|\$|€|odds|payout|cash/i);
const list = h.renderTrackerList([wed, bet({ id: 8, name: 'Thursday' }, [waiting])], 7);
assert.match(list, /data-tk-select="8"/);
assert.match(list, /aria-current="true"[^>]*>|class="tk-row on"/);
const detail = h.renderTrackerDetail(wed, { telegram: false });
assert.match(text(detail), /Updates so far/);
assert.match(text(detail), /Leg won · Liverpool v Sunderland/);
assert.ok(text(detail).indexOf('Leg won') < text(detail).indexOf('Following Wednesday night'), 'newest first');
// A stop asks first, in the page.
assert.match(h.renderTrackerBet(wed, { telegram: false, confirmStop: 7 }), /data-tk-stop-yes="7"/);
// Empty states.
assert.match(text(h.renderTrackerEmpty('tracking', true)), /Turn on "Follow these legs" in the slip/);
assert.match(text(h.renderTrackerEmpty('finished', true)), /No finished bets yet/);
assert.match(h.renderTrackerEmpty('tracking', false), /data-tk-login/);

// Every slip leg that carries a market also carries its match, so the POST can send the slip's own details.
assert.match(source, /match: \{ home: f\.home, away: f\.away, kickoff: f\.kickoff \|\| null, league: f\.league \|\| null \}/);
assert.match(source, /match: \{ home: fixture\.home, away: fixture\.away, kickoff: fixture\.kickoff \|\| null, league: fixture\.league \|\| null \}/);
assert.match(source, /grid: options\.grid \|\| null, match: options\.match \|\| null \}/);
// The switch sits under the slip's title and stays hidden until /api/bets answers.
const page = fs.readFileSync(path.join(__dirname, '../web_app/static/index.html'), 'utf8');
assert.match(page, /<div class="tk-slip hidden" id="trackerSlip"><\/div>/);

// The Tracked page: a tab and a menu entry, hidden while the tracker is off; #tracked opens it.
assert.match(page, /data-view="tracked" onclick="app\.switchTab\('tracked'\)"><span class="nav-roll"><span>Tracked<\/span><\/span>/);
assert.match(page, /data-view="tracked" onclick="mobileMenu\.go\('tracked'\)"/);
assert.match(page, /<section class="app-view hidden" id="viewTracked"/);
assert.match(page, /Get help from GamCare<\/a><\/p>\s*<\/section>\s*<!-- Best Bets View -->/);
const css = fs.readFileSync(path.join(__dirname, '../web_app/static/style.css'), 'utf8');
assert.match(css, /html:not\(\[data-tracker="on"\]\) \[data-view="tracked"\] \{ display: none !important; \}/);
assert.match(source, /tracked: 'viewTracked'/);
assert.match(source, /location\.hash === '#tracked' \? 'tracked'/);
// The page reloads every 60 s only while it is open, the tab is visible and no name is being typed.
assert.match(source, /appModule\.currentTab === 'tracked' && !document\.hidden && this\.renaming === null/);

console.log('bet tracker web: all checks passed');
