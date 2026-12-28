// The timetable day strip (D145, owner 4 Dec): large date numbers, the weekday under them, grouped into weeks that
// start on Monday. Shared by Matchday, Best Bets and Fixtures. Dates are the real strip of Fri 4 Dec 2026.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
// SPIX_STATIC points the checks at another copy of the files (used to prove they fail on the old look).
const STATIC = process.env.SPIX_STATIC || path.join(__dirname, '../web_app/static');
const source = fs.readFileSync(path.join(STATIC, 'timetable.js'), 'utf8');
const css = fs.readFileSync(path.join(STATIC, 'timetable.css'), 'utf8');
const style = fs.readFileSync(path.join(STATIC, 'style.css'), 'utf8');
const html = fs.readFileSync(path.join(STATIC, 'index.html'), 'utf8');
const tt = Function(source + 'return { ttWeekName, ttWeeks, ttDayCell, ttStrip };')();
const TODAY = '2026-12-04';
const range = (from, days) => Array.from({length: days}, (_, i) => new Date(Date.parse(from + 'T00:00:00Z') + i * 864e5).toISOString().slice(0, 10));

// Week names: Monday to Sunday around today; further weeks by their Monday.
assert.equal(tt.ttWeekName('2026-12-04', TODAY), 'This week');
assert.equal(tt.ttWeekName('2026-11-30', TODAY), 'This week');
assert.equal(tt.ttWeekName('2026-12-06', TODAY), 'This week');
assert.equal(tt.ttWeekName('2026-11-29', TODAY), 'Last week');
assert.equal(tt.ttWeekName('2026-11-23', TODAY), 'Last week');
assert.equal(tt.ttWeekName('2026-12-07', TODAY), 'Next week');
assert.equal(tt.ttWeekName('2026-12-13', TODAY), 'Next week');
assert.equal(tt.ttWeekName('2026-12-14', TODAY), 'Week of 14 Dec');
assert.equal(tt.ttWeekName('2026-11-22', TODAY), 'Week of 16 Nov');
// On a Sunday the week still ends today; on a Monday it starts today.
assert.equal(tt.ttWeekName('2026-12-07', '2026-12-06'), 'Next week');
assert.equal(tt.ttWeekName('2026-12-06', '2026-12-07'), 'Last week');

// Fixtures: 7 days back, 7 ahead, across the month: 3 + 7 + 5 days.
const fixtures = tt.ttWeeks(range('2026-11-27', 15), TODAY);
assert.deepEqual(fixtures.map(w => [w.name, w.now, w.dates.length]), [['Last week', false, 3], ['This week', true, 7], ['Next week', false, 5]]);
assert.deepEqual(fixtures[1].dates, range('2026-11-30', 7));
// Matchday: from today, a week ahead; the first group holds only what is left of this week.
const matchday = tt.ttWeeks(range(TODAY, 7), TODAY);
assert.deepEqual(matchday.map(w => [w.name, w.dates[0], w.dates.length]), [['This week', '2026-12-04', 3], ['Next week', '2026-12-07', 4]]);

// The cell: the date large, the weekday (or yesterday, today, tomorrow) under it, and a full spoken label.
const cell = tt.ttDayCell(TODAY, TODAY);
assert.equal(cell.html, '<span class="tt-d">4</span><span class="tt-w">Today</span>');
assert.equal(cell.label, 'Today, Fri 4 Dec');
assert.equal(tt.ttDayCell('2026-12-03', TODAY).label, 'Yesterday, Thu 3 Dec');
assert.equal(tt.ttDayCell('2026-12-05', TODAY).html, '<span class="tt-d">5</span><span class="tt-w">Tomorrow</span>');
assert.deepEqual(tt.ttDayCell('2026-11-30', TODAY), {html: '<span class="tt-d">30</span><span class="tt-w">Mon</span>', label: 'Mon 30 Nov'});

// The strip: one block per week with its name, this week marked; the caller draws each button around the cell.
const strip = tt.ttStrip(range('2026-11-27', 15), TODAY, (iso, c) => `<button data-day="${iso}" aria-label="${c.label}">${c.html}</button>`);
assert.match(strip, /^<div class="tt-days">/);
assert.equal((strip.match(/class="tt-week/g) || []).length, 3);
assert.equal((strip.match(/<button /g) || []).length, 15);
assert.match(strip, /<div class="tt-week now"><span class="tt-wk">This week<\/span><div class="tt-wdays"><button data-day="2026-11-30" aria-label="Mon 30 Nov">/);
assert.match(strip, /<div class="tt-week"><span class="tt-wk">Last week<\/span>/);

// The look: shared tokens in style.css, token colours only, the chosen day by aria-pressed, loaded before app.js.
for (const token of ['--tt-size', '--tt-weight', '--tt-track', '--tt-bar']) assert.match(style, new RegExp(`${token}:`));
for (const cls of ['.tt-days', '.tt-week', '.tt-wk', '.tt-wdays', '.tt-day', '.tt-d', '.tt-w']) assert.ok(css.includes(cls), cls);
assert.match(css, /\.tt-day\[aria-pressed="true"\]/);
assert.doesNotMatch(css.replace(/\/\*[^]*?\*\//g, ''), /#[0-9a-fA-F]{3,8}\b|rgb\(/);
assert.match(html, /timetable\.css\?v=tt-\d{8}[a-z]/);
assert.ok(html.indexOf('/static/timetable.js?v=tt-') > 0 && html.indexOf('/static/timetable.js?v=tt-') < html.indexOf('/static/app.js?v='));
console.log('timetable day strip: ok');

// The tab look: a rule's body, so checks can read one control at a time.
const rule = (text, selector) => {
  const flat = text.replace(/\/\*[^]*?\*\//g, '');
  const at = flat.search(new RegExp(`(^|[}\\s])${selector.replace(/[.[\]()"=*]/g, m => '\\' + m)}\\s*\\{`));
  assert.ok(at >= 0, `no rule for ${selector}`);
  const open = flat.indexOf('{', at);
  return flat.slice(open + 1, flat.indexOf('}', open));
};
const tabLook = (text, selector) => {
  const body = rule(text, selector);
  assert.match(body, /text-transform:\s*uppercase/, `${selector} in small capitals`);
  assert.match(body, /letter-spacing:\s*var\(--tt-track\)/, `${selector} tracking`);
  assert.doesNotMatch(body, /border-radius:\s*(?!0[;\s])[1-9]/, `${selector} square`);
};

// Task 2: Matchday and Best Bets share the date strip; the league filter and the match page's market tabs.
{
  const app = fs.readFileSync(path.join(STATIC, 'app.js'), 'utf8');
  const build = app.slice(app.indexOf('_buildDateStrips() {'), app.indexOf('_setActiveDate(offset) {'));
  assert.match(build, /ttStrip\(days, days\[0\]/);
  assert.match(build, /class="date-chip tt-day/);
  assert.match(build, /aria-pressed="\$\{on\}"/);
  assert.match(build, /aria-label="\$\{cell\.label\}"/);
  assert.doesNotMatch(style.replace(/\/\*[^]*?\*\//g, ''), /\.date-chip\s*\{/);
  // D165 (owner, 27 Dec): Matchday alone goes back to rounded dates, leagues and cards. The shared strip and the
  // other tabs stay square, so every rounded rule for the shared pieces names #viewFixtures.
  assert.match(rule(style, '.league-chip'), /border-radius:\s*22px/);
  assert.match(rule(style, '.league-chip.active'), /background:\s*#0246A4/i);
  assert.match(rule(style, '#viewFixtures .tt-day'), /border-radius:\s*24px/);
  assert.match(rule(style, '#viewFixtures .fx-search-box'), /border-radius:\s*14px/);
  assert.match(rule(style, '.match-read-fixture-card'), /border-radius:\s*16px/);
  for (const line of style.split('\n').filter(l => /^[^/*]*\.tt-/.test(l) && l.includes('{'))) assert.match(line, /^(#viewFixtures |\.date-strip \.tt-days )/, 'the shared strip is only restyled inside Matchday');
  tabLook(style, '.market-tab');
  assert.match(rule(style, '.market-tab.active::after'), /height:\s*var\(--tt-bar\)/);
  assert.match(rule(style, '.fx-search-box'), /border-radius:\s*2px/);
  console.log('timetable, Matchday: ok');
}

// Task 3: Fixtures' day strip, league list and the match panel's tabs.
{
  const js = fs.readFileSync(path.join(STATIC, 'fixtures-tab.js'), 'utf8');
  const fxCss = fs.readFileSync(path.join(STATIC, 'fixtures-tab.css'), 'utf8');
  const render = js.slice(js.indexOf('  render(centre = false) {'));
  assert.match(render, /ttStrip\(strip\.map\(d => d\.date\), today,/);
  assert.match(render, /class="fx-daybtn tt-day\$\{on \? ' on' : ''\}" data-fx-day="\$\{date\}" aria-pressed="\$\{on\}" aria-label="\$\{cell\.label\}"/);
  assert.doesNotMatch(fxCss.replace(/\/\*[^]*?\*\//g, ''), /\.fx-daybtn[\s.{:]/);
  tabLook(fxCss, '.fx-tabs button');
  assert.match(rule(fxCss, '.fx-tabs button.on::after'), /height:\s*var\(--tt-bar\)/);
  assert.match(rule(fxCss, '.fx-side-item'), /border-radius:\s*0/);
  assert.match(rule(fxCss, '.fx-side-item.on'), /border-left-color:\s*var\(--accent\)/);
  assert.match(rule(fxCss, '.fx-find'), /border-radius:\s*2px/);
  console.log('timetable, Fixtures: ok');
}

// Task 4: the Research Area (its own minified stylesheet in a shadow root; the tokens inherit from style.css).
{
  const rs = fs.readFileSync(path.join(STATIC, 'research/research.css'), 'utf8');
  for (const sel of ['.area-navigation a', '.stat-tabs button', '.research-home .tabs button', '.segmented button',
    '.mchip', '.mkts button']) tabLook(rs, sel);
  assert.match(rule(rs, '.segmented'), /border-bottom:1px solid var\(--border\)/);
  assert.doesNotMatch(rule(rs, '.segmented'), /background/);
  assert.match(rule(rs, '.lines .segmented button'), /font-size:26px.*font-stretch:var\(--display-stretch\)/);
  assert.match(rule(rs, '.research-home .recent .chip'), /text-decoration:underline/);
  for (const sel of ['.segmented button[aria-pressed=true]::after', '.mchip[aria-pressed="true"]::after',
    '.mkts button[aria-current=true]::after', '.match .pr-pill[aria-current="true"]::after']) assert.match(rule(rs, sel), /height:var\(--tt-bar\)/, sel);
  assert.match(rs, /\.research-home \.league-chips \.chip,\.rh-pills button,\.pp-pills button\{[^}]*border-radius:22px/, 'round, as on Matchday (D166)');
  assert.match(rule(rs, '.match .pr-pill'), /border-radius:0/);
  assert.match(html, /research\/research\.js\?v=research-20261228d/);
  console.log('timetable, Research Area: ok');
}

// Task 5: the Tracked page's Open and Settled tabs.
tabLook(style, '.tk-tabs button');
assert.doesNotMatch(rule(style, '.tk-tabs'), /background/);
assert.match(rule(style, '.tk-tabs button[aria-selected="true"]::after'), /height: var\(--tt-bar\)/);
console.log('timetable, Tracked: ok');
