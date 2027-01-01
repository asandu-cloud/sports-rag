/* The Parlays tab (D175, owner 30 Dec): Spix's doubles and trebles from different matches, one at a time. Today and the
   14 days before it (a moving window: the rules may change, so older days leave the page), from /api/parlays/recent (D178).
   One tap puts a parlay in the slip; a slip that holds other bets is asked about first. The helpers are pure and tested in
   node (test_parlays_web.js). Uses timetable.js (ttStrip) and app.js (slip, recsMarketName). */
const PLY_TZ = undefined; // the reader's own zone, like the rest of the site
const plyEsc = value => String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const plyOdds = x => (Number.isFinite(x) ? x.toFixed(2) : '–');
const plyPct = x => `${Math.round(x * 100)}%`;
const plyTime = iso => new Intl.DateTimeFormat('en-GB', { timeZone: PLY_TZ, hour: '2-digit', minute: '2-digit', hour12: false }).format(new Date(iso));
const plyDay = iso => { const d = ttUtc(iso); return `${TT_WEEKDAYS[d.getUTCDay()]} ${d.getUTCDate()} ${TT_MONTHS[d.getUTCMonth()]}`; };
// 11:00 in Romania on that day, on the reader's clock: the picks come soon after.
function plyOut(date) {
  const noon = new Date(`${date}T12:00:00Z`), there = Number(new Intl.DateTimeFormat('en-GB', { timeZone: 'Europe/Bucharest', hour: '2-digit', hour12: false }).format(noon));
  return plyTime(new Date(noon.getTime() - (there - 11) * 36e5).toISOString());
}
const plyKind = p => (p.kind === 'mixed_double' ? 'Double' : p.kind === 'mixed_treble' ? 'Treble' : 'Parlay');
const plySettled = p => ['won', 'lost', 'void', 'ungraded'].includes(p.status);
const PLY_WORD = { won: 'Won', lost: 'Lost', void: 'Void', ungraded: 'Not settled' };
const PLY_ICON = {
  won: '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="m2.6 7.5 3 3 5.8-6.6"/></svg>',
  lost: '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="m3.4 3.4 7.2 7.2m0-7.2-7.2 7.2"/></svg>',
};
const plyMark = result => (PLY_ICON[result] ? `<span class="ply-mk ${result}">${PLY_ICON[result]}<span class="sr-only">${PLY_WORD[result]}</span></span>` : result === 'void' ? '<span class="ply-void">Void</span>' : '');

// A bet's reason: two numbers side by side, or one line. Spix bets that a run fades, so the heading says which way it
// should go: "Watford let in 2.1" beside "Wolves under 2.5 goals" would read backwards without it.
const plyCount = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
const plyNth = n => `${n}${(n % 100 > 10 && n % 100 < 14) || !(n % 10 in { 1: 1, 2: 1, 3: 1 }) ? 'th' : ['st', 'nd', 'rd'][n % 10 - 1]}`;
// Which side a result or handicap bet backs; null for goals, and for "either team to win".
const plyBacks = bet => (!['moneyline', 'spreads', 'double_chance'].includes(bet.market) ? null : { home: 'home', home_draw: 'home', away: 'away', draw_away: 'away' }[bet.side] || null);
function plyForm(bet, r, team) {
  const high = r.points > r.usual_points, backs = plyBacks(bet), up = backs === r.team;
  const row = title => ({ title, who: `${team} points a match`, value: r.points, league: r.usual_points, than: 'Usual', unit: `over ${plyCount(r.matches, 'match', 'matches')}` });
  if (!backs) return row(`${high ? 'Strong' : 'Poor'} run, likely to ${r.raises === 'goals' ? (high ? 'let in more' : 'score more') : high ? 'score less' : 'let in less'}`);
  if (up) return row(high ? 'Form better than the odds say' : 'Poor run, likely to pick up');
  return high || !r.win_streak ? row(`${high ? 'Strong' : 'Poor'} run, likely to cool`) : { title: 'Winning run, likely to cool', line: `${team} won ${r.win_streak} in a row` };
}
function plyReason(bet) {
  const r = bet.reason, has = (...names) => names.every(name => Number.isFinite(r[name]));
  if (!r) return null;
  const team = r.team === 'home' ? bet.home : bet.away, more = r.raises === 'goals';
  const shots = (title, did) => ({ title, who: `${team} ${did}, ${plyCount(r.matches, 'match', 'matches')}`, value: r.goals, whole: true, league: r.usual_goals, than: 'Usual from those shots', unit: 'goals' });
  switch (r.kind) {
    case 'strict_referee': return { title: 'Strict referee', who: r.referee, value: r.average, league: r.league_average, unit: 'cards a match' };
    case 'scoring_run': { // the first rules' days (before D179)
      if (!has(r.about)) return null;
      const high = r[r.about] > r.league_average, scored = r.about === 'scored';
      return { title: scored ? (high ? 'Scoring run, likely to cool' : 'Few goals lately, likely to pick up') : high ? 'Leaky run, likely to tighten' : 'Few let in lately, likely to rise',
        who: `${team} ${scored ? 'scored' : 'let in'}`, value: r[r.about], league: r.league_average, unit: 'goals a match' };
    }
    case 'form': return has('points', 'usual_points', 'matches') ? plyForm(bet, r, team) : null;
    // The last five matches can point the other way: `raises` says whether the run should fade or last.
    case 'finishing': {
      if (!has('goals', 'usual_goals', 'matches')) return null;
      const high = r.goals > r.usual_goals;
      return shots(`${high ? 'Sharp' : 'Poor'} finishing, likely to ${high === more ? 'last' : high ? 'cool' : 'pick up'}`, 'scored');
    }
    case 'keeping': {
      if (!has('goals', 'usual_goals', 'matches')) return null;
      const high = r.goals > r.usual_goals;
      return shots(`${high ? 'Leaky run' : 'Few let in lately'}, likely to ${high === more ? 'last' : high ? 'tighten' : 'rise'}`, 'let in');
    }
    case 'scoreless': return has('matches_without_goal') ? { title: 'Few goals lately, likely to pick up', line: `${team}: ${plyCount(r.matches_without_goal, 'match', 'matches')} without a goal` } : null;
    case 'rest': return has('days') ? { title: 'Short rest counts less than the odds say', line: `${team} played ${plyCount(r.days, 'day')} before` } : null;
    case 'nothing_to_play_for': return has('place', 'teams') ? { title: 'Little to play for, likely to score more', line: `${team}: ${plyNth(r.place)} of ${r.teams}, late in the season` } : null;
    case 'price': return { title: 'Picked on the odds alone', line: 'No run or trend behind this one' };
    default: return null;
  }
}
function plyBars(bet) {
  const r = plyReason(bet);
  if (!r) return '';
  if (r.line) return `<div class="ply-why"><h4>${r.title}</h4><p class="say">${plyEsc(r.line)}</p></div>`;
  const top = Math.max(r.value, r.league) || 1, row = (name, n, cls, whole) => `<p><span>${plyEsc(name)}</span><i class="${cls}" style="--v:${(n / top).toFixed(3)}" aria-hidden="true"></i><b>${whole ? n : n.toFixed(1)}</b></p>`;
  return `<div class="ply-why"><h4>${r.title}</h4>${row(r.who, r.value, 'own', r.whole)}${row(r.than || 'League', r.league, '')}<span class="sr-only">${r.unit}</span></div>`;
}

// One quiet line: the match, then its score once stored, with the cards for a card bet.
function plyMatch(bet) {
  const s = bet.score, c = bet.cards;
  const cards = s && c && bet.market.includes('cards') ? `, ${c.home + c.away} ${c.home + c.away === 1 ? 'card' : 'cards'}` : '';
  return `${plyEsc(bet.home)} ${s ? `<b>${s.home}–${s.away}</b>` : 'v'} ${plyEsc(bet.away)}${cards}`;
}
const plyCrest = src => (src ? `<img src="${plyEsc(src)}" alt="" loading="lazy">` : '<i></i>');

// ----- The slip -----
const plyFixture = bet => `${bet.home} vs ${bet.away}`;
const plyKey = bet => `${plyFixture(bet)}|${bet.label}`; // the slip's own key
const plyInSlip = (p, legs) => { const keys = new Set(legs.map(l => l.key)); return p.bets.every(b => keys.has(plyKey(b))); };
// The bets already in the slip that are not this parlay's.
const plyOthers = (p, legs) => { const own = new Set(p.bets.map(plyKey)); return legs.filter(l => !own.has(l.key)).length; };
const plyLeg = bet => [plyFixture(bet), bet.label, bet.typical_odds ?? null, recsMarketName(bet.market), {
  fixtureId: bet.event_id, leg: { market: bet.market, side: bet.side, line: bet.line, chance: bet.chance ?? null, worth: null },
  match: { home: bet.home, away: bet.away, kickoff: bet.kickoff || null, league: bet.league || null } }];

// ----- The days -----
const plyFirstKickoff = p => p.bets.map(b => b.kickoff).sort()[0];
// Under a date: how many won, or where the day stands. Nothing published is a dash.
function plyDayNote(day, today) {
  const all = day.parlays || [];
  if (!all.length) return '–';
  const done = all.filter(plySettled), won = done.filter(p => p.status === 'won').length;
  if (done.length === all.length) return `${won} of ${all.length}`;
  const open = all.filter(p => p.status === 'open' || p.status === 'odds_dropped').length;
  return open ? `${open} open` : day.date === today ? 'Playing' : 'Results due';
}
// The two weeks counted, from the live record only: replayed days (before 30 Dec) show, but never add to a total.
function plyRecord(days) {
  const done = days.filter(d => !d.replayed).flatMap(d => d.parlays || []).filter(p => p.status === 'won' || p.status === 'lost');
  const part = kind => { const l = done.filter(p => p.kind === kind); return l.length ? `<span><b>${l.filter(p => p.status === 'won').length} of ${l.length}</b> ${kind === 'mixed_double' ? 'doubles' : 'trebles'} won</span>` : ''; };
  if (!done.length) return '';
  const since = days.some(d => d.replayed) ? `since ${plyDay(days.find(d => !d.replayed).date)}` : 'in the last two weeks';
  return `<p class="ply-rec">${part('mixed_double')}${part('mixed_treble')}<span>${since}</span></p>`;
}
function plyEmpty(day, now) {
  const [title, words] = {
    not_yet: [`Today's parlays come out after ${plyOut(day.date)}`, "Spix waits for the morning odds and the referees' names."],
    nothing: [now ? 'No parlays today' : 'No parlays that day', day.matches === 0 ? 'There were no matches to pick from in the leagues Spix covers.'
      : 'Nothing was good enough. Spix leaves the day empty instead of filling it with weaker bets.'],
    missed: [now ? 'No parlays today' : 'No parlays that day', 'Spix could not finish its picks in time.'],
  }[day.day_status] || ['No parlays that day', 'There is no record for this day.'];
  return `<div class="ply-empty"><h2>${title}</h2><p>${words}</p></div>`;
}

// ----- One parlay in full. `ask`: the reader tapped Add while the slip holds other bets. -----
function plyFoot(p, legs, ask) {
  if (plySettled(p)) return p.provisional ? '<footer><p>From the live feed, to be confirmed in the morning.</p></footer>' : '';
  if (p.status === 'started') {
    const won = p.bets.filter(b => b.result === 'won').length;
    return `<footer><p>${p.bets.some(b => b.result === 'lost') ? 'One bet has lost, so this parlay cannot win.' : `${won ? `${won} of ${p.bets.length} bets in so far.` : `Started at ${plyTime(plyFirstKickoff(p))}.`} Each result comes soon after its match ends.`}</p></footer>`;
  }
  const dropped = p.status === 'odds_dropped', now = p.typical_now;
  const good = dropped ? `<p class="drop">${Number.isFinite(now) ? `The odds have dropped to about ${plyOdds(now)}.` : 'Bookmakers no longer offer all of it.'} It was good at ${plyOdds(p.good_at)} or higher.</p>` : `<p>Good at ${plyOdds(p.good_at)} or higher</p>`;
  if (plyInSlip(p, legs)) return `<footer><button type="button" class="ply-add on" data-ply-add aria-pressed="true">${PLY_ICON.won}Added</button>${good}</footer>`;
  const n = plyOthers(p, legs);
  if (ask && n) return `<footer class="ask" role="group" aria-label="Your slip has other bets"><p><b>Your slip already has ${n === 1 ? 'a bet' : `${n} bets`}.</b> Adding to it makes one bigger bet.</p><button type="button" class="ply-add main" data-ply-new>Start a new slip</button><button type="button" class="ply-add" data-ply-join>Add to it</button><button type="button" class="ply-link" data-ply-cancel>Cancel</button></footer>`;
  return `<footer><button type="button" class="ply-add${dropped ? '' : ' main'}" data-ply-add aria-pressed="false">Add to slip</button>${good}</footer>`;
}
function plyFull(p, legs, ask) {
  const over = plySettled(p), n = Math.round(1 / p.chance), odds = n > 1 ? `, about 1 in ${n}` : '';
  const says = over ? `${PLY_WORD[p.status]}. ${p.status === 'ungraded' ? 'A match went to extra time.' : `It had a ${plyPct(p.chance)} chance.`}` : `${plyPct(p.chance)} chance${odds}`;
  const total = p.status === 'won' && Number.isFinite(p.settled_odds) ? p.settled_odds : p.typical_odds;
  return `<article class="ply-full"><header><div><h2>${plyKind(p)}</h2><p>${says}</p></div><b class="ply-total${over && p.status !== 'won' ? ' off' : ''}">about ${plyOdds(total)}</b></header>
    <ol>${p.bets.slice().sort((a, b) => (a.kickoff < b.kickoff ? -1 : a.kickoff > b.kickoff ? 1 : 0)).map(b => `<li><time datetime="${plyEsc(b.kickoff)}">${plyTime(b.kickoff)}</time><div class="ply-leg"><div class="ply-bet"><span class="ply-crests" aria-hidden="true">${plyCrest(b.home_logo)}${plyCrest(b.away_logo)}</span><div><h3>${plyEsc(b.label)}</h3><p>${plyMatch(b)}</p></div><span class="ply-odds">${plyOdds(b.typical_odds)}</span>${plyMark(b.result)}</div>${plyBars(b)}</div></li>`).join('')}</ol>
    ${plyFoot(p, legs, ask)}</article>`;
}
function plyPage(data, view, legs) {
  const days = data.days || [], today = data.today, day = days.find(d => d.date === view.date) || days.at(-1);
  if (!day) return '<div class="ply-empty"><h2>No parlays yet</h2><p>The first ones will show here.</p></div>';
  const now = day.date === today, all = day.parlays || [], p = all.find(x => x.id === view.id) || all[0];
  const strip = `<div class="ply-strip" role="group" aria-label="Day">${ttStrip(days.map(d => d.date), today, (iso, cell) => { const d = days.find(x => x.date === iso), note = plyDayNote(d, today);
    return `<button type="button" class="tt-day" data-ply-day="${iso}" aria-pressed="${d === day}" aria-label="${cell.label}: ${note === '–' ? 'no parlays' : /of/.test(note) ? `${note} won` : note}">${cell.html}<small>${note}</small></button>`; })}</div>`;
  const list = all.length < 2 ? '' : `<nav class="ply-list" aria-label="Parlays">${all.map(x => `<button type="button" data-ply-pick="${plyEsc(x.id)}" aria-pressed="${x === p}"><span><b>${plyKind(x)}</b><small>${x.bets.map(b => plyEsc(b.label)).join(', ')}</small></span><span class="ply-odds">${plyOdds(x.typical_odds)}</span>${plyMark(x.status)}</button>`).join('')}</nav>`;
  return `${strip}${p ? `<div class="ply-one${list ? '' : ' single'}">${list}${plyFull(p, legs, view.ask)}</div>` : plyEmpty(day, now)}${plyRecord(days)}`;
}
// ----- End of pure helpers -----

const parlaysTab = {
  data: undefined,   // undefined while it loads, null when it failed
  view: { date: null, id: null, ask: false },
  _at: 0,
  _timer: null,
  _wired: false,

  _on: () => typeof appModule !== 'undefined' && appModule.currentTab === 'parlays' && !document.hidden,

  async show() {
    await Promise.resolve(); // let the router finish switching first
    this._wire();
    this.render(true);
    await this._load();
  },

  // Asked again when it is a minute old. While the tab is open: every minute if a parlay is running, since results come as
  // the matches end, otherwise every five. A failed refresh keeps the page.
  async _load() {
    clearTimeout(this._timer);
    if (!this.data || Date.now() - this._at > 60000) {
      const first = !this.data;
      try {
        const response = await fetch('/api/parlays/recent');
        if (!response.ok) throw new Error(String(response.status));
        const data = await response.json();
        // At midnight a reader on "today" moves on with it.
        if (this.data && data.today !== this.data.today && this.view.date === this.data.today) this.view.date = null;
        this.data = data;
        this._at = Date.now();
      } catch (e) { this.data = this.data || null; }
      this.render(first);
    }
    const running = this.data?.days?.some(d => (d.parlays || []).some(p => p.status === 'started'));
    if (this._on()) this._timer = setTimeout(() => this._on() && this._load(), running ? 61000 : 300000);
  },

  _parlay() {
    const day = this.data?.days?.find(d => d.date === this.view.date) || this.data?.days?.at(-1);
    return (day?.parlays || []).find(p => p.id === this.view.id) || day?.parlays?.[0] || null;
  },

  _add(fresh) {
    const p = this._parlay();
    if (!p) return;
    this.view.ask = false;
    slip.addAll(p.bets.map(plyLeg), { fresh });
    this.render();
  },

  _wire() {
    if (this._wired) return;
    this._wired = true;
    document.getElementById('parlaysBody').addEventListener('click', event => {
      const el = event.target.closest('[data-ply-day],[data-ply-pick],[data-ply-add],[data-ply-new],[data-ply-join],[data-ply-cancel],[data-ply-retry]');
      if (!el) return;
      const set = el.dataset;
      if ('plyRetry' in set) { this.data = undefined; this.render(); this._load(); return; }
      if (set.plyDay) this.view = { date: set.plyDay, id: null, ask: false };
      if (set.plyPick) { this.view.id = this.data.days.flatMap(d => d.parlays || []).find(p => String(p.id) === set.plyPick)?.id ?? null; this.view.ask = false; }
      if ('plyNew' in set) return this._add(true);
      if ('plyJoin' in set) return this._add(false);
      if ('plyAdd' in set) {
        const p = this._parlay();
        if (plyInSlip(p, slip.legs)) p.bets.forEach(b => slip.remove(plyKey(b)));
        else if (plyOthers(p, slip.legs)) this.view.ask = true;
        else return this._add(false);
      }
      if ('plyCancel' in set) this.view.ask = false;
      this.render(false, set.plyDay ? `[data-ply-day="${set.plyDay}"]` : set.plyPick ? `[data-ply-pick="${set.plyPick}"]` : this.view.ask ? '[data-ply-new]' : '[data-ply-add]');
    });
    document.addEventListener('visibilitychange', () => { if (this._on()) this._load(); });
  },

  // The slip changed somewhere else: the button follows.
  onSlipChange() { if (this._on() && this.data) this.render(); },

  render(newest = false, focus = null) {
    const body = document.getElementById('parlaysBody');
    if (!body) return;
    const at = body.querySelector('.ply-strip')?.scrollLeft, listAt = body.querySelector('.ply-list')?.scrollLeft;
    body.innerHTML = this.data === undefined ? '<p class="ply-rec">Loading parlays…</p>'
      : !this.data ? '<div class="ply-empty"><h2>Parlays could not load</h2><p>Try again in a minute.</p><button type="button" class="ply-link" data-ply-retry>Try again</button></div>'
      : plyPage(this.data, this.view, slip.legs);
    const strip = body.querySelector('.ply-strip'), list = body.querySelector('.ply-list');
    if (strip) strip.scrollLeft = newest || at === undefined ? strip.scrollWidth : at; // the newest day is on the right
    if (list) { // on narrow screens the list runs sideways: the chosen parlay stays in sight
      const on = list.querySelector('[aria-pressed="true"]'), left = on.offsetLeft - list.offsetLeft, right = left + on.offsetWidth;
      list.scrollLeft = Math.min(left, Math.max(listAt || 0, right - list.clientWidth));
    }
    if (focus) body.querySelector(focus)?.focus({ preventScroll: true });
  },
};
if (typeof window !== 'undefined') {
  window.spixParlays = parlaysTab;
  // Opened at #parlays: the router ran before this file loaded.
  if (typeof appModule !== 'undefined' && appModule.currentTab === 'parlays') parlaysTab.show();
}
