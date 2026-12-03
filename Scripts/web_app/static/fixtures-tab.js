/* The Fixtures tab (D144, owner 3 Dec): every match in Spix's leagues by day, like Flashscore or Sofascore, with
   Spix's layer on top (the read, picks won, the result prices). The rows come from /api/fixtures/day/{date} and
   the panel from /api/fixtures/match/{event_id} (backend, behind its own switch; the tab stays hidden while the day
   route answers 404). The helpers below are pure and tested in node (test_fixtures_tab_web.js). */
const FX_TZ = 'Europe/London';
// The board's league order (app.js, appModule.LEAGUES), with each league's name and country for the group heads.
// [key, name, country, API-Football league id for /static/league-logos/{id}.png]
const FX_LEAGUES = [
  ['EPL', 'Premier League', 'England', 39], ['Championship', 'Championship', 'England', 40], ['LaLiga', 'La Liga', 'Spain', 140],
  ['SerieA', 'Serie A', 'Italy', 135], ['Bundesliga', 'Bundesliga', 'Germany', 78], ['Ligue1', 'Ligue 1', 'France', 61],
  ['Eredivisie', 'Eredivisie', 'Netherlands', 88], ['PrimeiraLiga', 'Primeira Liga', 'Portugal', 94], ['SuperLig', 'Süper Lig', 'Turkey', 203],
  ['BelgianProLeague', 'Jupiler Pro League', 'Belgium', 144], ['UCL', 'Champions League', 'Europe', 2], ['UEL', 'Europa League', 'Europe', 3],
  ['UECL', 'Conference League', 'Europe', 848],
];
const FX_MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const FX_FAST = 60 * 1000, FX_SLOW = 5 * 60 * 1000;
const FX_ORDER = FX_LEAGUES.map(l => l[0]);
// API-Football's short status codes, by what the row shows.
const FX_LIVE = ['1H', '2H', 'ET', 'BT', 'P', 'LIVE'];
const FX_DONE = ['FT', 'AET', 'PEN', 'AWD', 'WO'];
const FX_STOP = ['INT', 'SUSP'];
const FX_OFF = ['PST', 'CANC', 'ABD'];
const FX_WEEKDAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];

const fxEsc = value => String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fxPrice = x => (x == null || !Number.isFinite(Number(x)) ? '–' : Number(x).toFixed(2));
const fxFold = s => String(s || '').normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase();

// "20:00" and "Thu" in London time.
function fxLondon(iso, part) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  if (part === 'day') return new Intl.DateTimeFormat('en-GB', { timeZone: FX_TZ, weekday: 'short' }).format(d);
  return new Intl.DateTimeFormat('en-GB', { timeZone: FX_TZ, hour: '2-digit', minute: '2-digit', hour12: false }).format(d);
}

// What the row shows: NS, LU (line-ups named), LIVE, HT, FT, STOP (interrupted) or OFF (postponed, called off).
function fxPhase(entry) {
  const s = entry?.status || 'NS';
  if (s === 'HT') return 'HT';
  if (FX_LIVE.includes(s)) return 'LIVE';
  if (FX_DONE.includes(s)) return 'FT';
  if (FX_STOP.includes(s)) return 'STOP';
  if (FX_OFF.includes(s)) return 'OFF';
  return entry?.lineups_confirmed ? 'LU' : 'NS';
}

// The time, the minute, or the state in words. A live match whose minute the feed has not sent yet reads "Live".
function fxClock(entry) {
  const s = entry?.status, phase = fxPhase(entry);
  if (phase === 'NS' || phase === 'LU') return fxLondon(entry.kickoff);
  if (phase === 'HT') return 'HT';
  if (phase === 'STOP') return 'Stopped';
  if (phase === 'OFF') return 'Called off';
  if (phase === 'FT') return s === 'AET' ? 'AET' : s === 'PEN' ? 'Pens' : 'FT';
  if (s === 'P') return 'Pens';
  if (s === 'BT') return 'Break';
  if (entry.elapsed == null) return 'Live';
  return entry.extra ? `${entry.elapsed}+${entry.extra}'` : `${entry.elapsed}'`;
}

function fxCrest(team) {
  return team?.logo ? `<img class="fx-crest" src="${fxEsc(team.logo)}" alt="" loading="lazy">` : '<span class="fx-crest"></span>';
}

// One match as a row: time or minute, both teams, the score, the three result prices, and Spix's tag.
function fxRow(entry, { selected = false, flash = false } = {}) {
  const phase = fxPhase(entry), clock = fxClock(entry);
  const g = entry.goals || {}, reds = entry.red_cards || {};
  const played = phase === 'LIVE' || phase === 'HT' || phase === 'FT' || (phase === 'STOP' && g.home != null);
  const done = phase === 'FT', off = phase === 'STOP' || phase === 'OFF';
  const won = done ? (g.home > g.away ? 'home' : g.away > g.home ? 'away' : 'draw') : null;

  let time;
  if (phase === 'NS') time = `<span class="fx-t">${clock}${entry.read?.status === 'out' ? '<span class="fx-readdot"></span>' : ''}</span>`;
  else if (phase === 'LU') time = `<span class="fx-t soon">${clock}<small>Line-ups</small></span>`;
  else if (phase === 'HT') time = '<span class="fx-t"><span class="fx-min ht">HT</span></span>';
  else if (phase === 'LIVE') time = `<span class="fx-t"><span class="fx-min"><i></i>${clock}</span></span>`;
  else if (done) time = `<span class="fx-t done">${clock}</span>`;
  else time = `<span class="fx-t done">${fxLondon(entry.kickoff)}</span>`;

  const team = (side, t) => `<span class="fx-tm${won === side ? ' w' : ''}">${fxCrest(t)}<span class="fx-n">${fxEsc(t?.name)}</span>${'<span class="fx-rc" title="Red card"></span>'.repeat(Math.max(0, Number(reds[side]) || 0))}</span>`;
  const score = played ? `<span class="fx-sc"><span>${g.home ?? ''}</span><span>${g.away ?? ''}</span></span>` : '<span class="fx-sc"></span>';
  const result = entry.prices?.result || null;
  const cell = side => {
    if (!result?.[side]) return '<span class="fx-px na">–</span>';
    const cls = won === side ? ' won' : off ? ' struck' : phase === 'LIVE' || phase === 'HT' ? ' dim' : '';
    return `<span class="fx-px${cls}">${fxPrice(result[side].middle)}</span>`;
  };

  let tag = '';
  if (phase === 'STOP') tag = '<span class="fx-chip off">Stopped</span>';
  else if (phase === 'OFF') tag = '<span class="fx-chip off">Called off</span>';
  else if (done && entry.picks?.total) tag = `<span class="fx-tally">${entry.picks.won}/${entry.picks.total}</span><small>picks won</small>`;
  else if (!done && phase !== 'LIVE' && phase !== 'HT') {
    if (entry.read?.status === 'out') tag = '<span class="fx-chip read">Read</span>';
    else if (entry.read?.status === 'waiting' && entry.read.opens_at) {
      tag = `<span class="fx-chip later">Read ${fxLondon(entry.read.opens_at, 'day')} ${fxLondon(entry.read.opens_at)}</span>`;
    }
  }

  const cls = ['fx-row', selected ? 'sel' : '', flash ? 'goal' : '', off ? 'off' : ''].filter(Boolean).join(' ');
  return `<button type="button" class="${cls}" data-event="${fxEsc(entry.event_id)}">${time}<span class="fx-teams">${team('home', entry.home)}${team('away', entry.away)}</span>${score}${cell('home')}${cell('draw')}${cell('away')}<span class="fx-st">${tag}</span></button>`;
}

// The day strip: 7 days back, today, 7 ahead, as London calendar dates ("YYYY-MM-DD").
function fxDays(todayISO) {
  const [y, m, d] = todayISO.split('-').map(Number);
  const days = [];
  for (let i = -7; i <= 7; i += 1) {
    const at = new Date(Date.UTC(y, m - 1, d + i));
    const short = FX_WEEKDAYS[at.getUTCDay()];
    const label = i === -1 ? 'Yesterday' : i === 0 ? 'Today' : i === 1 ? 'Tomorrow' : `${short} ${at.getUTCDate()}`;
    days.push({ date: at.toISOString().slice(0, 10), label, short });
  }
  return days;
}

// The day's matches by league, in the board's order; by kickoff, then home team, inside a league. The search matches
// either team, ignoring case and accents.
function fxGroups(matches, { league = 'all', query = '' } = {}) {
  const q = fxFold(query).trim();
  const shown = (matches || []).filter(m => (league === 'all' || m.league === league)
    && (!q || fxFold(m.home?.name).includes(q) || fxFold(m.away?.name).includes(q)));
  const rank = k => { const i = FX_ORDER.indexOf(k); return i < 0 ? FX_ORDER.length : i; };
  const keys = [...new Set(shown.map(m => m.league))].sort((a, b) => rank(a) - rank(b) || String(a).localeCompare(String(b)));
  return keys.map(key => {
    const info = FX_LEAGUES.find(l => l[0] === key) || [key, key, ''];
    const list = shown.filter(m => m.league === key)
      .sort((a, b) => String(a.kickoff).localeCompare(String(b.kickoff)) || String(a.home?.name).localeCompare(String(b.home?.name)));
    return { league: key, name: info[1], country: info[2], matches: list };
  });
}

function fxEmpty(dayLabel) {
  return `No matches in Spix's leagues on ${dayLabel}.`;
}

// The note beside the day's name: live matches first, then a past day's finished count, then the reads out.
function fxNote(matches, past) {
  const list = matches || [];
  const live = list.filter(m => ['LIVE', 'HT'].includes(fxPhase(m))).length;
  if (live) return `${live} live`;
  if (past) return `${list.filter(m => fxPhase(m) === 'FT').length} finished`;
  return `${list.filter(m => m.read?.status === 'out').length} of ${list.length} reads out`;
}

// A live poll (?live=1) sends only the fields that move: they merge into the day's entries by id, the rest is kept.
// A failed poll (null) keeps the last list as it was.
function fxMerge(oldMatches, liveMatches) {
  if (!liveMatches) return oldMatches;
  const fresh = new Map(liveMatches.map(m => [String(m.event_id), m]));
  return oldMatches.map(m => (fresh.has(String(m.event_id)) ? { ...m, ...fresh.get(String(m.event_id)) } : m));
}

// The matches whose goals went up since the last poll: their rows flash.
function fxGoals(oldMatches, newMatches) {
  const total = m => (Number(m?.goals?.home) || 0) + (Number(m?.goals?.away) || 0);
  const before = new Map((oldMatches || []).map(m => [String(m.event_id), total(m)]));
  const ids = new Set();
  for (const m of newMatches || []) {
    const id = String(m.event_id);
    if (before.has(id) && total(m) > before.get(id)) ids.add(id);
  }
  return ids;
}

// How long until the next ask: every minute on today while a match is live, or is due to kick off within 15 minutes
// (until 3 hours after its kickoff, in case the feed is slow to move it on); every 5 minutes otherwise.
function fxPollDelay(matches, dateISO, todayISO, now = Date.now()) {
  if (dateISO !== todayISO) return FX_SLOW;
  const busy = (matches || []).some(m => {
    const phase = fxPhase(m);
    if (phase === 'LIVE' || phase === 'HT') return true;
    if (phase !== 'NS' && phase !== 'LU') return false;
    const kickoff = Date.parse(m.kickoff);
    return Number.isFinite(kickoff) && kickoff - now <= 15 * 60 * 1000 && now - kickoff < 3 * 60 * 60 * 1000;
  });
  return busy ? FX_FAST : FX_SLOW;
}

function fxUpdated(generatedAt) {
  return generatedAt ? `Updated ${fxLondon(generatedAt)}` : '';
}

function fxLeagueLogo(key) {
  const info = FX_LEAGUES.find(l => l[0] === key);
  return info ? `/static/league-logos/${info[3]}.png` : '';
}

// A league's head over its rows, with the 1 X 2 column names.
function fxLeagueHead(group) {
  const logo = fxLeagueLogo(group.league);
  return `<div class="fx-lg">${logo ? `<img src="${logo}" alt="">` : ''}<span class="c">${fxEsc(group.country)}</span><span class="nm">${fxEsc(group.name)}</span><span class="cols" aria-hidden="true"><span>1</span><span>X</span><span>2</span><span></span></span></div>`;
}

// The sidebar's leagues: how many matches each has on the day, and how many are live.
function fxLeagueCounts(matches) {
  return fxGroups(matches, {}).map(g => ({ league: g.league, name: g.name, count: g.matches.length,
    live: g.matches.filter(m => ['LIVE', 'HT'].includes(fxPhase(m))).length }));
}

// "Thu 3 Dec" for a "YYYY-MM-DD" date.
function fxDayName(dateISO) {
  const [y, m, d] = dateISO.split('-').map(Number);
  const at = new Date(Date.UTC(y, m - 1, d));
  return `${FX_WEEKDAYS[at.getUTCDay()]} ${d} ${FX_MONTHS[m - 1]}`;
}
// ----- End of pure helpers -----

// The tab: fetches a day, draws the strip, the leagues and the rows, and asks again while matches are on.
const fixturesTab = {
  enabled: null,
  date: null,
  days: {},          // date -> {matches, generated_at, stale, failed}
  league: 'all',
  query: '',
  flash: new Set(),
  selected: null,
  _timer: null,
  _ticks: 0,
  _wired: false,

  todayISO() {
    return new Intl.DateTimeFormat('en-CA', { timeZone: FX_TZ, year: 'numeric', month: '2-digit', day: '2-digit' }).format(new Date());
  },

  // The tab shows only while the backend's day route answers (404 while SPIX_FIXTURES_TAB is off).
  async probe() {
    const today = this.todayISO();
    let enabled = false;
    try {
      const response = await fetch(`/api/fixtures-tab/day/${today}`);
      enabled = response.status !== 404;
      if (response.ok) this._store(today, await response.json());
    } catch (e) { /* stays hidden */ }
    this.enabled = enabled;
    document.documentElement.dataset.fixtures = enabled ? 'on' : 'off';
    return enabled;
  },

  _store(date, body) {
    const old = this.days[date]?.matches || [];
    const matches = body?.matches || [];
    this.flash = new Set([...this.flash, ...fxGoals(old, matches)]);
    this.days[date] = { matches, generated_at: body?.generated_at || null, stale: Boolean(body?.stale), failed: false };
  },

  async _load(date) {
    try {
      const response = await fetch(`/api/fixtures-tab/day/${date}`);
      if (!response.ok) throw new Error(String(response.status));
      this._store(date, await response.json());
    } catch (e) {
      if (this.days[date]) this.days[date].failed = true;
      else this.days[date] = { matches: null, generated_at: null, stale: false, failed: true };
    }
  },

  async _loadLive(date) {
    const day = this.days[date];
    try {
      const response = await fetch(`/api/fixtures-tab/day/${date}?live=1`);
      if (!response.ok) throw new Error(String(response.status));
      const body = await response.json();
      const merged = fxMerge(day.matches, body?.matches || null);
      this.flash = new Set([...this.flash, ...fxGoals(day.matches, merged)]);
      Object.assign(day, { matches: merged, generated_at: body?.generated_at || day.generated_at, failed: false });
    } catch (e) {
      day.failed = true;
    }
  },

  async show() {
    await Promise.resolve(); // let the router finish switching before anything here switches again
    if (this.enabled === null) await this.probe();
    if (!this.enabled) { app.switchTab('fixtures'); return; }
    this._wire();
    const today = this.todayISO();
    if (!this.date || !fxDays(today).some(d => d.date === this.date)) this.date = today;
    if (!this.days[this.date]?.matches || this.date === today) {
      if (!this.days[this.date]?.matches) this.render();
      await this._load(this.date);
    }
    this.render(true);
    this._schedule();
  },

  _onTab() {
    return typeof appModule !== 'undefined' && appModule.currentTab === 'scores' && !document.hidden;
  },

  _schedule() {
    clearTimeout(this._timer);
    if (!this._onTab()) return;
    const day = this.days[this.date];
    this._timer = setTimeout(() => this._tick(), fxPollDelay(day?.matches, this.date, this.todayISO()));
  },

  async _tick() {
    if (!this._onTab()) return;
    const date = this.date, day = this.days[date];
    const fast = fxPollDelay(day?.matches, date, this.todayISO()) === FX_FAST;
    this._ticks += 1;
    // Every minute while matches are on, the live fields only; the whole day every fifth time, and on slow days.
    if (fast && day?.matches && this._ticks % 5) await this._loadLive(date);
    else await this._load(date);
    if (date === this.date) this.render();
    this._schedule();
  },

  _wire() {
    if (this._wired) return;
    this._wired = true;
    const view = document.getElementById('viewScores');
    view.addEventListener('click', event => {
      const day = event.target.closest('[data-fx-day]');
      if (day) { this.pick(day.dataset.fxDay); return; }
      const league = event.target.closest('[data-fx-league]');
      if (league) { this.league = league.dataset.fxLeague; this.render(); return; }
      const row = event.target.closest('.fx-row[data-event]');
      if (row) this.open(row.dataset.event);
    });
    document.getElementById('fxSearch').addEventListener('input', event => { this.query = event.target.value; this.render(); });
    document.getElementById('fxLeague').addEventListener('change', event => { this.league = event.target.value; this.render(); });
    document.addEventListener('visibilitychange', () => { if (this._onTab()) this._tick(); });
  },

  async pick(date) {
    if (date === this.date) return;
    this.date = date;
    this.league = 'all';
    this._ticks = 0;
    const today = this.todayISO();
    if (!this.days[date]?.matches || date >= today) {
      if (!this.days[date]?.matches) this.render(true);
      await this._load(date);
    }
    if (date === this.date) { this.render(true); this._schedule(); }
  },

  // Task 3 replaces this with the panel.
  open(eventId) {
    this.selected = eventId;
    this.render();
  },

  render(centre = false) {
    const today = this.todayISO(), strip = fxDays(today), day = this.days[this.date] || {};
    const matches = day.matches;
    const dayEl = document.getElementById('fxDays');
    dayEl.innerHTML = strip.map(d => {
      const on = d.date === this.date;
      return `<button type="button" class="fx-day${on ? ' on' : ''}" data-fx-day="${d.date}" aria-pressed="${on}"><span>${d.label}</span><small>${fxDayName(d.date).split(' ').slice(1).join(' ')}</small></button>`;
    }).join('');
    const on = dayEl.querySelector('.fx-day.on');
    if (centre && on) dayEl.scrollLeft = on.offsetLeft - (dayEl.clientWidth - on.offsetWidth) / 2; // the strip only, never the page

    const counts = fxLeagueCounts(matches || []);
    if (this.league !== 'all' && !counts.some(c => c.league === this.league)) this.league = 'all';
    const total = (matches || []).length;
    document.getElementById('fxSide').innerHTML = `<button type="button" class="fx-side-item${this.league === 'all' ? ' on' : ''}" data-fx-league="all"><span>All leagues</span><b>${total}</b></button>`
      + counts.map(c => `<button type="button" class="fx-side-item${this.league === c.league ? ' on' : ''}" data-fx-league="${fxEsc(c.league)}"><img src="${fxLeagueLogo(c.league)}" alt=""><span>${fxEsc(c.name)}</span>${c.live ? `<i class="fx-side-live">${c.live} live</i>` : ''}<b>${c.count}</b></button>`).join('');
    document.getElementById('fxLeague').innerHTML = `<option value="all">All leagues (${total})</option>`
      + counts.map(c => `<option value="${fxEsc(c.league)}"${this.league === c.league ? ' selected' : ''}>${fxEsc(c.name)} (${c.count})</option>`).join('');

    const name = this.date === today ? `Today, ${fxDayName(this.date)}` : fxDayName(this.date);
    document.getElementById('fxDayName').textContent = name;
    const live = (matches || []).filter(m => ['LIVE', 'HT'].includes(fxPhase(m))).length;
    const finished = (matches || []).filter(m => fxPhase(m) === 'FT').length;
    // While matches are on, the live count has its own chip; the note then says how many have finished.
    document.getElementById('fxNote').textContent = !matches ? '' : live ? (finished ? `${finished} finished` : '') : fxNote(matches, this.date < today);
    const liveEl = document.getElementById('fxLive');
    liveEl.textContent = live ? `${live} live` : '';
    liveEl.hidden = !live;
    document.getElementById('fxUpdated').textContent = day.stale || day.failed ? fxUpdated(day.generated_at) : '';

    const list = document.getElementById('fxList');
    if (!matches) {
      list.innerHTML = `<p class="fx-empty">${day.failed ? "The day's matches could not be loaded. Spix tries again in a minute." : "Loading the day's matches…"}</p>`;
      if (day.failed) { clearTimeout(this._timer); this._timer = setTimeout(() => this._tick(), FX_FAST); }
      return;
    }
    const groups = fxGroups(matches, { league: this.league, query: this.query });
    if (!total) list.innerHTML = `<p class="fx-empty">${fxEmpty(fxDayName(this.date))}</p>`;
    else if (!groups.length) list.innerHTML = `<p class="fx-empty">No team matches "${fxEsc(this.query.trim())}" on this day.</p>`;
    else {
      list.innerHTML = groups.map(g => fxLeagueHead(g) + g.matches.map(m => fxRow(m, {
        selected: String(m.event_id) === String(this.selected), flash: this.flash.has(String(m.event_id)) })).join('')).join('');
    }
    if (this.flash.size) {
      const shown = new Set(this.flash);
      setTimeout(() => { shown.forEach(id => this.flash.delete(id)); list.querySelectorAll('.fx-row.goal').forEach(el => el.classList.remove('goal')); }, 4000);
    }
  },
};

if (typeof window !== 'undefined' && typeof document !== 'undefined') {
  window.spixFixtures = fixturesTab;
  fixturesTab.probe().then(() => { if (typeof appModule !== 'undefined' && appModule.currentTab === 'scores') fixturesTab.show(); });
}
