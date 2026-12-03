/* The Fixtures tab (D144, owner 3 Dec): every match in Spix's leagues by day, like Flashscore or Sofascore, with
   Spix's layer on top (the read, picks won, the result prices). The rows come from /api/fixtures/day/{date} and
   the panel from /api/fixtures/match/{event_id} (backend, behind its own switch; the tab stays hidden while the day
   route answers 404). The helpers below are pure and tested in node (test_fixtures_tab_web.js). */
const FX_TZ = 'Europe/London';
// The board's league order (app.js, appModule.LEAGUES), with each league's name and country for the group heads.
const FX_LEAGUES = [
  ['EPL', 'Premier League', 'England'], ['Championship', 'Championship', 'England'], ['LaLiga', 'La Liga', 'Spain'],
  ['SerieA', 'Serie A', 'Italy'], ['Bundesliga', 'Bundesliga', 'Germany'], ['Ligue1', 'Ligue 1', 'France'],
  ['Eredivisie', 'Eredivisie', 'Netherlands'], ['PrimeiraLiga', 'Primeira Liga', 'Portugal'], ['SuperLig', 'Süper Lig', 'Turkey'],
  ['BelgianProLeague', 'Jupiler Pro League', 'Belgium'], ['UCL', 'Champions League', 'Europe'], ['UEL', 'Europa League', 'Europe'],
  ['UECL', 'Conference League', 'Europe'],
];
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

// A live poll's entries replace the day's by id. A failed poll (null) keeps the last list as it was.
function fxMerge(oldMatches, liveMatches) {
  if (!liveMatches) return oldMatches;
  const fresh = new Map(liveMatches.map(m => [String(m.event_id), m]));
  return oldMatches.map(m => fresh.get(String(m.event_id)) || m);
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
