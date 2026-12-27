/* The Fixtures tab (D144, owner 3 Dec): every match in Spix's leagues by day, like Flashscore or Sofascore, with
   Spix's layer on top (the read, picks won, the result prices). The rows come from /api/fixtures/day/{date} and
   the panel from /api/fixtures/match/{event_id} (backend). The tab is a permanent part of the site (D153, owner
   14 Dec): it shows from the first paint and never hides; a failed day shows its own error. The helpers below are pure and tested in node (test_fixtures_tab_web.js). */
// The reader's own time zone, as Matchday and the match page show kickoffs (undefined: the browser's zone).
const FX_TZ = undefined;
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

// The backend's times without a zone ("2026-12-03T08:53:11") are UTC.
function fxDate(iso) {
  const s = String(iso || '');
  return new Date(/T\d\d:\d\d(:\d\d(\.\d+)?)?$/.test(s) ? `${s}Z` : s);
}

// "20:00" and "Thu" in the reader's time.
function fxLocal(iso, part) {
  const d = fxDate(iso);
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
  if (phase === 'NS' || phase === 'LU') return fxLocal(entry.kickoff);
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
  else time = `<span class="fx-t done">${fxLocal(entry.kickoff)}</span>`;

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
      tag = `<span class="fx-chip later">Read ${fxLocal(entry.read.opens_at, 'day')} ${fxLocal(entry.read.opens_at)}</span>`;
    }
  }

  const cls = ['fx-match', selected ? 'sel' : '', flash ? 'goal' : '', off ? 'off' : ''].filter(Boolean).join(' ');
  return `<button type="button" class="${cls}" data-event="${fxEsc(entry.event_id)}">${time}<span class="fx-pair">${team('home', entry.home)}${team('away', entry.away)}</span>${score}${cell('home')}${cell('draw')}${cell('away')}<span class="fx-st">${tag}</span></button>`;
}

// The day strip: 7 days back, today, 7 ahead, as the reader's calendar dates ("YYYY-MM-DD").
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
  return generatedAt ? `Updated ${fxLocal(generatedAt)}` : '';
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
// ----- The panel (task 3): what opens when a match is tapped -----
const FX_GRADES = { hit: ['hit', 'Won'], miss: ['miss', 'Lost'], half_hit: ['hit', 'Half won'], half_miss: ['miss', 'Half lost'], push: ['push', 'Stake back'] };
const FX_SHORT = [['Manchester United', 'Man United'], ['Manchester City', 'Man City'], ['Nottingham Forest', "Nott'm Forest"],
  ['Crystal Palace', 'Palace'], ['Wolverhampton Wanderers', 'Wolves'], ['Brighton & Hove Albion', 'Brighton'], ['1899 Hoffenheim', 'Hoffenheim']];

function fxShort(name) {
  const hit = FX_SHORT.find(([long]) => long === name);
  return hit ? hit[1] : String(name || '');
}

// "1 Sep" (and "1 Sep 24" with the year), with FX_MONTHS, since browsers differ ("Sept").
function fxDayMonth(iso, year = false) {
  const [y, m, d] = fxLocalDate(iso).split('-');
  return y ? `${Number(d)} ${FX_MONTHS[Number(m) - 1]}${year ? ` ${y.slice(2)}` : ''}` : '';
}

function fxLocalDate(iso) {
  const d = fxDate(iso);
  return Number.isNaN(d.getTime()) ? '' : new Intl.DateTimeFormat('en-CA', { timeZone: FX_TZ, year: 'numeric', month: '2-digit', day: '2-digit' }).format(d);
}

const fxPct = p => `${Math.min(99, Math.max(1, Math.round(Number(p) * 100)))}%`;
const fxNum = x => typeof x === 'number' && Number.isFinite(x);

// The panel's tabs: what happened once the match has kicked off, Spix's read before; a called-off match keeps two.
function fxTabs(detail) {
  const phase = fxPhase(detail);
  if (phase === 'OFF') return ['Summary', 'Form'];
  if (phase === 'NS' || phase === 'LU') return ["Spix's read", 'Prices', 'Form', 'Line-ups'];
  return ['Summary', 'Stats', 'Prices', 'Form', 'Line-ups'];
}

const fxCount = (n, noun) => `${n} ${noun}${n === 1 ? '' : 's'}`;

// Why a pick won or lost, in one line, from the facts it was graded on: the score, the corners, the half-time score
// and the cards on Spix's count (yellow 1, red 2, at most 3 a player). A missing fact gives no line.
function fxWhy(pick, detail) {
  const pair = p => [p?.home, p?.away].every(fxNum) ? [p.home, p.away] : null;
  const home = fxShort(detail.home?.name), away = fxShort(detail.away?.name);
  const won = ([h, a], part) => h === a ? `${part ? `${part} drawn` : 'Drawn'} ${h}–${a}`
    : `${h > a ? home : away} won ${part ? `the ${part.toLowerCase()} ` : ''}${h}–${a}`;
  const market = pick.market || '', team = market.startsWith('home_') ? 0 : market.startsWith('away_') ? 1 : null;
  const name = team === 1 ? away : home;
  if (market.includes('corners')) {
    const c = pair({ home: detail.stats?.home?.corners, away: detail.stats?.away?.corners });
    if (!c) return '';
    if (market === 'corners_spreads') return `Corners: ${home} ${c[0]}, ${away} ${c[1]}`;
    return team === null ? fxCount(c[0] + c[1], 'corner') : `${name} had ${fxCount(c[team], 'corner')}`;
  }
  if (market.includes('cards')) {
    const c = pair(detail.cards);
    if (!c) return '';
    if (market === 'cards_spreads') return `Cards on Spix's count: ${home} ${c[0]}, ${away} ${c[1]}`;
    return `${team === null ? fxCount(c[0] + c[1], 'card') : `${name} had ${fxCount(c[team], 'card')}`} on Spix's count`;
  }
  const g = pair(detail.goals);
  if (!g) return '';
  if (market.startsWith('h1_') || market.startsWith('h2_')) {
    const first = pair(detail.half_time);
    if (!first) return '';
    const half = market.startsWith('h1_') ? first : [g[0] - first[0], g[1] - first[1]];
    const part = market.startsWith('h1_') ? 'First half' : 'Second half';
    if (market.endsWith('_moneyline')) return won(half, part);
    const total = half[0] + half[1], noun = `${part.toLowerCase().replace(' ', '-')} goal`;
    return total ? fxCount(total, noun) : `No ${noun}s`;
  }
  if (market === 'goals') return fxCount(g[0] + g[1], 'goal');
  if (team !== null) return g[team] ? `${name} scored ${g[team]}` : `${name} didn't score`;
  if (market === 'btts') return g[0] && g[1] ? 'Both scored' : 'Not both scored';
  if (market === 'spreads') {
    const mine = pick.side === 'home' ? g[0] - g[1] : g[1] - g[0], side = pick.side === 'home' ? home : away;
    return mine > 0 ? `${side} won by ${mine}` : mine === 0 ? `${side} drew` : `${side} lost by ${-mine}`;
  }
  return market === 'moneyline' || market === 'double_chance' ? won(g) : '';
}

function fxMinute(e) {
  return e.extra ? `${e.minute}+${e.extra}'` : `${e.minute}'`;
}

// Goals and cards, newest first, each on its team's side of the minute.
function fxTimeline(detail) {
  const shown = (detail.events || []).filter(e => e.type !== 'missed_penalty');
  if (!shown.length) {
    const phase = fxPhase(detail);
    return `<p class="fx-quiet">${phase === 'FT' ? 'No goals or cards.' : phase === 'LIVE' || phase === 'HT' ? 'No goals or cards yet.' : 'Goals and cards appear here once the match starts.'}</p>`;
  }
  const order = [...shown].sort((x, y) => (y.minute - x.minute) || ((y.extra || 0) - (x.extra || 0)));
  return `<div class="fx-tl">${order.map(e => {
    const goal = ['goal', 'own_goal', 'penalty'].includes(e.type);
    const icon = goal ? '<span class="fx-ic g" title="Goal"></span>' : e.type === 'yellow' ? '<span class="fx-ic y" title="Yellow card"></span>' : '<span class="fx-ic r" title="Red card"></span>';
    const words = String(e.player || '').split(/\s+/).filter(Boolean);
    const who = `${fxEsc(words.length ? words[words.length - 1] : '')}${e.type === 'penalty' ? ' (pen)' : e.type === 'own_goal' ? ' (og)' : ''}`;
    return `<div class="fx-tl-row${goal ? ' goal' : ''}"><span class="h">${e.side === 'h' ? `${who}${icon}` : ''}</span><span class="mn">${fxMinute(e)}</span><span class="a">${e.side === 'a' ? `${icon}${who}` : ''}</span></div>`;
  }).join('')}</div>`;
}

// The referee and the line-ups, from the Research Area's match route.
function fxFacts(research, phase) {
  if (!research) return '';
  const ref = research.referee, lu = research.lineups;
  const cells = [];
  if (ref?.name) {
    const rate = fxNum(ref.cards_per_match) && ref.matches ? `${ref.cards_per_match.toFixed(1)} cards a match in ${ref.matches}${fxNum(ref.league_cards_per_match) ? `; league ${ref.league_cards_per_match.toFixed(1)}` : ''}` : 'No matches of theirs counted yet';
    cells.push(`<div><span>Referee</span><b>${fxEsc(ref.name)}</b><small>${rate}</small></div>`);
  }
  // Line-ups only while they are news: named, or still to come before kickoff.
  if (lu && (lu.status === 'confirmed' || phase === 'NS' || phase === 'LU')) {
    const named = lu.status === 'confirmed';
    cells.push(`<div><span>Line-ups</span><b>${named ? `Confirmed${lu.checked_at ? ` ${fxLocal(lu.checked_at)}` : ''}` : 'Not named yet'}</b><small>${named ? 'Named before kickoff' : 'Usually about an hour before kickoff'}</small></div>`);
  }
  return cells.length ? `<div class="fx-blk"><h5>Match facts</h5><div class="fx-facts">${cells.join('')}</div></div>` : '';
}

function fxSummary(detail, research) {
  const picks = detail.picks || [];
  const won = picks.filter(p => p.result === 'hit').length, graded = picks.filter(p => FX_GRADES[p.result]).length;
  const rows = picks.map(p => {
    const grade = FX_GRADES[p.result];
    const why = grade ? fxWhy(p, detail) : '';
    const chance = fxNum(p.chance) ? `${chanceText(p.chance)} before kickoff` : '';
    return `<div class="fx-prow">${grade ? `<span class="fx-g ${grade[0]}">${grade[1]}</span>` : '<span class="fx-g open">Open</span>'}<span class="nm">${fxEsc(p.label)}<small>${[fxEsc(why), chance].filter(Boolean).join(' · ')}</small></span><span class="pr">${fxPrice(p.price_shown)}</span></div>`;
  }).join('');
  return `<div class="fx-blk"><h5>Goals and cards</h5>${fxTimeline(detail)}</div>
    <div class="fx-blk"><h5>Spix's picks before kickoff${graded ? ` <small>· ${won} of ${picks.length} won</small>` : ''}</h5>${rows ? `<div class="fx-plist">${rows}</div>` : '<p class="fx-quiet">Spix had no picks for this match.</p>'}</div>
    ${fxFacts(research, fxPhase(detail))}`;
}

// Spix's read before kickoff: the chances, the figures, and the Most likely picks with Add.
function fxRead(detail, research, added, { follow = true } = {}) {
  const r = detail.read;
  if (!r?.result) return `<p class="fx-quiet">Spix's read for this match is not out yet.</p>${fxFacts(research, fxPhase(detail))}`;
  const home = fxShort(detail.home?.name), away = fxShort(detail.away?.name), rp = r.result;
  const when = r.read_at ? `${r.status === 'preliminary' ? 'Preliminary read' : 'Read'}, ${fxLocal(r.read_at)}` : '';
  const facts = [];
  if (fxNum(r.goals?.total)) facts.push(['Goals expected', r.goals.total.toFixed(1), fxNum(r.goals.home) && fxNum(r.goals.away) ? `${fxEsc(home)} ${r.goals.home.toFixed(1)}, ${fxEsc(away)} ${r.goals.away.toFixed(1)}` : '']);
  if (fxNum(r.btts_yes)) facts.push(['Both teams score', fxPct(r.btts_yes), 'chance']);
  if (fxNum(r.corners_expected)) facts.push(['Corners expected', r.corners_expected.toFixed(1), 'across both teams']);
  if (fxNum(r.cards_expected)) facts.push(['Cards expected', r.cards_expected.toFixed(1), research?.referee?.name ? `referee ${fxEsc(research.referee.name)}` : 'across both teams']);
  const picks = (detail.picks || []).map((p, i) => {
    const on = added.has(i);
    const line = [fxNum(p.chance) ? chanceText(p.chance) : '', fxEsc(plainVerdict(p.verdict))].filter(Boolean).join(' · ');
    return `<div class="fx-prow2"><span class="nm">${fxEsc(p.label)}<small>${line}</small></span><span class="pr">${fxPrice(p.price_shown)}</span><button type="button" class="fx-add${on ? ' on' : ''}" data-fx-add="${i}" aria-pressed="${on}">${on ? 'Added ✓' : 'Add'}</button></div>`;
  }).join('');
  const note = added.size ? `<p class="fx-slipnote">${added.size} in your slip.${follow ? ' Switch on "Follow these legs" there to follow them as they are decided.' : ''}</p>` : '';
  return `<div class="fx-blk"><h5>Spix's chances${when ? ` <small>· ${when}</small>` : ''}</h5>
      <div class="fx-chbar" aria-hidden="true"><i class="h" style="width:${(rp.home * 100).toFixed(1)}%"></i><i class="d" style="width:${(rp.draw * 100).toFixed(1)}%"></i><i class="a" style="width:${(rp.away * 100).toFixed(1)}%"></i></div>
      <div class="fx-chk"><span>${fxEsc(home)} <b>${fxPct(rp.home)}</b></span><span>Draw <b>${fxPct(rp.draw)}</b></span><span>${fxEsc(away)} <b>${fxPct(rp.away)}</b></span></div></div>
    ${facts.length ? `<div class="fx-facts">${facts.map(([k, v, s]) => `<div><span>${k}</span><b>${v}</b>${s ? `<small>${s}</small>` : ''}</div>`).join('')}</div>` : ''}
    <div class="fx-blk"><h5>Spix's most likely</h5>${picks || '<p class="fx-quiet">No Most likely picks for this match.</p>'}${note}</div>
    ${fxFacts(research, fxPhase(detail))}
    <button type="button" class="fx-btn" data-fx-matchread>Open the Match Read</button>`;
}

// ----- Stats and Prices (task 4) -----
const FX_STATS = [['possession', 'Possession'], ['xg', 'Expected goals'], ['shots', 'Shots'], ['shots_on', 'Shots on target'],
  ['shots_inside_box', 'Shots in the box'], ['corners', 'Corners'], ['fouls', 'Fouls'], ['yellow', 'Yellow cards'], ['offsides', 'Offsides'],
  ['saves', 'Goalkeeper saves']];

// The match's numbers as two-sided bars, home left and away right.
function fxStats(stats, home, away) {
  if (!stats?.home || !stats?.away) return '<p class="fx-quiet">Stats appear here once the match starts.</p>';
  const rows = FX_STATS.map(([key, name]) => {
    const h = stats.home[key], a = stats.away[key];
    if (!fxNum(h) && !fxNum(a)) return '';
    const hv = fxNum(h) ? h : 0, av = fxNum(a) ? a : 0, total = hv + av || 1;
    const fmt = v => (!fxNum(v) ? '–' : key === 'possession' ? `${Math.round(v * 100)}%` : key === 'xg' ? v.toFixed(2) : String(v));
    return `<div class="fx-srow"><div class="lab"><b>${fmt(h)}</b><span>${name}</span><b>${fmt(a)}</b></div><div class="bars" aria-hidden="true"><i class="h${hv >= av ? ' lead' : ''}" style="--v:${(hv / total * 100).toFixed(1)}%"></i><i class="a${av >= hv ? ' lead' : ''}" style="--v:${(av / total * 100).toFixed(1)}%"></i></div></div>`;
  }).join('');
  return `<div class="fx-blk"><h5>Match stats</h5><div class="fx-statlist">${rows}</div></div><p class="fx-cap">${fxEsc(home)} left, ${fxEsc(away)} right.</p>`;
}

// How a price moved, on the two-place prices the reader sees: down is "shortened", up is "drifted".
function fxMove(first, now) {
  if (!fxNum(first) || !fxNum(now)) return { cls: 'eq', text: '' };
  const d = Number(now.toFixed(2)) - Number(first.toFixed(2));
  if (Math.abs(d) < 0.005) return { cls: 'eq', text: 'no change' };
  return d < 0 ? { cls: 'dn', text: `▼ ${Math.abs(d).toFixed(2)}` } : { cls: 'up', text: `▲ ${d.toFixed(2)}` };
}

const fxShortDay = iso => (fxDayMonth(iso) ? `${fxDayMonth(iso)} at ${fxLocal(iso)}` : '');

// The result prices over time, one line per outcome, on a log scale so equal moves look equal.
function fxSpark(history, home, away) {
  const pts = (history || []).filter(x => fxNum(x.home) && fxNum(x.draw) && fxNum(x.away));
  if (pts.length < 2) return '';
  const W = 360, H = 120, L = 30, R = 8, T = 8, B = 18;
  const vals = pts.flatMap(x => [x.home, x.draw, x.away]), lo = Math.min(...vals) * 0.96, hi = Math.max(...vals) * 1.03;
  const t0 = fxDate(pts[0].at).getTime(), t1 = fxDate(pts[pts.length - 1].at).getTime();
  const X = at => L + ((fxDate(at).getTime() - t0) / (t1 - t0 || 1)) * (W - L - R);
  const Y = v => T + (1 - (Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo) || 1)) * (H - T - B);
  const last = pts[pts.length - 1];
  const line = (k, cls) => `<polyline class="${cls}" fill="none" stroke-width="2" points="${pts.map(x => `${X(x.at).toFixed(1)},${Y(x[k]).toFixed(1)}`).join(' ')}"/><circle class="${cls}" cx="${X(last.at).toFixed(1)}" cy="${Y(last[k]).toFixed(1)}" r="3"/>`;
  const ticks = [1.5, 2, 3, 4, 5, 6, 8, 10].filter(v => v > lo && v < hi);
  const day = iso => fxDayMonth(iso);
  return `<svg class="fx-spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="Result prices over time">
    ${ticks.map(v => `<line x1="${L}" x2="${W - R}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}"/><text x="2" y="${(Y(v) + 3).toFixed(1)}">${v.toFixed(2)}</text>`).join('')}
    ${line('away', 'a')}${line('draw', 'd')}${line('home', 'h')}
    <text x="${L}" y="${H - 3}">${day(pts[0].at)}</text><text x="${W - R}" y="${H - 3}" text-anchor="end">${day(last.at)} ${fxLocal(last.at)}</text></svg>
    <div class="fx-legend"><span><i class="h"></i>${fxEsc(fxShort(home))}</span><span><i class="d"></i>Draw</span><span><i class="a"></i>${fxEsc(fxShort(away))}</span></div>`;
}

// Which outcome came in, per market, once the match is over (corners need the match's stats).
function fxCameIn(detail) {
  if (fxPhase(detail) !== 'FT') return {};
  const g = detail.goals || {}, m = detail.prices?.markets || {};
  if (!fxNum(g.home) || !fxNum(g.away)) return {};
  const total = g.home + g.away, c = [detail.stats?.home?.corners, detail.stats?.away?.corners];
  const side = (n, line) => (!fxNum(line) || n === line ? null : n > line ? 'over' : 'under');
  return {
    result: g.home > g.away ? 'home' : g.away > g.home ? 'away' : 'draw',
    goals: side(total, m.goals?.line),
    btts: g.home && g.away ? 'yes' : 'no',
    corners: c.every(fxNum) ? side(c[0] + c[1], m.corners?.line) : null,
  };
}

// Prices: the result chart, then each market's first price, latest (or before-kickoff) price and move.
function fxPrices(detail) {
  const P = detail.prices || {}, m = P.markets || {};
  const home = detail.home?.name, away = detail.away?.name;
  const markets = [
    ['result', 'Result', [['home', home], ['draw', 'Draw'], ['away', away]]],
    ['goals', `Goals ${m.goals?.line ?? ''}`, [['over', `Over ${m.goals?.line ?? ''}`], ['under', `Under ${m.goals?.line ?? ''}`]]],
    ['btts', 'Both teams to score', [['yes', 'Yes'], ['no', 'No']]],
    ['corners', `Corners ${m.corners?.line ?? ''}`, [['over', `Over ${m.corners?.line ?? ''}`], ['under', `Under ${m.corners?.line ?? ''}`]]],
  ].filter(([key, , outs]) => m[key] && outs.some(([k]) => m[key][k]));
  if (!markets.length) return '<p class="fx-quiet">No prices for this match yet.</p>';
  const came = fxCameIn(detail), before = Boolean(P.frozen) || fxPhase(detail) !== 'NS' && fxPhase(detail) !== 'LU';
  const tables = markets.map(([key, title, outs]) => `<div class="fx-blk"><h5>${fxEsc(title)}</h5><div class="fx-mv-head"><span></span><span>First</span><span>${before ? 'Before KO' : 'Now'}</span><span>Move</span></div>
    <div class="fx-mv">${outs.filter(([k]) => m[key][k]).map(([k, name]) => {
      const o = m[key][k], won = came[key] === k, mv = fxMove(o.first, o.middle);
      return `<div class="fx-mv-row${won ? ' won' : ''}"><span class="nm">${won ? '✓ ' : ''}${fxEsc(name)}</span><span class="op">${fxPrice(o.first)}</span><span class="now">${fxPrice(o.middle)}</span><span class="ch ${mv.cls}">${mv.text}</span></div>`;
    }).join('')}</div></div>`).join('');
  const r = m.result || {}, firsts = ['home', 'draw', 'away'].map(k => r[k]?.first_at).filter(Boolean).sort();
  const books = r.home?.books ?? r.draw?.books;
  const cap = [books ? `The middle price across ${books} bookmakers.` : 'The middle of the bookmakers\' prices.',
    firsts.length ? `First seen ${fxShortDay(firsts[0])}` : '', P.as_of ? `${firsts.length ? ';' : ''} ${before ? 'last update before kickoff' : 'latest'} ${fxShortDay(P.as_of)}.` : (firsts.length ? '.' : ''),
    ' ▼ shortened: the bookmakers think it more likely. ▲ drifted: less likely.', Object.keys(came).length ? ' The outcome that came in is marked.' : ''].join(' ').replace(/\s+/g, ' ').replace(' ;', ';').trim();
  const spark = fxSpark(P.history, home, away);
  return `${spark ? `<div class="fx-blk"><h5>Result prices over time</h5>${spark}</div>` : ''}${tables}<p class="fx-cap">${cap}</p>`;
}

// ----- Form and Line-ups (task 5), from the Research Area's match route -----
// Each team's matches before this one, newest first: the last 10's tally and the last 5 as rows.
function fxForm(research, detail) {
  const day = fxLocalDate(detail.kickoff);
  const team = (side, name) => {
    const past = (research?.teams?.[side]?.last_matches || []).filter(x => !day || fxLocalDate(x.date) < day).slice(-10).reverse();
    if (!past.length) return `<div class="fx-form"><h6>${fxEsc(name)}</h6><p class="fx-quiet">No matches stored yet.</p></div>`;
    const res = x => (x.goals_for > x.goals_against ? 'W' : x.goals_for < x.goals_against ? 'L' : 'D');
    const n = k => past.filter(x => res(x) === k).length;
    const rows = past.slice(0, 5).map(x => `<div class="fx-frow"><span class="r ${res(x)}">${res(x)}</span><span class="op">${x.venue === 'away' ? '@ ' : ''}${fxEsc(fxShort(x.opponent?.name))}</span><span class="sc">${x.goals_for}–${x.goals_against}</span></div>`).join('');
    return `<div class="fx-form"><h6>${fxEsc(name)} <small>Last ${past.length}: ${n('W')}W ${n('D')}D ${n('L')}L</small></h6>${rows}</div>`;
  };
  return `<div class="fx-blk"><h5>Form going in</h5><div class="fx-forms">${team('home', detail.home?.name)}${team('away', detail.away?.name)}</div><p class="fx-cap">@ an away match.</p></div>`;
}

// The two teams' meetings since 2023, counted from the panel's home side.
function fxH2H(research, detail) {
  const list = research?.h2h || [];
  if (!list.length) return '<div class="fx-blk"><h5>Head to head</h5><p class="fx-quiet">No meetings since 2023.</p></div>';
  const home = detail.home?.name, away = detail.away?.name;
  let hw = 0, aw = 0, dr = 0;
  for (const x of list) {
    const h = x.score?.home, a = x.score?.away;
    if (h === a) dr += 1;
    else if ((h > a ? x.home?.name : x.away?.name) === home) hw += 1;
    else aw += 1;
  }
  const date = iso => fxDayMonth(iso, true);
  const rows = list.map(x => `<div class="fx-hrow"><span class="dt">${date(x.date)}</span><span class="m">${fxEsc(fxShort(x.home?.name))} <b>${x.score?.home}–${x.score?.away}</b> ${fxEsc(fxShort(x.away?.name))}</span></div>`).join('');
  const nums = k => list.map(x => x[k]).filter(fxNum);
  const corners = nums('corners'), cards = nums('cards');
  const cap = [corners.length ? `Corners in these meetings: ${corners.join(', ')}.` : '', cards.length ? `Cards: ${cards.join(', ')}.` : ''].filter(Boolean).join(' ');
  return `<div class="fx-blk"><h5>Head to head <small>· ${fxEsc(fxShort(home))} ${hw}, ${fxEsc(fxShort(away))} ${aw}, ${dr} drawn</small></h5>${rows}${cap ? `<p class="fx-cap">${cap}</p>` : ''}</div>`;
}

// Tabs drawn by their own helpers. research: undefined while it loads, null when it failed.
const FX_TAB_BODIES = {
  Stats: detail => fxStats(detail.stats, detail.home?.name, detail.away?.name),
  Prices: detail => fxPrices(detail),
  Form: (detail, research) => (research === undefined ? '<p class="fx-quiet">Loading form and head to head…</p>'
    : !research ? '<p class="fx-quiet">Form and head to head are not available for this match.</p>'
    : fxForm(research, detail) + fxH2H(research, detail)),
  // The line-ups section the match page and Team news use (lineups.js).
  'Line-ups': (detail, research) => (research?.lineups && typeof spixLineups === 'function' ? spixLineups(research, { events: detail.events || [] })
    : research === undefined ? '<p class="fx-quiet">Loading line-ups…</p>' : '<p class="fx-quiet">Line-ups come about an hour before kickoff.</p>'),
};

// The whole panel: its head (league, day, score or kickoff), any note, the tab bar and the chosen tab.
function fxPanel(detail, tab, research, { added = new Set(), day = '', follow = true } = {}) {
  const phase = fxPhase(detail), league = FX_LEAGUES.find(l => l[0] === detail.league);
  const date = fxLocalDate(detail.kickoff);
  const state = phase === 'FT' ? ' · Full time' : phase === 'HT' ? ' · Half time' : phase === 'LIVE' ? ` · Live ${fxClock(detail)}` : '';
  const g = detail.goals || {};
  const middle = ['FT', 'LIVE', 'HT'].includes(phase) || (phase === 'STOP' && g.home != null)
    ? `<b class="fx-score">${g.home ?? ''} – ${g.away ?? ''}</b>` : `<b class="fx-ko">${fxLocal(detail.kickoff)}</b>`;
  const notes = [];
  if (phase === 'OFF') notes.push('Called off: most bookmakers void this bet.');
  if (phase === 'STOP') notes.push('Play stopped. Bets stand while it can resume.');
  if (day && date && date !== day) notes.push(`This match moved to ${fxDayName(date)}.`);
  const tabs = fxTabs(detail);
  const chosen = tabs.includes(tab) ? tab : tabs[0];
  const body = chosen === 'Summary' ? fxSummary(detail, research) : chosen === "Spix's read" ? fxRead(detail, research, added, { follow })
    : FX_TAB_BODIES[chosen] ? FX_TAB_BODIES[chosen](detail, research) : '';
  return `<div class="fx-ph"><div class="fx-pmeta">${fxEsc(league ? league[1] : detail.league)} · ${date ? fxDayName(date) : ''}${state}</div>
      <div class="fx-pteams"><div>${fxCrest(detail.home)}<span>${fxEsc(detail.home?.name)}</span></div>${middle}<div>${fxCrest(detail.away)}<span>${fxEsc(detail.away?.name)}</span></div></div>
      ${notes.map(n => `<p class="fx-pnote">${n}</p>`).join('')}</div>
    <div class="fx-tabs" role="tablist">${tabs.map(x => `<button type="button" role="tab" aria-selected="${x === chosen}" class="${x === chosen ? 'on' : ''}" data-fx-tab="${x}">${x}</button>`).join('')}</div>
    <div class="fx-tabbody" role="tabpanel">${body}</div>`;
}
// ----- End of pure helpers -----

// The tab: fetches a day, draws the strip, the leagues and the rows, and asks again while matches are on.
const fixturesTab = {
  date: null,
  days: {},          // date -> {matches, generated_at, stale, failed}
  league: 'all',
  query: '',
  flash: new Set(),
  selected: null,
  panel: null,       // {id, detail, research, tab, missing} while a match is open
  _timer: null,
  _ticks: 0,
  _wired: false,

  todayISO() {
    return new Intl.DateTimeFormat('en-CA', { timeZone: FX_TZ, year: 'numeric', month: '2-digit', day: '2-digit' }).format(new Date());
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
    this._wire();
    // Back and forward on a phone: the history entry says whether the sheet is open.
    const want = history.state?.fxPanel;
    if (want && this.panel?.id !== String(want)) this.open(want, { push: false });
    else if (!want && this.panel && this._sheet()) this.close();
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
    // An open panel on a match under way follows it too.
    const open = this.panel && (this.days[date]?.matches || []).find(m => String(m.event_id) === this.panel.id);
    if (open && ['LIVE', 'HT'].includes(fxPhase(open))) await this._loadDetail(this.panel.id);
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
      const row = event.target.closest('.fx-match[data-event]');
      if (row) { this.open(row.dataset.event); return; }
      const tab = event.target.closest('[data-fx-tab]');
      if (tab && this.panel) { this.panel.tab = tab.dataset.fxTab; this.renderPanel(true); return; }
      const add = event.target.closest('[data-fx-add]');
      if (add) { this._add(Number(add.dataset.fxAdd)); return; }
      if (event.target.closest('[data-fx-close]')) { this.back(); return; }
      if (event.target.closest('[data-fx-matchread]') && this.panel?.detail) {
        const d = this.panel.detail;
        if (history.state?.fxPanel) { const s = { ...history.state }; delete s.fxPanel; history.replaceState(s, '', location.href); }
        this.close();
        appModule.openFixture(d.event_id, d.kickoff);
      }
    });
    document.addEventListener('keydown', event => { if (event.key === 'Escape' && this.panel && this._onTab()) this.back(); });
    document.getElementById('fxSearch').addEventListener('input', event => { this.query = event.target.value; this.render(); });
    document.getElementById('fxLeague').addEventListener('change', event => { this.league = event.target.value; this.render(); });
    document.addEventListener('visibilitychange', () => { if (this._onTab()) this._tick(); });
  },

  async pick(date) {
    if (date === this.date) return;
    if (this.panel) this.back();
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

  // The panel: beside the list from 1100 px, a full sheet below (with a history entry, so Back closes it).
  _sheet() {
    return window.matchMedia?.('(max-width: 1099px)').matches;
  },

  async open(eventId, { push = true } = {}) {
    const id = String(eventId);
    if (this.panel?.id === id) return;
    this.selected = id;
    this.panel = { id, detail: null, research: undefined, tab: null, missing: false };
    if (push && this._sheet()) history.pushState({ ...(history.state || {}), fxPanel: id }, '', location.href);
    this.render();
    this.renderPanel(true);
    await Promise.all([this._loadDetail(id), this._loadResearch(id)]);
  },

  async _loadDetail(id) {
    try {
      const response = await fetch(`/api/fixtures-tab/match/${encodeURIComponent(id)}`);
      if (this.panel?.id !== id) return;
      if (response.status === 404) this.panel.missing = true;
      else if (response.ok) this.panel.detail = await response.json();
    } catch (e) { /* keeps what it has */ }
    if (this.panel?.id === id) this.renderPanel();
  },

  async _loadResearch(id) {
    try {
      const response = await fetch(`/api/research/matches/${encodeURIComponent(id)}`);
      const body = response.ok ? await response.json() : null;
      if (this.panel?.id === id) this.panel.research = body;
    } catch (e) {
      if (this.panel?.id === id) this.panel.research = null; // the panel draws without it
    }
    if (this.panel?.id === id) this.renderPanel();
  },

  close() {
    if (!this.panel) return;
    this.panel = null;
    this.selected = null;
    this.renderPanel();
    this.render();
  },

  // The phone sheet's back link: through history when the sheet added an entry, so the gesture and the link agree.
  back() {
    if (history.state?.fxPanel) history.back();
    else this.close();
  },

  // The slip's legs this match's picks are in (by the slip's own key), so Add shows "Added ✓".
  _added(detail) {
    const fixture = `${detail.home?.name} vs ${detail.away?.name}`;
    const keys = new Set((typeof slip !== 'undefined' ? slip.legs : []).map(l => l.key));
    return new Set((detail.picks || []).map((p, i) => (keys.has(`${fixture}|${p.label}`) ? i : -1)).filter(i => i >= 0));
  },

  _add(index) {
    const d = this.panel?.detail, p = d?.picks?.[index];
    if (!p || typeof slip === 'undefined') return;
    slip.add(`${d.home.name} vs ${d.away.name}`, p.label, p.price_shown ?? null, recsMarketName(p.market), {
      fixtureId: d.event_id,
      leg: { market: p.market, side: p.side, line: p.line, chance: p.chance, worth: null },
      match: { home: d.home.name, away: d.away.name, kickoff: d.kickoff || null, league: d.league || null },
    });
    this.renderPanel();
  },

  renderPanel(top = false) {
    const el = document.getElementById('fxPanel'), body = el.closest('.fx-body');
    const p = this.panel;
    body.classList.toggle('has-panel', Boolean(p));
    el.hidden = !p;
    document.documentElement.classList.toggle('fx-sheet-open', Boolean(p) && this._sheet());
    if (!p) { el.innerHTML = ''; return; }
    const y = top ? 0 : el.scrollTop;
    const entry = (this.days[this.date]?.matches || []).find(m => String(m.event_id) === p.id);
    let inner;
    if (p.detail) {
      if (!p.tab || !fxTabs(p.detail).includes(p.tab)) p.tab = fxTabs(p.detail)[0];
      inner = fxPanel(p.detail, p.tab, p.research, { added: this._added(p.detail), day: this.date,
        follow: Boolean(typeof tracker !== 'undefined' && tracker.enabled) });
    } else if (p.missing) inner = '<p class="fx-quiet fx-pad">Not found. This match is no longer on Spix\'s list.</p>';
    else inner = `${entry ? fxPanel({ ...entry, picks: [], read: null, events: [] }, '', null, { day: this.date }).split('<div class="fx-tabs"')[0] : ''}<p class="fx-quiet fx-pad">Loading the match…</p>`;
    el.innerHTML = `<button type="button" class="fx-close" data-fx-close>${this._sheet() ? '‹ Fixtures' : 'Close'}</button>${inner}
      <p class="fx-pcare">18+ · Spix's chances come from statistical models, not certainties · GamCare 0808 8020 133</p>`;
    el.scrollTop = y;
  },

  render(centre = false) {
    const today = this.todayISO(), strip = fxDays(today), day = this.days[this.date] || {};
    const matches = day.matches;
    const dayEl = document.getElementById('fxDays');
    // Timetable weeks (D145): large dates under "Last week", "This week" and "Next week".
    dayEl.innerHTML = ttStrip(strip.map(d => d.date), today, (date, cell) => {
      const on = date === this.date;
      return `<button type="button" class="fx-daybtn tt-day${on ? ' on' : ''}" data-fx-day="${date}" aria-pressed="${on}" aria-label="${cell.label}">${cell.html}</button>`;
    });
    const on = dayEl.querySelector('.fx-daybtn.on');
    if (centre && on) { // the strip only, never the page
      const left = on.getBoundingClientRect().left - dayEl.getBoundingClientRect().left + dayEl.scrollLeft;
      dayEl.scrollLeft = left - (dayEl.clientWidth - on.offsetWidth) / 2;
    }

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
      list.innerHTML = `<p class="fx-nomatch">${day.failed ? "The day's matches could not be loaded. Spix tries again in a minute." : "Loading the day's matches…"}</p>`;
      if (day.failed) { clearTimeout(this._timer); this._timer = setTimeout(() => this._tick(), FX_FAST); }
      return;
    }
    const groups = fxGroups(matches, { league: this.league, query: this.query });
    if (!total) list.innerHTML = `<p class="fx-nomatch">${fxEmpty(fxDayName(this.date))}</p>`;
    else if (!groups.length) list.innerHTML = `<p class="fx-nomatch">No team matches "${fxEsc(this.query.trim())}" on this day.</p>`;
    else {
      list.innerHTML = groups.map(g => fxLeagueHead(g) + g.matches.map(m => fxRow(m, {
        selected: String(m.event_id) === String(this.selected), flash: this.flash.has(String(m.event_id)) })).join('')).join('');
    }
    if (this.flash.size) {
      const shown = new Set(this.flash);
      setTimeout(() => { shown.forEach(id => this.flash.delete(id)); list.querySelectorAll('.fx-match.goal').forEach(el => el.classList.remove('goal')); }, 4000);
    }
  },
};

if (typeof window !== 'undefined' && typeof document !== 'undefined') {
  window.spixFixtures = fixturesTab;
  // A permanent tab (owner, 14 Dec): no asking first. The router ran before this file loaded, so a page opened on
  // #fixtures starts the tab here.
  if (typeof appModule !== 'undefined' && appModule.currentTab === 'scores') fixturesTab.show();
}
