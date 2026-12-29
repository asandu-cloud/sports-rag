/* The Prices tab of the Fixtures panel (D176, owner 30 Dec): what the bookmakers' prices were before kickoff and how they
   moved, for 19 markets and their lines. One chart at the top follows the price that was tapped; dragging along it sets
   every price to that moment. The history is /api/fixtures-tab/match/{event_id}/prices (D177). Loaded before
   fixtures-tab.js, whose small helpers (fxEsc, fxPrice, fxShort, fxPhase, fxLocal) it uses when it draws. The functions
   that count are pure and tested in node (test_fixture_prices_web.js); fpControl answers the clicks and drags. */
// [key, name, [[market, version name], …]]: one row each, with a menu for its versions.
const FP_FAMILIES = [
  ['result', 'Result', [['moneyline', 'Full match'], ['double_chance', 'Double chance'], ['h1_moneyline', '1st half'], ['h2_moneyline', '2nd half']]],
  ['goals', 'Goals', [['goals', 'Both teams'], ['home_goals', '{home}'], ['away_goals', '{away}'], ['h1_goals', '1st half'], ['h2_goals', '2nd half']]],
  ['btts', 'Both teams score', [['btts', 'Full match']]],
  ['handicap', 'Handicap', [['spreads', 'Goals']]],
  ['corners', 'Corners', [['corners', 'Both teams'], ['home_corners', '{home}'], ['away_corners', '{away}'], ['corners_spreads', 'Handicap']]],
  ['cards', 'Cards', [['cards', 'Both teams'], ['home_cards', '{home}'], ['away_cards', '{away}'], ['cards_spreads', 'Handicap']]],
];
const FP_MARKETS = FP_FAMILIES.flatMap(f => f[2].map(v => v[0]));
const fpFamily = market => FP_FAMILIES.find(f => f[2].some(v => v[0] === market))[0];
const fpHand = market => market.endsWith('spreads');
const fpLined = market => !market.endsWith('moneyline') && market !== 'double_chance' && market !== 'btts';
const fpSides = market => (market === 'double_chance' ? ['home_draw', 'home_away', 'draw_away'] : market === 'btts' ? ['yes', 'no']
  : fpHand(market) ? ['home', 'away'] : fpLined(market) ? ['over', 'under'] : ['home', 'draw', 'away']);

// The answer with each side as one entry per update, [middle, lowest, highest, bookmakers] or null before its first: a
// list holds changes only, and the last one stands until the next.
function fpBook(answer) {
  const times = answer?.times || [], markets = {};
  for (const market of FP_MARKETS) for (const [line, sides] of Object.entries(answer?.markets?.[market] || {})) {
    if (!fpSides(market).every(side => sides[side]?.length)) continue;
    const full = list => { const out = []; let now = null, next = 0; for (let i = 0; i < times.length; i++) { if (list[next]?.[0] === i) now = list[next++].slice(1); out.push(now); } return out; };
    const filled = fpSides(market).map(side => [side, full(sides[side])]);
    if (filled.every(([, series]) => series.at(-1))) (markets[market] ||= {})[line] = Object.fromEntries(filled);
  }
  return { times, markets, kickoff: answer?.kickoff, frozen: Boolean(answer?.frozen) };
}

// The first price: the first update with three bookmakers, or as many as ever priced the bet.
function fpFirst(series) {
  const need = Math.min(3, Math.max(...series.map(p => (p ? p[3] : 0)))), i = series.findIndex(p => p && p[3] >= need);
  return { price: series[i], i };
}
// How much more likely the bookmakers came to think it, in chance.
const fpGain = series => 1 / series.at(-1)[0] - 1 / fpFirst(series).price[0];
const fpLines = (book, market) => Object.keys(book.markets[market]).sort((a, b) => a - b);
// The line whose two prices are closest, among those at least half as many bookmakers price as the most priced one.
function fpMainLine(book, market) {
  if (!fpLined(market)) return '';
  const last = (line, i) => book.markets[market][line][fpSides(market)[i]].at(-1), lines = fpLines(book, market), most = Math.max(...lines.map(l => last(l, 0)[3]));
  const gap = line => Math.abs(last(line, 0)[0] - last(line, 1)[0]);
  return lines.filter(l => last(l, 0)[3] * 2 >= most).sort((a, b) => gap(a) - gap(b))[0];
}
// The bet a market opens on: its main line, and the side whose price shortened most.
function fpMainBet(book, market) {
  const line = fpMainLine(book, market), sides = book.markets[market][line];
  return { market, line, side: fpSides(market).slice().sort((a, b) => fpGain(sides[b]) - fpGain(sides[a]))[0] };
}
// The match's biggest move among the main bets five bookmakers price now and three did at first, or its first market's.
function fpBiggest(book) {
  const bets = FP_MARKETS.filter(m => book.markets[m] && m !== 'double_chance').map(m => fpMainBet(book, m)), of = b => book.markets[b.market][b.line][b.side];
  const wide = bets.filter(b => of(b).at(-1)[3] >= 5 && fpFirst(of(b)).price[3] >= 3).sort((a, b) => fpGain(of(b)) - fpGain(of(a)));
  return wide[0] || bets[0] || null;
}

// What the score has decided: 'in', 'out' or null. Goals count while the match is on; corners and cards at full time only.
// Bets settle on 90 minutes, so nothing is marked in or after extra time.
function fpDecided(detail, market, line, side) {
  const s = detail.status, end = s === 'FT', on = end || ['1H', 'HT', '2H', 'LIVE'].includes(s), g = detail.goals || {}, l = Number(line);
  if (!on || g.home == null || g.away == null) return null;
  const both = x => (x && x.home != null && x.away != null ? [x.home, x.away] : null), goals = both(g);
  const half = s === 'HT' ? goals : both(detail.half_time);
  let count = goals, done = end;
  if (market.includes('corners')) { count = end ? both({ home: detail.stats?.home?.corners, away: detail.stats?.away?.corners }) : null; }
  else if (market.includes('cards')) { count = end ? both(detail.cards) : null; }
  else if (market.startsWith('h1_')) { count = s === '1H' ? goals : half; done = s !== '1H'; }
  else if (market.startsWith('h2_')) count = half && s !== 'HT' ? goals.map((n, i) => n - half[i]) : null;
  if (!count) return null;
  const say = ok => (ok ? 'in' : 'out');
  if (market === 'btts') { const yes = count[0] > 0 && count[1] > 0; return yes || done ? say(yes === (side === 'yes')) : null; }
  if (side === 'over' || side === 'under') {
    const n = market.startsWith('home_') ? count[0] : market.startsWith('away_') ? count[1] : count[0] + count[1];
    return n > l ? say(side === 'over') : done ? say(side === 'under') : null;
  }
  if (!done) return null;
  const by = count[0] - count[1];
  if (fpHand(market)) { const margin = by + l; return margin === 0 ? null : say(side === 'home' ? margin > 0 : margin < 0); }
  if (market === 'double_chance') return say({ home_draw: by >= 0, home_away: by !== 0, draw_away: by <= 0 }[side]);
  return say(side === (by > 0 ? 'home' : by < 0 ? 'away' : 'draw'));
}

// ----- Words -----
const fpSigned = x => (x > 0 ? `+${x}` : x < 0 ? `−${Math.abs(x)}` : '0');
function fpSideName(detail, side) {
  const home = fxShort(detail.home?.name), away = fxShort(detail.away?.name);
  return { over: 'Over', under: 'Under', yes: 'Yes', no: 'No', home, draw: 'Draw', away, home_draw: `${home} or draw`, home_away: `${home} or ${away}`, draw_away: `${away} or draw` }[side];
}
function fpName(detail, { market, line, side }) {
  const half = market.startsWith('h1_') ? ' in the 1st half' : market.startsWith('h2_') ? ' in the 2nd half' : '', name = fpSideName(detail, side);
  const unit = market.includes('corners') ? ' corners' : market.includes('cards') ? ' cards' : ' goals';
  if (market === 'btts') return side === 'yes' ? 'Both teams to score' : 'Not both teams to score';
  if (market === 'double_chance') return name;
  if (market === 'spreads' && Number(line) === 0) return `${name}, draw no bet`;
  if (fpHand(market)) return `${name} ${fpSigned(side === 'home' ? Number(line) : -Number(line))}${market === 'spreads' ? '' : unit}`;
  if (fpLined(market)) return `${market.startsWith('home_') ? `${fpSideName(detail, 'home')} ${side}` : market.startsWith('away_') ? `${fpSideName(detail, 'away')} ${side}` : name} ${line}${unit}${half}`;
  return `${side === 'draw' ? 'Draw' : `${name} to win`}${half}`;
}
const fpWhen = iso => `${fxDayName(fxLocalDate(iso))}, ${fxLocal(iso)}`;
const FP_SAY = { down: 'shortened', up: 'drifted' };
const FP_ICON = {
  down: '<svg viewBox="0 0 10 10" aria-hidden="true"><path d="M5 8.4 1 2h8z"/></svg>', up: '<svg viewBox="0 0 10 10" aria-hidden="true"><path d="M5 1.6 9 8H1z"/></svg>',
  open: '<svg class="fp-chev" viewBox="0 0 12 12" aria-hidden="true"><path d="m2.5 4.5 3.5 3.5 3.5-3.5"/></svg>', in: '<svg class="fp-tick" viewBox="0 0 12 12" aria-hidden="true"><path d="m2.2 6.4 2.6 2.6 5-5.6"/></svg>',
  play: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M3 1.8v8.4L10 6z"/></svg>', stop: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 2.5h7v7h-7z"/></svg>',
};
// The first price and the one at update i, as the reader sees them (two places), or null before there was one.
function fpAt(series, i) {
  const first = fpFirst(series), now = i >= first.i ? series[i] : null;
  if (!now) return null;
  const by = Math.round(now[0] * 100) - Math.round(first.price[0] * 100);
  return { first: first.price[0], now, move: by < 0 ? 'down' : by > 0 ? 'up' : '' };
}
const fpPair = x => (x ? `<span class="first">${fxPrice(x.first)}</span><span class="fp-mv ${x.move}">${FP_ICON[x.move] || ''}</span><b>${fxPrice(x.now[0])}</b>` : '<b>–</b>');

// ----- The chart -----
const FP_W = 384, FP_H = 138, FP_X0 = 36, FP_X1 = 320, FP_Y0 = 12, FP_Y1 = 114;
const FP_TICKS = [1.01, 1.05, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.2, 2.4, 2.6, 2.8, 3, 3.5, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100];
const fpMs = iso => fxDate(iso).getTime();
// Time to x: from the first update to kickoff, or to the last update before then.
function fpScale(book) {
  const a = fpMs(book.times[0]), b = Math.max(fpMs(book.times.at(-1)), book.frozen ? fpMs(book.kickoff) : 0);
  return ms => FP_X0 + (b > a ? (ms - a) / (b - a) : 1) * (FP_X1 - FP_X0);
}
function fpNearest(book, x) {
  if (x > FP_X1 - 3) return book.times.length - 1;
  const X = fpScale(book), away = t => Math.abs(X(fpMs(t)) - x);
  return book.times.reduce((best, t, i, all) => (away(t) <= away(all[best]) ? i : best), 0);
}
// The tapped price as a line with the lowest-to-highest band; a result's other outcomes run behind it. Prices hold until
// the next update, so the lines step, on a log scale so equal moves look equal.
function fpChart(detail, book, bet, i) {
  const all = book.markets[bet.market][bet.line], own = all[bet.side], from = fpFirst(own).i, X = fpScale(book), last = book.times.length - 1;
  const others = fpSides(bet.market).length === 3 ? fpSides(bet.market).filter(side => side !== bet.side) : [];
  const points = series => series.map((p, j) => [X(fpMs(book.times[j])), p]).filter(([, p]) => p), mine = points(own).slice(-(last + 1 - from));
  const values = mine.flatMap(([, p]) => [p[1], p[2]]).concat(others.flatMap(side => points(all[side]).map(([, p]) => p[0])));
  let low = Math.log(Math.min(...values)), high = Math.log(Math.max(...values));
  const room = Math.max(.02, (.12 - (high - low)) / 2); low -= room; high += room;
  const Y = v => FP_Y1 - (Math.log(v) - low) / (high - low) * (FP_Y1 - FP_Y0), at = v => Y(v).toFixed(1), x1 = n => n.toFixed(1);
  const step = (list, f) => `M${x1(list[0][0])} ${at(f(list[0][1]))}${list.slice(1).map(([x, p]) => `H${x1(x)}V${at(f(p))}`).join('')}H${FP_X1}`;
  const under = mine.slice(1).reverse().map(([x], j) => `H${x1(x)}V${at(mine[mine.length - 2 - j][1][1])}`).join('');
  const fit = FP_TICKS.filter(v => Y(v) > FP_Y0 + 2 && Y(v) < FP_Y1 - 4), every = Math.ceil(fit.length / 3), ticks = fit.filter((_, j) => j % every === Math.floor(every / 2));
  const days = [], first = new Date(fpMs(book.times[0]));
  for (let d = new Date(first.getFullYear(), first.getMonth(), first.getDate() + 1); X(d.getTime()) < FP_X1 - 62; d = new Date(d.getFullYear(), d.getMonth(), d.getDate() + 1)) if (X(d.getTime()) > FP_X0 + 16) days.push(d);
  const skip = Math.ceil(days.length / 4), now = i >= from ? own[i] : null, cx = i === last ? FP_X1 : X(fpMs(book.times[i]));
  const labels = [{ y: Y((now || own[from])[0]), text: now ? fxPrice(now[0]) : '–', on: true }, ...others.filter(side => all[side][i]).map(side => ({ y: Y(all[side][i][0]), text: side === 'draw' ? 'Draw' : fpSideName(detail, side).split(' ')[0].slice(0, 9) }))].sort((a, b) => a.y - b.y);
  labels.forEach((l, j) => { if (j) l.y = Math.max(l.y, labels[j - 1].y + 15); });
  return `<div class="fp-chart" data-fp-chart><svg viewBox="0 0 ${FP_W} ${FP_H}" role="img" aria-label="${fxEsc(fpName(detail, bet))}: ${fxPrice(own[from][0])} on ${fpWhen(book.times[from])}, ${fxPrice(own[last][0])} on ${fpWhen(book.times[last])}">
    ${ticks.map(v => `<line class="grid" x1="${FP_X0}" x2="${FP_X1}" y1="${at(v)}" y2="${at(v)}"/><text x="0" y="${x1(Y(v) + 4)}">${fxPrice(v)}</text>`).join('')}
    ${days.filter((_, j) => j % skip === 0).map(d => `<text x="${x1(X(d.getTime()))}" y="${FP_H - 6}" text-anchor="middle">${fxDayMonth(d.toISOString())}</text>`).join('')}<text class="end" x="${FP_X1}" y="${FP_H - 6}" text-anchor="end">${book.frozen ? 'Kickoff' : 'Now'}</text>
    ${others.map(side => `<path class="oth" d="${step(points(all[side]), p => p[0])}"/>`).join('')}<path class="band" d="${step(mine, p => p[2])}V${at(mine.at(-1)[1][1])}${under}H${x1(mine[0][0])}Z"/><path class="ln" d="${step(mine, p => p[0])}"/>
    <line class="cur" x1="${x1(cx)}" x2="${x1(cx)}" y1="${FP_Y0 - 6}" y2="${FP_Y1}"/>${now ? `<circle cx="${x1(cx)}" cy="${at(now[0])}" r="5"/>` : ''}
    ${labels.map(l => `<text class="lab${l.on ? ' on' : ''}" x="${FP_X1 + 9}" y="${x1(l.y + 5)}">${fxEsc(l.text)}</text>`).join('')}</svg>
    ${last ? `<span class="fp-grip" role="slider" tabindex="0" aria-label="Time" aria-valuemin="0" aria-valuemax="${last}" aria-valuenow="${i}" aria-valuetext="${fpWhen(book.times[i])}" style="left:${(cx / FP_W * 100).toFixed(2)}%"></span>` : ''}</div>`;
}
// A row's small line: the shape of the move, with the price at the end marked.
function fpSpark(series) {
  const v = series.slice(fpFirst(series).i).map(p => Math.log(p[0])), low = Math.min(...v), high = Math.max(...v), y = x => (11 - (x - (low + high) / 2) / Math.max(high - low, .06) * 16).toFixed(1), w = 44 / Math.max(1, v.length - 1);
  return `<svg class="fp-spark" viewBox="0 0 50 22" aria-hidden="true"><path d="M2 ${y(v[0])}${v.slice(1).map((x, i) => `H${(2 + w * (i + 1)).toFixed(1)}V${y(x)}`).join('')}"/><circle cx="46" cy="${y(v.at(-1))}" r="2.6"/></svg>`;
}

// ----- The tab. `view`: the charted bet, the open row, each row's version, and the moment (null: the last update). -----
function fpFresh(book) {
  const versions = {};
  for (const [family, , list] of FP_FAMILIES) versions[family] = list.map(v => v[0]).find(m => book.markets[m]) || null;
  return { bet: fpBiggest(book), biggest: true, open: null, versions, all: {}, at: null, playing: false };
}
const fpNow = (book, view) => Math.min(view.at ?? book.times.length - 1, book.times.length - 1);
function fpHero(detail, book, view) {
  const i = fpNow(book, view), last = i === book.times.length - 1, x = fpAt(book.markets[view.bet.market][view.bet.line][view.bet.side], i);
  const move = !x ? '' : x.move ? ` ${FP_SAY[x.move]} ${fxPrice(x.first)} to <b>${fxPrice(x.now[0])}</b>` : ` unchanged at <b>${fxPrice(x.now[0])}</b>`;
  const books = !x ? 'No price yet at this time' : x.now[3] > 1 ? `Middle of ${x.now[3]} bookmakers, ${fxPrice(x.now[1])} to ${fxPrice(x.now[2])}` : 'One bookmaker';
  return `<div class="fp-hero"><div class="fp-say"><p><b>${fxEsc(fpName(detail, view.bet))}</b>${move}</p><small>${view.biggest ? 'Biggest move. ' : ''}${books}</small></div>${fpChart(detail, book, view.bet, i)}
    <div class="fp-time"><p aria-live="${view.playing ? 'off' : 'polite'}"><b>${last ? (book.frozen ? 'Prices before kickoff' : 'Prices now') : fpWhen(book.times[i])}</b>${last ? `<small>${fpWhen(book.times[i])}</small>` : ''}</p>${last || view.playing ? '' : `<button type="button" class="fp-link" data-fp-last>${book.frozen ? 'Back to kickoff' : 'Back to now'}</button>`}${book.times.length > 1 ? `<button type="button" class="fp-play" data-fp-play>${view.playing ? `${FP_ICON.stop}Stop` : `${FP_ICON.play}Replay`}</button>` : ''}</div></div>`;
}
function fpLadder(detail, book, view, market) {
  const i = fpNow(book, view), sides = fpSides(market), hand = fpHand(market);
  const cell = (line, side, label) => {
    const x = fpAt(book.markets[market][line][side], i), state = fpDecided(detail, market, line, side), on = view.bet.market === market && view.bet.line === line && view.bet.side === side, tick = state === 'in' ? FP_ICON.in : '';
    return `<button type="button" class="fp-cell${state ? ` ${state}` : ''}" data-fp-bet="${market}|${line}|${side}" aria-pressed="${on}" aria-label="${fxEsc(fpName(detail, { market, line, side }))}: ${x ? `${fxPrice(x.first)} first, then ${fxPrice(x.now[0])}` : 'no price yet'}${state === 'in' ? ', in' : state ? ', lost' : ''}">${label ? `<span class="nm">${tick}<span>${fxEsc(label)}</span></span>` : tick}<span class="fp-pr">${fpPair(x)}</span></button>`;
  };
  if (!fpLined(market)) return `<div class="fp-rows">${sides.map(side => cell('', side, fpSideName(detail, side))).join('')}</div>`;
  const lines = fpLines(book, market), from = Math.max(0, Math.min(lines.length - 5, lines.indexOf(fpMainLine(book, market)) - 2)), shown = view.all[market] || lines.length <= 6 ? lines : lines.slice(from, from + 5);
  return `<div class="fp-lad${hand ? ' hand' : ''}" role="group" aria-label="Lines"><div class="fp-lh" aria-hidden="true">${hand ? '' : '<span>Line</span>'}${sides.map(side => `<span>${fxEsc(fpSideName(detail, side))}</span>`).join('')}</div>
    ${shown.map(line => `<div class="fp-lr">${hand ? '' : `<span class="li">${line}</span>`}${sides.map((side, j) => cell(line, side, hand ? fpSigned(j ? -Number(line) : Number(line)) : '')).join('')}</div>`).join('')}</div>
    ${lines.length > 6 ? `<button type="button" class="fp-link" data-fp-all="${market}">${view.all[market] ? 'Show the main lines' : `Show all ${lines.length} lines`}</button>` : ''}`;
}
function fpRow(detail, book, view, [family, name, list]) {
  const market = view.versions[family], has = list.filter(v => book.markets[v[0]]), open = view.open === family;
  if (!market) return '';
  const bet = fpMainBet(book, market), series = book.markets[market][bet.line][bet.side], fill = t => t.replace('{home}', fpSideName(detail, 'home')).replace('{away}', fpSideName(detail, 'away'));
  const menu = has.length < 2 ? '' : `<label class="fp-menu" for="fpMenu"><span class="fp-sr">Which ${name.toLowerCase()} prices</span><select id="fpMenu" data-fp-version="${family}">${has.map(v => `<option value="${v[0]}"${v[0] === market ? ' selected' : ''}>${fxEsc(fill(v[1]))}</option>`).join('')}</select>${FP_ICON.open}</label>`;
  return `<section class="fp-fam${open ? ' on' : ''}"><button type="button" class="fp-head" data-fp-family="${family}" aria-expanded="${open}"><span class="ft"><b>${name}</b>${open ? '' : `<small>${fxEsc(market === 'btts' ? fpSideName(detail, bet.side) : fpName(detail, bet))}</small>`}</span>${open ? '' : `${fpSpark(series)}<span class="fp-pr">${fpPair(fpAt(series, fpNow(book, view)))}</span>`}${FP_ICON.open}</button>${open ? `<div class="fp-open">${menu}${fpLadder(detail, book, view, market)}</div>` : ''}</section>`;
}
// `prices`: undefined while it loads, null when it failed, else {book, view}.
function fpTab(detail, prices) {
  if (prices === undefined) return '<p class="fx-quiet">Loading prices…</p>';
  if (!prices) return '<p class="fx-quiet">Prices could not load.</p><button type="button" class="fx-btn" data-fp-retry>Try again</button>';
  const { book, view } = prices;
  if (!view.bet) return '<p class="fx-quiet">No prices for this match yet.</p>';
  const marked = FP_MARKETS.some(m => book.markets[m] && fpLines(book, m).some(line => fpSides(m).some(side => fpDecided(detail, m, line, side) === 'in')));
  return `<div class="fp">${fpHero(detail, book, view)}<div>${FP_FAMILIES.map(f => fpRow(detail, book, view, f)).join('')}</div>
    <p class="fx-cap">${marked ? `<span class="fp-lime">${FP_ICON.in}</span> ${detail.status === 'FT' ? 'Came in.' : 'Already in.'} ` : ''}<span class="fp-mv down">${FP_ICON.down}</span> Shortened: more likely. <span class="fp-mv up">${FP_ICON.up}</span> Drifted: less likely.</p></div>`;
}
// ----- End of pure helpers -----

// The clicks, drags and keys. `host`: {prices(), draw(focus), retry(), el} from fixtures-tab.js.
const fpControl = {
  _timer: null,

  stop(view) {
    clearInterval(this._timer);
    this._timer = null;
    if (view) view.playing = false;
  },

  _still: () => Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches),

  replay(host) {
    const { book, view } = host.prices(), last = book.times.length - 1;
    if (view.playing) { this.stop(view); return host.draw('[data-fp-play]'); }
    this.stop(view);
    view.at = 0;
    if (this._still()) return host.draw('[data-fp-play]');
    view.playing = true;
    host.draw('[data-fp-play]');
    this._timer = setInterval(() => {
      // The panel closed, or shows another tab or match: the replay ends with it.
      if (host.prices()?.view !== view || !host.el.querySelector('.fp')) return this.stop(view);
      view.at += 1;
      if (view.at >= last) { this.stop(view); view.at = null; }
      host.draw('[data-fp-play]');
    }, 150);
  },

  // True when the click was the tab's own.
  click(event, host) {
    const el = event.target.closest('[data-fp-family],[data-fp-bet],[data-fp-all],[data-fp-play],[data-fp-last],[data-fp-retry]');
    if (!el) return false;
    if ('fpRetry' in el.dataset) { host.retry(); return true; }
    const { book, view } = host.prices(), { fpFamily: family, fpBet: bet, fpAll: all } = el.dataset;
    if ('fpPlay' in el.dataset) { this.replay(host); return true; }
    if (family) {
      view.open = view.open === family ? null : family;
      if (view.open) this._chart(view, fpMainBet(book, view.versions[family]));
    }
    if (bet) { const [market, line, side] = bet.split('|'); this._chart(view, { market, line, side }); }
    if (all) view.all[all] = !view.all[all];
    if ('fpLast' in el.dataset) { this.stop(view); view.at = null; }
    host.draw(family ? `[data-fp-family="${family}"]` : bet ? `[data-fp-bet="${bet}"]` : all ? `[data-fp-all="${all}"]` : '[data-fp-play]');
    if (family && view.open) this._reveal(host.el);
    return true;
  },

  _chart(view, bet) { view.bet = bet; view.biggest = false; },

  // An opened market comes into view under the chart, as far as its head allows; the panel may run below the window.
  _reveal(el) {
    const row = el.querySelector('.fp-fam.on').getBoundingClientRect(), box = el.getBoundingClientRect(), hero = el.querySelector('.fp-hero'), tabs = el.querySelector('.fx-tabs').offsetHeight;
    const above = box.top + tabs + (getComputedStyle(hero).position === 'sticky' ? hero.offsetHeight : 0); // where the chart ends once it sticks
    const by = Math.min(row.bottom + 12 - Math.min(box.bottom, window.innerHeight), row.top - above);
    if (by > 0) el.scrollBy({ top: by, behavior: this._still() ? 'auto' : 'smooth' });
  },

  change(event, host) {
    const family = event.target.dataset?.fpVersion;
    if (!family) return;
    const { book, view } = host.prices();
    view.versions[family] = event.target.value;
    this._chart(view, fpMainBet(book, event.target.value));
    host.draw('[data-fp-version]');
  },

  // Anywhere on the chart: every price goes to that moment, and follows until the pointer lifts.
  down(event, host) {
    if (event.button || !event.target.closest('[data-fp-chart]')) return;
    const { book, view } = host.prices();
    if (book.times.length < 2) return;
    this.stop(view);
    const move = e => {
      const box = host.el.querySelector('[data-fp-chart]')?.getBoundingClientRect();
      if (!box || host.prices()?.view !== view) return;
      const i = fpNearest(book, (e.clientX - box.left) / box.width * FP_W), at = i === book.times.length - 1 ? null : i;
      if (at !== view.at) { view.at = at; host.draw(); }
    };
    const end = () => { ['pointermove', 'pointerup', 'pointercancel'].forEach((name, i) => removeEventListener(name, i ? end : move)); host.draw(); };
    addEventListener('pointermove', move); addEventListener('pointerup', end); addEventListener('pointercancel', end);
    view.at = view.at ?? null;
    move(event);
  },

  key(event, host) {
    if (!event.target.closest?.('.fp-grip')) return;
    const { book, view } = host.prices(), last = book.times.length - 1, i = fpNow(book, view);
    const to = { ArrowLeft: i - 1, ArrowDown: i - 1, ArrowRight: i + 1, ArrowUp: i + 1, Home: 0, End: last }[event.key];
    if (to === undefined) return;
    event.preventDefault();
    this.stop(view);
    view.at = to >= last ? null : Math.max(0, to);
    host.draw('.fp-grip');
  },
};
