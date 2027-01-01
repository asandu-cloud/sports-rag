// Spix presentation and Matchday Board.

// ----- Utilities -----
function esc(str) {
  const d = document.createElement('div');
  d.textContent = str;
  // Double quotes are escaped too so the result is safe inside attributes.
  return d.innerHTML.replace(/"/g, '&quot;');
}

// ----- Pure render helpers (no DOM access; also loaded by Scripts/tests) -----

const ICONS = {
  plus: '<svg class="icon" width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 5v14M5 12h14" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
  check: '<svg class="icon" width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="m5 12.5 4.5 4.5L19 7.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  close: '<svg class="icon" width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
  chevron: '<svg class="icon" width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="m9 6 6 6-6 6" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
};
// Content for add-to-slip buttons: icon only on compact buttons, icon plus label on market buttons.
function addButtonContent(added, withLabel, label = 'Add') {
  const icon = added ? ICONS.check : ICONS.plus;
  return withLabel
    ? `${icon}<span>${added ? 'Added' : label}</span>`
    : `${icon}<span class="sr-only">${added ? 'Remove from slip' : 'Add to slip'}</span>`;
}

function pluralise(count, singular, plural = `${singular}s`) {
  return `${count} ${count === 1 ? singular : plural}`;
}

// A Match Read's model figures arrive as structured card metrics, so every card
// draws the projected total and the home/draw/away balance the same way,
// whichever source wrote the briefing prose.
function figuresMarkup(metrics, home, away, className) {
  if (!metrics) return '';
  const parts = [];
  if (Number.isFinite(metrics.projectedTotal)) {
    const split = Number.isFinite(metrics.teamGoals.home) && Number.isFinite(metrics.teamGoals.away)
      ? `<span class="figures-split">${esc(home)} ${metrics.teamGoals.home.toFixed(2)} · ${esc(away)} ${metrics.teamGoals.away.toFixed(2)}</span>`
      : '';
    parts.push(`<div class="figures-total"><div><span class="figures-label">Projected total goals</span>${split}</div><mark class="figure-mark">${metrics.projectedTotal.toFixed(2)}</mark></div>`);
  }
  const balance = metrics.resultBalance;
  if (balance) {
    const pct = value => Math.round(value);
    parts.push(`<div class="figures-balance">
      <span class="sr-only">Result balance: ${esc(home)} ${pct(balance.home)}%, draw ${pct(balance.draw)}%, ${esc(away)} ${pct(balance.away)}%.</span>
      <span class="balance-track" aria-hidden="true"><i style="flex:${balance.home}"></i><i style="flex:${balance.draw}"></i><i style="flex:${balance.away}"></i></span>
      <span class="balance-legend" aria-hidden="true"><span>Home <b>${pct(balance.home)}%</b></span><span>Draw <b>${pct(balance.draw)}%</b></span><span>Away <b>${pct(balance.away)}%</b></span></span>
    </div>`);
  }
  return parts.length ? `<div class="${className}">${parts.join('')}</div>` : '';
}

// Fallback for servers that predate card metrics: recover the model figures
// from the deterministic briefing wording. Free-form prose is never guessed at.
function briefingFigures(bullets, summary) {
  const lines = [...(bullets || []), summary || ''].map(line => String(line || ''));
  const number = text => (text == null ? null : Number(text));
  let resultBalance = null;
  let projectedTotal = null;
  let teamGoals = { home: null, away: null };
  for (const line of lines) {
    const balance = line.match(/^Result balance:.*?(\d+(?:\.\d+)?)%,\s*draw\s+(\d+(?:\.\d+)?)%,.*?(\d+(?:\.\d+)?)%\.?$/i)
      || line.match(/(\d+(?:\.\d+)?)% win chance, with the draw at (\d+(?:\.\d+)?)% and .*? at (\d+(?:\.\d+)?)%/i);
    if (balance && !resultBalance) resultBalance = { home: number(balance[1]), draw: number(balance[2]), away: number(balance[3]) };
    const goals = line.match(/^Goals:\s*(\d+(?:\.\d+)?) projected — .*? (\d+(?:\.\d+)?), .*? (\d+(?:\.\d+)?)\.$/)
      || line.match(/projects (\d+(?:\.\d+)?) total goals, split (\d+(?:\.\d+)?) for .*? and (\d+(?:\.\d+)?) for /);
    if (goals && projectedTotal === null) {
      projectedTotal = number(goals[1]);
      teamGoals = { home: number(goals[2]), away: number(goals[3]) };
    }
  }
  return { projectedTotal, teamGoals, resultBalance };
}

// True when every figure in a briefing line is already drawn by figuresMarkup,
// so the line would only repeat it. Lines without figures are never redundant.
function restatesFigures(text, metrics) {
  if (!metrics) return false;
  const tokens = String(text || '').match(/\d+(?:\.\d+)?%?/g) || [];
  if (!tokens.length) return false;
  const goals = [metrics.projectedTotal, metrics.teamGoals.home, metrics.teamGoals.away].filter(Number.isFinite);
  const percents = metrics.resultBalance ? Object.values(metrics.resultBalance) : [];
  return tokens.every(token => {
    const value = parseFloat(token);
    return token.endsWith('%')
      ? percents.some(percent => Math.abs(percent - value) < 0.5)
      : goals.some(goal => Math.abs(goal - value) < 0.006);
  });
}

// Display names for a market group, shared by every surface that names a pick.
const MARKET_LABELS = { goals: 'Goals', btts: 'BTTS', corners: 'Corners', cards: 'Cards', sot: 'Shots on target', moneyline: 'Moneyline', spreads: 'Handicap' };
function marketLabel(group) {
  return MARKET_LABELS[group] || group || '';
}

// ----- Recommendation layer (recommendations.v1, design B "tiles", D63) -----
// The block is built by the backend; these helpers only draw it. Chances are the
// bookmakers' own view without their margin, so prices sit beside them as figures.
// The wide list's markets (D158, D161) carry short names for Spix's picks and the slip; their headings are below.
const RECS_MARKETS = {
  moneyline: 'Result', goals: 'Goals', btts: 'Both teams to score', spreads: 'Handicap', corners: 'Corners',
  double_chance: 'Double chance', home_goals: 'Team goals', away_goals: 'Team goals', h1_goals: 'First-half goals',
  h2_goals: 'Second-half goals', h1_moneyline: 'First-half result', h2_moneyline: 'Second-half result',
  home_corners: 'Team corners', away_corners: 'Team corners', corners_spreads: 'Corners handicap', cards: 'Cards',
  cards_spreads: 'Cards handicap', home_cards: 'Team cards', away_cards: 'Team cards',
};
const RECS_UNITS = {
  goals: ' goals', corners: ' corners', cards: ' cards', home_goals: ' goals', away_goals: ' goals', h1_goals: ' goals',
  h2_goals: ' goals', home_corners: ' corners', away_corners: ' corners', home_cards: ' cards', away_cards: ' cards',
};
const RECS_TILE_MARKETS = new Set(['moneyline', 'btts']);
// Handicaps step by the home side's line, each paired with the away side's opposite line.
const RECS_HANDICAPS = new Set(['spreads', 'corners_spreads', 'cards_spreads']);
// Headings for the wide list (D158 7.5.1); {home} and {away} are the team names. Others use RECS_MARKETS.
const RECS_HEADINGS = {
  double_chance: 'Double chance', home_goals: "{home}'s goals", away_goals: "{away}'s goals",
  h1_goals: 'Goals in the first half', h2_goals: 'Goals in the second half', h1_moneyline: 'First-half result',
  h2_moneyline: 'Second-half result', home_corners: "{home}'s corners", away_corners: "{away}'s corners",
  corners_spreads: 'Corners handicap', cards: 'Cards', cards_spreads: 'Cards handicap', home_cards: "{home}'s cards",
  away_cards: "{away}'s cards",
};
// Explore the match's families on a wide read, each with its markets and the words on their choices (D161).
const RECS_FAMILIES = [
  { id: 'result', name: 'Result', markets: [['moneyline', 'Full time'], ['double_chance', 'Double chance'], ['h1_moneyline', 'First half'], ['h2_moneyline', 'Second half']] },
  { id: 'goals', name: 'Goals', markets: [['goals', 'Match'], ['home_goals', '{home}'], ['away_goals', '{away}'], ['h1_goals', 'First half'], ['h2_goals', 'Second half']] },
  { id: 'btts', name: 'Both teams to score', markets: [['btts', 'Full time']] },
  { id: 'handicap', name: 'Handicap', markets: [['spreads', 'Full time']] },
  { id: 'corners', name: 'Corners', markets: [['corners', 'Match'], ['home_corners', '{home}'], ['away_corners', '{away}'], ['corners_spreads', 'Handicap']] },
  { id: 'cards', name: 'Cards', markets: [['cards', 'Match'], ['cards_spreads', 'Handicap'], ['home_cards', '{home}'], ['away_cards', '{away}']] },
];
const RECS_ALWAYS_LISTED = new Set(['moneyline', 'goals', 'btts', 'spreads', 'corners']);
function chancePercent(p) {
  return `${Math.min(99, Math.max(1, Math.round(Number(p) * 100)))}%`;
}

// A chance as members read it (D157): one figure with its name, "64% chance".
function chanceText(p) {
  return `${chancePercent(p)} chance`;
}

// The backend's verdict on a pick's past matches, in plain words (D157). A sentence not listed shows as it comes.
const PLAIN_VERDICTS = {
  'All three groups agree.': 'Past matches back this bet.',
  'Both groups agree.': 'Past matches back this bet.',
  'Two of the three groups agree.': 'Most past matches back this bet.',
  'All three groups lean against it.': 'Past matches went against this bet.',
  'Both groups lean against it.': 'Past matches went against this bet.',
  'Two of the three groups lean against it.': 'Most past matches went against this bet.',
  'Only one group clearly agrees.': 'Some past matches back this bet.',
  'The groups are split.': 'Past matches point both ways.',
  "The groups don't settle it.": "Past matches don't settle it.",
  'In line with the price.': 'Past matches went about as the price said.',
};

function plainVerdict(sentence) {
  const text = String(sentence ?? '');
  return Object.prototype.hasOwnProperty.call(PLAIN_VERDICTS, text) ? PLAIN_VERDICTS[text] : text;
}

// A long shot says so once, before the chance.
function recsChance(option) {
  const longShot = typeof option.long_shot === 'boolean' ? option.long_shot : option.chance < 0.25;
  return (longShot ? 'A long shot: ' : '') + chanceText(option.chance);
}

// The "i" beside a card's chance (D157): a button, and the line it opens under the chance, closed at first.
function recsChanceInfo(chance, id) {
  return {
    button: `<button type="button" class="recs-info" data-recs-info="${id}" aria-expanded="false" aria-controls="${id}" aria-label="What this chance means">i</button>`,
    text: `<p class="recs-info-text" id="${id}" hidden>This is the bookmakers' view, with their margin taken out. Out of 100 matches like this one, about ${chancePercent(chance).slice(0, -1)} would go this way.</p>`,
  };
}

function recsPrice(value) {
  const price = Number(value);
  return value != null && Number.isFinite(price) ? price.toFixed(2) : '';
}

function recsMarketName(market) {
  return RECS_MARKETS[market] || marketLabel(market);
}

const recsTeams = (words, home, away) => words.replace('{home}', home).replace('{away}', away);

function recsMarketHeading(market, home, away) {
  return RECS_HEADINGS[market] ? recsTeams(RECS_HEADINGS[market], home, away) : recsMarketName(market);
}

// The families with the markets this read lists: a new market only with options, today's five as the block lists
// them; a market the frontend does not know is left out, so no raw key shows.
function recsFamilies(block, home, away) {
  const listed = new Map((block?.markets || []).map(m => [m.market, m]));
  const shown = key => listed.has(key) && (RECS_ALWAYS_LISTED.has(key) || Boolean(listed.get(key).options?.length));
  return RECS_FAMILIES.map(family => ({
    id: family.id,
    name: family.name,
    markets: family.markets.filter(([key]) => shown(key)).map(([key, choice]) => ({ key, choice: recsTeams(choice, home, away) })),
  })).filter(family => family.markets.length);
}

// The plain words under a market (D161). Both handicaps grade as goals do: a side with line L wins when its count
// plus L beats the other side's (bet_tracker_rules). Cards add how they are counted.
function recsExplainNote(market, homeOption, home, away) {
  const cardsCount = 'A yellow card counts 1 and a red 2, at most 3 a player. Most bookmakers count the same way; check yours.';
  if (market === 'corners_spreads' || market === 'cards_spreads') {
    if (!homeOption || !Number.isFinite(Number(homeOption.line))) return '';
    const unit = market === 'cards_spreads' ? ['card', 'cards'] : ['corner', 'corners'];
    const signed = line => `${line > 0 ? '+' : '−'}${Math.abs(line)}`;
    const side = (team, opp, line) => {
      const n = Math.abs(line) - 0.5;
      if (line < 0) return `${team} ${signed(line)} wins if ${team} get ${n === 0 ? 'more' : `at least ${n + 1} more`} ${unit[1]} than ${opp}.`;
      return n === 0
        ? `${team} ${signed(line)} wins if ${team} get as many ${unit[1]} as ${opp} or more.`
        : `${team} ${signed(line)} wins if ${opp} get no more than ${n} more ${unit[n === 1 ? 0 : 1]} than ${team}.`;
    };
    const line = Number(homeOption.line);
    const note = `${side(home, away, line)} ${side(away, home, -line)}`;
    return market === 'cards_spreads' ? `${note} ${cardsCount}` : note;
  }
  if (market === 'home_corners' || market === 'away_corners') return `Only ${market === 'home_corners' ? home : away}'s corners count.`;
  if (market === 'home_cards' || market === 'away_cards') return `Only ${market === 'home_cards' ? home : away}'s cards count. ${cardsCount}`;
  if (market === 'cards') return cardsCount;
  return '';
}

// The block's prices_as_of is UTC without an offset; it is shown in the viewer's time.
function utcStamp(iso) {
  if (!iso) return null;
  const stamp = new Date(/[zZ]|[+-]\d\d:?\d\d$/.test(iso) ? iso : `${iso}Z`);
  return Number.isNaN(stamp.getTime()) ? null : stamp;
}

function recsClock(iso) {
  const stamp = utcStamp(iso);
  if (!stamp) return '';
  const pad = n => String(n).padStart(2, '0');
  return `${pad(stamp.getHours())}:${pad(stamp.getMinutes())}`;
}

// The block, unless absent or switched off with ?recs=off (to compare with the old page).
function recommendationsFor(card, search) {
  const block = card?.recommendations;
  if (!block || block.version !== 'recommendations.v1') return null;
  return new URLSearchParams(search || '').get('recs') === 'off' ? null : block;
}

function recsPriced(block) {
  return Boolean(block?.most_likely?.length) || (block?.markets || []).some(m => m.options?.length);
}

// The market's option that is one of the bets listed under Spix's picks, matched on side and line. Only it reads
// "Spix's pick" in Explore the match (owner, 27 Dec, D164). Null for a market with no listed bet.
function recsMostLikelyOption(block, market) {
  const picks = (block?.most_likely || []).filter(p => p.market === market?.market);
  return (market?.options || []).find(o => picks.some(p => p.side === o.side && (p.line ?? null) === (o.line ?? null))) || null;
}

// What the top of the match page lists: Spix's picks and value picks (D164).
function recsSuggestionCount(block) {
  return (block?.most_likely?.length || 0) + (block?.value?.length || 0);
}

// A value item names its side, line and label (D65). Older blocks, and a handicap that
// names neither team (side null), carry only the pick ("Over 10", "Away", "As Roma -1.5"):
// then side and line come from the market's own option when one matches, else the pick's words.
function recsValueLeg(item, block) {
  const unit = RECS_UNITS[item.market] || '';
  const figure = value => (value == null || !Number.isFinite(Number(value)) ? null : Number(value));
  const leg = (side, line, label) => ({
    market: item.market, side, line, label,
    chance: figure(item.chance), worth: figure(item.worth_it_at),
    whole: Boolean(unit) && Number.isInteger(line),
  });
  if (item.side != null) return leg(item.side, item.line ?? null, item.label || String(item.pick || ''));
  const pick = String(item.pick || '');
  const plain = value => String(value).toLowerCase().replace(/\u2212/g, '-').replace(/\s+/g, ' ').trim();
  const options = (block?.markets || []).find(m => m.market === item.market)?.options || [];
  const sideWord = ['home', 'away', 'draw', 'yes', 'no'].find(word => word === plain(pick));
  const known = options.find(o => plain(o.label) === plain(pick) || plain(o.label) === plain(pick + unit))
    || (sideWord ? options.find(o => o.side === sideWord) : null);
  const words = pick.match(/^(over|under)\s+(\d+(?:\.\d+)?)$/i);
  if (known) return leg(known.side, known.line, known.label);
  if (words) return leg(words[1].toLowerCase(), Number(words[2]), pick + unit);
  return leg(sideWord || null, null, pick);
}

// The stepper's lines. Handicap pairs each home line with the away side's opposite line.
function recsStepperPairs(market) {
  const options = market?.options || [];
  if (RECS_HANDICAPS.has(market?.market)) {
    return options.filter(o => o.side === 'home').sort((a, b) => a.line - b.line).map(home => ({
      text: home.label,
      options: [home, options.find(o => o.side === 'away' && o.line === -home.line)].filter(Boolean),
    }));
  }
  const unit = RECS_UNITS[market?.market] || '';
  return [...new Set(options.map(o => o.line).filter(line => line != null))].sort((a, b) => a - b).map(line => ({
    text: `${line}${unit}`,
    options: ['over', 'under'].map(side => options.find(o => o.side === side && o.line === line)).filter(Boolean),
  }));
}

function recsIsSuggestion(market, option) {
  const s = market?.suggestion;
  return Boolean(s) && option.side === s.side && option.line === s.line;
}

// An option's mark in Explore the match: the listed bet, the market's likelier side, or none (D164).
function recsMark(market, option, listed) {
  if (listed && option === listed) return "Spix's pick";
  return recsIsSuggestion(market, option) ? 'More likely' : '';
}

function recsSummary(market, listed) {
  const s = market.suggestion;
  const best = listed || (s ? market.options.find(o => recsIsSuggestion(market, o)) || s : null);
  if (!best) return 'Nothing stands out here. Every option can still be added.';
  return `${listed ? "Spix's pick here" : 'More likely'}: ${best.label}, ${chanceText(best.chance)}.`;
}

// The line shown: the one asked for, else the listed bet's, else the suggestion's, else the middle one.
function recsLineIndex(market, asked, listed = null) {
  const pairs = recsStepperPairs(market);
  if (!pairs.length) return 0;
  if (Number.isInteger(asked)) return Math.min(Math.max(asked, 0), pairs.length - 1);
  const at = pairs.findIndex(pair => pair.options.some(o => (listed ? o === listed : recsIsSuggestion(market, o))));
  return at >= 0 ? at : Math.floor(pairs.length / 2);
}

function recsAddButton(ref, leg, added, label) {
  return `<button type="button" class="recs-add${added ? ' added' : ''}" data-recs-add="${esc(ref)}" aria-label="${added ? 'Remove' : 'Add'} ${esc(leg.label)} ${added ? 'from' : 'to'} your bet">${addButtonContent(added, true, label)}</button>`;
}

// ----- Pick evidence (pick-evidence.v1 from the backend, D82; display D83 from the owner's "Easier to read" mockup) -----
// The story is the top of the match page (D185); under each of Spix's picks a verdict, a detail line and past matches at
// similar odds, each row opening those matches. Every key is optional: without usable evidence a card is as before.
const EVIDENCE_DATE = new Intl.DateTimeFormat('en-GB', { timeZone: 'UTC', day: 'numeric', month: 'short', year: 'numeric' });
const EVIDENCE_SINCE = new Intl.DateTimeFormat('en-GB', { timeZone: 'UTC', month: 'long', year: 'numeric' });
const recsFigure = value => (typeof value === 'number' && Number.isFinite(value) ? value : null);

// The story, when the chance of each result is there.
function recsStory(block) {
  const story = block?.story;
  const chances = story?.result_chances;
  if (!chances || ['home', 'draw', 'away'].some(side => recsFigure(chances[side]) == null)) return null;
  return story;
}

// ----- The top of the match page (D185): the headline carries Spix's figures, one line per team -----
// "Fri 1 Jan", from the day the board is on.
const MATCH_DAY = new Intl.DateTimeFormat('en-GB', { timeZone: 'UTC', weekday: 'short', day: 'numeric', month: 'short' });
function matchDay(iso) {
  return MATCH_DAY.format(new Date(`${iso}T12:00:00Z`)).replace(',', '');
}

// '' without the chance of each result; the page then keeps its plain headline. The form and the rest of
// renderMatchExpected come with _loadMatchTop's answer.
function renderMatchTop(f, meta) {
  const story = recsStory(f.recommendations);
  if (!story) return '';
  const chances = story.result_chances;
  const goals = recsFigure(story.goals_expected?.home) != null && recsFigure(story.goals_expected?.away) != null ? story.goals_expected : null;
  const row = (side, name, logo, favourite) => `
          <tr${favourite ? ' class="is-fav"' : ''}><th scope="row"><span class="mt-name${/\S{14}/.test(name) ? ' is-long' : ''}">${logo ? `<img src="${esc(logo)}" alt="">` : `<span class="mt-none" aria-hidden="true">${esc(String(name).charAt(0))}</span>`}<span>${esc(name)}</span></span><span class="mt-last" data-mt="${side}"><span class="mt-form" aria-hidden="true">${'<i></i>'.repeat(5)}</span></span></th><td>${chancePercent(chances[side])}</td>${goals ? `<td>${goals[side].toFixed(1)}</td>` : ''}</tr>`;
  return `
      <div class="match-hero mt">
        <h1 class="sr-only match-teams-title">${esc(f.home)} v ${esc(f.away)}</h1>
        ${meta}
        <table class="mt-table">
          <thead><tr><td></td><th scope="col">Chance to win</th>${goals ? '<th scope="col">Goals expected</th>' : ''}</tr></thead>
          <tbody>${row('home', f.home, f.visuals?.homeTeamLogo, chances.home >= chances.away)}${row('away', f.away, f.visuals?.awayTeamLogo, chances.away > chances.home)}
          <tr class="mt-draw"><th scope="row">Draw</th><td>${chancePercent(chances.draw)}</td>${goals ? '<td></td>' : ''}</tr></tbody>
        </table>
        ${story.lead ? `<p class="mt-lead">${esc(story.lead)}</p>` : ''}
        <div class="mt-more" data-mt="more">${renderMatchExpected(f)}</div>
      </div>`;
}

// A team's last five results, newest last, from the Research Area's match answer.
function renderMatchForm(matches) {
  const words = (matches || []).filter(m => recsFigure(m.goals_for) != null && recsFigure(m.goals_against) != null).slice(-5)
    .map(m => (m.goals_for > m.goals_against ? 'won' : m.goals_for < m.goals_against ? 'lost' : 'drew'));
  return words.length ? `<span class="mt-form" role="img" aria-label="Last ${pluralise(words.length, 'match', 'matches')}, newest last: ${words.join(', ')}">${words.map(word => `<i class="is-${word}">${word[0].toUpperCase()}</i>`).join('')}</span>` : '';
}

// The teams' averages over their last matches, side by side: [name, home, away], without a figure nobody counted.
const MATCH_COMPARED = [['Goals scored', 'goals_for'], ['Goals let in', 'goals_against'], ['Shots on target', 'sot_for'], ['Corners won', 'corners_for'], ['Cards', 'cards_for']];
const MATCH_COMPARED_MIN = 3;
function matchCompared(home, away) {
  const average = (matches, key) => {
    const values = matches.map(m => recsFigure(m[key])).filter(value => value != null);
    return values.length < MATCH_COMPARED_MIN ? null : values.reduce((a, b) => a + b, 0) / values.length;
  };
  return MATCH_COMPARED.map(([name, key]) => [name, average(home, key), average(away, key)]).filter(([, a, b]) => a != null && b != null);
}

function renderMatchCompare(f, body) {
  const home = body.teams?.home?.last_matches || [], away = body.teams?.away?.last_matches || [];
  const rows = matchCompared(home, away);
  if (!rows.length) return '';
  const count = home.length === away.length ? `${home.length} ` : '';
  const width = (value, a, b) => (100 * value / (Math.max(a, b) || 1)).toFixed(1);
  const met = body.h2h?.[0];
  return `<details class="mt-fold">
          <summary><span>Compare their last ${count}matches</span>${ICONS.chevron}</summary>
          <div class="mt-teams"><span>${esc(f.home)}</span><span>Average a match</span><span>${esc(f.away)}</span></div>
          ${rows.map(([name, a, b]) => `<div class="mt-pair"><p><b>${a.toFixed(1)}</b><span>${name}</span><b>${b.toFixed(1)}</b></p><div class="mt-bars" aria-hidden="true"><i style="width:${width(a, a, b)}%"></i><i style="width:${width(b, a, b)}%"></i></div></div>`).join('')}
          ${met ? `<p class="mt-line">Last ${esc(met.competition.name)} meeting, ${EVIDENCE_DATE.format(new Date(met.date))}: ${esc(met.home.name)} ${met.score.home}–${met.score.away} ${esc(met.away.name)}.</p>` : ''}
        </details>`;
}

// What to expect from the match, from the card; then from the Research Area's answer (`body`) the cards, the referee
// and the comparison. Without `body` yet it keeps their room; null when there is none.
const MATCH_REFEREE_MIN = 5; // fewer matches are not an average
function renderMatchExpected(f, body) {
  const chance = (market, side, line = null) => recsFigure(f.recommendations?.markets?.find(m => m.market === market)?.options
    ?.find(o => o.side === side && (o.line ?? null) === line)?.chance);
  const number = value => (recsFigure(value) == null ? null : value.toFixed(1));
  const over = chance('goals', 'over', 2.5), both = chance('btts', 'yes');
  const facts = [['Over 2.5 goals', over == null ? null : chancePercent(over)], ['Both teams to score', both == null ? null : chancePercent(both)],
    ['Corners', number(recsStory(f.recommendations)?.corners_expected)], ['Cards', number(body?.read?.cards_expected)]].filter(([, value]) => value != null);
  const referee = body?.referee;
  const league = recsFigure(referee?.league_cards_per_match) == null ? '' : ` The ${esc(referee.league.name)} average is ${referee.league_cards_per_match.toFixed(1)}.`;
  return `${facts.length ? `<h2 class="mt-h">Expected in this match</h2>
        <dl class="mt-facts">${facts.map(([name, value]) => `<div><dd>${value}</dd><dt>${name}</dt></div>`).join('')}</dl>` : ''}
        ${referee?.name && referee.matches >= MATCH_REFEREE_MIN && recsFigure(referee.cards_per_match) != null
    ? `<p class="mt-line">Referee <b>${esc(referee.name)}</b> shows <b>${referee.cards_per_match.toFixed(1)}</b> cards a match.${league}</p>` : ''}
        ${body === undefined ? `<div class="mt-wait${f.referee?.name ? ' has-ref' : ''}"></div>` : body ? renderMatchCompare(f, body) : ''}`;
}

// A pick's rows, each joined to the card's group of matches, in the card's order; null unless every row joins up.
function recsPickEvidence(block, item) {
  const shared = block?.evidence;
  const own = item?.evidence;
  if (shared?.version !== 'pick-evidence.v1' || !Array.isArray(shared.groups)) return null;
  if (!own?.verdict || !Array.isArray(own.groups) || !own.groups.length) return null;
  const rows = own.groups.map(row => {
    const group = shared.groups.find(g => g.key === row.key);
    const counted = Number.isInteger(row.won) && Number.isInteger(row.of) && row.of > 0 && row.won >= 0 && row.won <= row.of;
    const matched = Array.isArray(group?.matches) && Array.isArray(row.results) && row.results.length === group.matches.length;
    return counted && matched ? { ...row, group } : null;
  });
  if (rows.some(row => !row)) return null;
  rows.sort((a, b) => shared.groups.indexOf(a.group) - shared.groups.indexOf(b.group));
  return { verdict: String(own.verdict), detail: typeof own.detail === 'string' ? own.detail : '', rows };
}

// A row's name says whose matches they are (D157): "Brighton's past matches", "Similar Premier League matches".
function recsEvidenceName(row, league) {
  const team = row.group.team;
  return team ? `${team}'s past matches` : `Similar ${league ? `${league} ` : 'league '}matches`;
}

function recsEvidenceRow(index, row, league) {
  const team = row.group.team;
  const name = recsEvidenceName(row, league);
  // The odds range keeps to one line, so a narrow card breaks after the count instead.
  const sub = `${row.of} ${row.of === 1 ? 'match' : 'matches'}, ${team ? `<span class="recs-ev-odds">win odds ${recsPrice(row.group.price_from)}–${recsPrice(row.group.price_to)}</span>` : 'closest home and away odds'}`;
  return `
        <button type="button" class="recs-ev-row" data-recs-evidence="${index}:${esc(row.key)}" aria-haspopup="dialog" aria-label="${esc(`${name}: ${row.won} of ${row.of}. See the matches`)}">
          <span class="recs-ev-name"><b>${esc(name)}</b><span>${sub}</span></span>
          <span class="recs-ev-count"><b>${row.won}</b> of ${row.of} ${ICONS.chevron}</span>
          <span class="recs-ev-bar" aria-hidden="true"><i style="width:${(100 * row.won / row.of).toFixed(1)}%"></i></span>
        </button>`;
}

// ----- Priced like this (pick-evidence.v2, D160): past matches where the same bet was priced like tonight -----
// Each pick carries its own rows, and each row is judged against what the price said for those matches.
const PRICED_TAGS = { agrees: 'Backs it', in_line: 'As priced', leans_against: 'Against it' };
const PRICED_TAG_CLASS = { agrees: 'is-backs', leans_against: 'is-against' };

// A pick's rows as sent; null unless the card is v2 and every row adds up.
function recsPricedEvidence(block, item) {
  if (block?.evidence?.version !== 'pick-evidence.v2') return null;
  const own = item?.evidence;
  if (!own || !Array.isArray(own.groups) || !own.groups.length) return null;
  const sound = own.groups.every(row => Number.isInteger(row?.won) && Number.isInteger(row.of) && row.of > 0
    && row.won >= 0 && row.won <= row.of && Array.isArray(row.matches) && row.matches.length === row.of
    && typeof row.expected === 'number' && Number.isFinite(row.expected));
  if (!sound) return null;
  return {
    verdict: String(own.verdict ?? ''),
    detail: typeof own.detail === 'string' ? own.detail : '',
    since: typeof own.since === 'string' ? own.since : null,
    rows: own.groups,
  };
}

// A v2 card's pick with nothing to show yet.
function recsPricedWaiting(block, item) {
  return block?.evidence?.version === 'pick-evidence.v2' && !recsPricedEvidence(block, item);
}

function recsPricedName(row, league) {
  return row.team ? `${row.team}'s past matches` : `Similar ${league ? `${league} ` : 'league '}matches`;
}

// "60–68%", or one figure when both ends round the same.
function recsPricedRange(from, to) {
  const a = chancePercent(from);
  const b = chancePercent(to);
  return a === b ? a : `${a.slice(0, -1)}–${b}`;
}

// One sentence from the rows' tags; a tag not known gives the backend's own sentence.
function pricedVerdict(rows, league, fallback) {
  if (rows.some(row => !Object.prototype.hasOwnProperty.call(PRICED_TAGS, row.state))) return fallback;
  const back = rows.filter(row => row.state === 'agrees');
  const against = rows.filter(row => row.state === 'leans_against');
  if (back.length === rows.length) return 'Past matches back this bet.';
  if (against.length === rows.length) return 'Past matches went against this bet.';
  if (!back.length && !against.length) return 'Past matches went about as the price said.';
  if (back.length === 1 && !against.length) return `${recsPricedName(back[0], league)} back this bet.`;
  if (against.length === 1 && !back.length) return `${recsPricedName(against[0], league)} went against this bet.`;
  if (back.length > against.length) return 'Most past matches back this bet.';
  if (against.length > back.length) return 'Most past matches went against this bet.';
  return 'Past matches point both ways.';
}

// The tag a row earns when its matches beat the price, or fell short of it, by more than luck; nothing in between.
function recsPricedTag(state) {
  return Object.hasOwn(PRICED_TAG_CLASS, state)
    ? `<span class="recs-ev-tag ${PRICED_TAG_CLASS[state]}">${PRICED_TAGS[state]}</span>` : '';
}

function recsPricedRow(index, row, league) {
  const tag = PRICED_TAGS[row.state];
  const mark = Math.min(100, Math.max(0, 100 * row.expected / row.of)).toFixed(1);
  return `
          <button type="button" class="recs-past-row" data-recs-evidence="${index}:${esc(row.key)}" aria-haspopup="dialog" aria-label="${esc(`${recsPricedName(row, league)}: came in ${row.won} of ${row.of}, the price said ${row.expected.toFixed(1)}.${tag ? ` ${tag}.` : ''} See the matches`)}">
            <span class="recs-past-top"><span>${esc(row.team || league || 'League')}</span><span class="recs-past-count"><b>${row.won}</b> of ${row.of} ${ICONS.chevron}</span></span>
            <span class="recs-past-bar" aria-hidden="true"><i style="width:${(100 * row.won / row.of).toFixed(1)}%"></i><span class="recs-ev-mark" style="left:${mark}%"></span></span>
            ${recsPricedTag(row.state)}
          </button>`;
}

// One sentence on the past matches, which opens their bars (D183). The detail line joins them on a pick without a reason.
function renderPricedNote(block, item, index, leagueName, open) {
  const evidence = recsPricedEvidence(block, item);
  if (!evidence) {
    const corners = item.market === 'corners' ? ' Corners prices go back only to 9 Oct.' : '';
    return `<p class="recs-waiting">Not enough past matches priced like this yet.${corners}</p>`;
  }
  const league = block.evidence.competition ? leagueName(block.evidence.competition) : '';
  return `<details class="recs-past" data-recs-past="${index}"${open ? ' open' : ''}>
        <summary><span>${esc(pricedVerdict(evidence.rows, league, plainVerdict(evidence.verdict)))}</span>${ICONS.chevron}</summary>
        <div class="recs-past-in">
          ${evidence.detail && !item.reason ? `<p class="recs-past-detail">${esc(evidence.detail)}</p>` : ''}
          <p class="recs-past-key"><span><i class="recs-key-bar"></i>came in</span><span><i class="recs-key-mark"></i>what the price said</span></p>${evidence.rows.map(row => recsPricedRow(index, row, league)).join('')}
        </div>
      </details>`;
}

// Why a pick is there (D181's `reason`): the Parlays tab's heading (plyReason), worked out from the bet and the
// figures together, then one whole sentence. Null without a reason, or with one that lacks its figures.
function recsReason(item, match) {
  const r = item.reason;
  const title = r && plyReason({ ...item, home: match.home, away: match.away })?.title;
  if (!title) return null;
  const team = r.team === 'home' ? match.home : match.away;
  const matches = n => pluralise(n, 'match', 'matches');
  const usual = () => (Math.round(r.usual_goals) === r.goals ? r.usual_goals.toFixed(1) : Math.round(r.usual_goals));
  const lines = {
    strict_referee: () => (Number.isFinite(r.average) && Number.isFinite(r.league_average)
      ? `This referee shows ${r.average.toFixed(1)} cards a match. The league average is ${r.league_average.toFixed(1)}.` : ''),
    form: () => (title.startsWith('Winning run') ? `${team} have won their last ${matches(r.win_streak)}.`
      : `${team} took ${r.points.toFixed(1)} points a match over ${matches(r.matches)}. The usual is ${r.usual_points.toFixed(1)}.`),
    finishing: () => `${team} scored ${pluralise(r.goals, 'goal')} in ${matches(r.matches)}. Shots like theirs usually bring about ${usual()}.`,
    keeping: () => `${team} let in ${pluralise(r.goals, 'goal')} in ${matches(r.matches)}. Shots like those usually bring about ${usual()}.`,
    scoreless: () => `${team} have gone ${matches(r.matches_without_goal)} without a goal.`,
    rest: () => `${team} played ${pluralise(r.days, 'day')} before this match.`,
    nothing_to_play_for: () => `${team} are ${plyNth(r.place)} of ${r.teams}, late in the season.`,
    price: () => 'There is no run or trend behind this one.',
  };
  const line = Object.hasOwn(lines, r.kind) ? lines[r.kind]() : '';
  return line ? { title, line } : null;
}

// One of Spix's picks on a Priced like this read (D183, the owner's approved mockup): short until its past matches open.
function renderRecsShortCard(f, item, index, view) {
  const block = f.recommendations;
  const reason = recsReason(item, f);
  const added = (view.added || (() => false))(item);
  return `
    <article class="recs-card is-short">
      <div class="recs-short-top">
        <h3 class="recs-short-pick">${esc(item.label)}</h3>
        <p class="recs-short-chance">${esc(recsChance(item))}</p>
      </div>
      ${reason ? `<div class="recs-reason"><h4>${esc(reason.title)}</h4><p>${esc(reason.line)}</p></div>` : ''}
      ${renderPricedNote(block, item, index, view.leagueName || (code => code), view.past?.[index])}
      <div class="recs-card-foot"><span class="recs-fig">${recsPrice(item.typical_price)}</span>${recsAddButton(`ml:${index}`, item, added, 'Add to slip')}</div>
    </article>`;
}

// The verdict and detail, then the rows; a pick without evidence keeps its "why" line.
function renderRecsPickNote(block, item, index, leagueName = code => code) {
  const evidence = recsPickEvidence(block, item);
  if (!evidence) return item.why ? `<p class="recs-why">${esc(item.why)}</p>` : '<p class="recs-why"></p>';
  const league = block.evidence.competition ? leagueName(block.evidence.competition) : '';
  return `<div class="recs-evidence-note">
        <p class="recs-verdict">${esc(plainVerdict(evidence.verdict))}</p>
        ${evidence.detail ? `<p class="recs-detail">${esc(evidence.detail)}</p>` : ''}
      </div>
      <div class="recs-ev">
        <p class="recs-ev-head"><span class="recs-ev-cap">Past matches at similar odds</span><span class="recs-ev-cap">Won</span></p>${evidence.rows.map(row => recsEvidenceRow(index, row, league)).join('')}
      </div>`;
}

// Where a pick's Priced like this matches start: its own `since`, else the card's. Corners prices go back only to
// 9 Oct 2026, so a corners pick starts no earlier. "since August 2024", "since 9 Oct 2026"; '' without a date.
const PRICED_CORNERS_START = '2026-10-09';
function pricedSinceText(block, item) {
  const valid = value => typeof value === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(value) ? value : null;
  let since = valid(item?.evidence?.since) || valid(block?.evidence?.since);
  if (!since) return '';
  if (item?.market === 'corners' && since < PRICED_CORNERS_START) since = PRICED_CORNERS_START;
  const date = new Date(`${since}T12:00:00Z`);
  return `since ${(since.endsWith('-01') ? EVIDENCE_SINCE : EVIDENCE_DATE).format(date)}`;
}

// The Priced like this sheet: the row's matches with each one's chance, added up at the foot.
function renderPricedSheet(block, item, row, leagueName) {
  const { team, matches } = row;
  const competition = block.evidence.competition;
  const league = competition ? leagueName(competition) : '';
  const since = pricedSinceText(block, item);
  const said = row.expected.toFixed(1);
  const whose = team ? `${team}'s league matches` : `${league || 'League'} matches`;
  const range = Number.isFinite(row.chance_from) && Number.isFinite(row.chance_to)
    ? ` In these matches it was priced at ${recsPricedRange(row.chance_from, row.chance_to)}.` : '';
  const about = `${whose}${since ? ` ${since}` : ''} where this bet was priced closest to this match's chance of ${chancePercent(item.chance)}.${range}`;
  const judged = row.state === 'agrees' ? `That is more than the price said, by more than luck explains for ${row.of} matches.`
    : row.state === 'leans_against' ? `That is fewer than the price said, by more than luck explains for ${row.of} matches.`
    : row.state === 'in_line' ? 'That is about what the price said.' : '';
  const scored = ['moneyline', 'spreads', 'btts'].includes(item.market);
  const valueHead = item.market === 'goals' ? 'Goals' : item.market === 'corners' ? 'Corners' : scored ? 'Score' : '';
  const value = m => {
    if (item.market === 'goals') return String(m.home_goals + m.away_goals);
    if (item.market === 'corners') return m.corners == null ? '–' : String(m.corners);
    if (!team) return `${m.home_goals}–${m.away_goals}`;
    const [own, other] = m.venue === 'H' ? [m.home_goals, m.away_goals] : [m.away_goals, m.home_goals];
    return `${own > other ? 'W' : own === other ? 'D' : 'L'} ${own}–${other}`;
  };
  let total = 0;
  const rows = matches.map(m => {
    const chance = Number(m.chance);
    if (Number.isFinite(chance)) total += chance;
    const day = /^\d{4}-\d{2}-\d{2}$/.test(String(m.date)) ? EVIDENCE_DATE.format(new Date(`${m.date}T12:00:00Z`)) : String(m.date ?? '');
    const season = m.competition && m.competition !== competition ? `${m.season} · ${leagueName(m.competition)}` : m.season;
    const label = !team ? `${m.home} v ${m.away}` : m.venue === 'H' ? `v ${m.away}` : `at ${m.home}`;
    const won = m.won === true;
    return `
          <tr>
            <td class="recs-sheet-date">${esc(day)}<br><span class="recs-sheet-season">${esc(season)}</span></td>
            <td>${esc(label)}<span class="recs-sheet-when">${esc(day)} · ${esc(season)}</span></td>
            <td class="r">${Number.isFinite(chance) ? chancePercent(chance) : '–'}</td>
            ${valueHead ? `<td class="r">${esc(value(m))}</td>` : ''}
            <td class="${won ? 'yes' : 'no'}"><span class="recs-sheet-yn">${won ? `${ICONS.check}Yes` : 'No'}</span></td>
          </tr>`;
  }).join('');
  return `
    <div class="recs-sheet-top">
      <div><p class="recs-sheet-label">Evidence for ${esc(item.label)}</p><h2 class="recs-sheet-title" id="recsSheetTitle">${esc(`${recsPricedName(row, league)} at this price`)}</h2></div>
      <button type="button" class="recs-sheet-close" data-recs-sheet-close aria-label="Close">${ICONS.close}</button>
    </div>
    <p>${esc(about)}</p>
    <p class="recs-sheet-tally">This bet came in <b>${row.won} ${row.won === 1 ? 'time' : 'times'} out of ${row.of}</b>${row.means ? `: ${esc(row.means)}.` : '.'} The price said about ${said}.</p>
    ${judged ? `<p>${esc(judged)}</p>` : ''}
    <div class="recs-sheet-table"><table>
      <thead><tr><th class="recs-sheet-date">Date</th><th>Match</th><th class="r">Chance</th>${valueHead ? `<th class="r">${valueHead}</th>` : ''}<th><span class="recs-sheet-ask">${esc(String(item.label || '').replace(/ (corners|goals)$/, ''))}?</span><span class="recs-sheet-ask-short">Came in?</span></th></tr></thead>
      <tbody>${rows}</tbody>
      <tfoot><tr><td class="recs-sheet-date"></td><td>${row.of} matches</td><td class="r">said ${total.toFixed(1)}</td>${valueHead ? '<td></td>' : ''}<td>${row.won} came in</td></tr></tfoot>
    </table></div>
    ${team && scored ? `<p>Scores are from ${esc(team)}'s side: W 2–1 means ${esc(team)} won 2–1.</p>` : ''}`;
}

// The sheet behind one row ("<pick index>:<group key>"): those matches, from the group's side. '' when not there.
function renderEvidenceSheet(f, ref, options = {}) {
  const block = f?.recommendations;
  const [index, key] = String(ref ?? '').split(':');
  const item = /^\d+$/.test(index) ? block?.most_likely?.[Number(index)] : null;
  if (item && block?.evidence?.version === 'pick-evidence.v2') {
    const priced = recsPricedEvidence(block, item)?.rows.find(r => r.key === key);
    return priced ? renderPricedSheet(block, item, priced, options.leagueName || (code => code)) : '';
  }
  const row = item ? recsPickEvidence(block, item)?.rows.find(r => r.key === key) : null;
  if (!row) return '';
  const leagueName = options.leagueName || (code => code);
  const shared = block.evidence;
  const { team, matches } = row.group;
  const tonight = shared.tonight || {};
  const since = /^\d{4}-\d{2}-\d{2}$/.test(String(shared.since)) ? ` since ${EVIDENCE_SINCE.format(new Date(`${shared.since}T12:00:00Z`))}` : '';
  const title = `${recsEvidenceName(row, shared.competition ? leagueName(shared.competition) : '')} at similar odds`;
  const about = team
    ? `League matches${since}. ${team}'s win odds in these matches ran from ${recsPrice(row.group.price_from)} to ${recsPrice(row.group.price_to)}. Before this match they were ${recsPrice(tonight[row.key])}.`
    : `${leagueName(shared.competition)}${since}: the matches whose home and away odds were closest to this match's ${recsPrice(tonight.home)} and ${recsPrice(tonight.away)}.`;
  const total = item.market === 'goals' ? m => m.home_goals + m.away_goals : item.market === 'corners' ? m => m.corners : null;
  const valueHead = item.market === 'goals' ? 'Goals' : item.market === 'corners' ? 'Corners' : 'Score';
  const score = m => {
    if (!team) return `${m.home_goals}–${m.away_goals}`;
    const [own, other] = m.venue === 'H' ? [m.home_goals, m.away_goals] : [m.away_goals, m.home_goals];
    return `${own > other ? 'W' : own === other ? 'D' : 'L'} ${own}–${other}`;
  };
  const rows = matches.map((m, i) => {
    const day = /^\d{4}-\d{2}-\d{2}$/.test(String(m.date)) ? EVIDENCE_DATE.format(new Date(`${m.date}T12:00:00Z`)) : String(m.date ?? '');
    const season = m.competition && m.competition !== shared.competition ? `${m.season} · ${leagueName(m.competition)}` : m.season;
    const label = !team ? `${m.home} v ${m.away}` : m.venue === 'H' ? `v ${m.away}` : `at ${m.home}`;
    const price = !team ? `${recsPrice(m.home_price)} / ${recsPrice(m.away_price)}` : recsPrice(m.venue === 'H' ? m.home_price : m.away_price);
    const won = row.results[i] === true;
    return `
          <tr>
            <td class="recs-sheet-date">${esc(day)}<br><span class="recs-sheet-season">${esc(season)}</span></td>
            <td>${esc(label)}<span class="recs-sheet-when">${esc(day)} · ${esc(season)}</span></td>
            <td class="r">${esc(price)}</td>
            <td class="r">${esc(total ? String(total(m)) : score(m))}</td>
            <td class="${won ? 'yes' : 'no'}"><span class="recs-sheet-yn">${won ? `${ICONS.check}Yes` : 'No'}</span></td>
          </tr>`;
  }).join('');
  return `
    <div class="recs-sheet-top">
      <div><p class="recs-sheet-label">Evidence for ${esc(item.label)}</p><h2 class="recs-sheet-title" id="recsSheetTitle">${esc(title)}</h2></div>
      <button type="button" class="recs-sheet-close" data-recs-sheet-close aria-label="Close">${ICONS.close}</button>
    </div>
    <p>${esc(about)}</p>
    <p class="recs-sheet-tally">This bet won <b>${row.won} ${row.won === 1 ? 'time' : 'times'} out of ${row.of}</b>${row.means ? `: ${esc(row.means)}.` : '.'}</p>
    <div class="recs-sheet-table"><table>
      <thead><tr><th class="recs-sheet-date">Date</th><th>Match</th><th class="r">${team ? 'Win odds' : 'Home / away'}</th><th class="r">${valueHead}</th><th><span class="recs-sheet-ask">${esc(String(item.label || '').replace(/ (corners|goals)$/, ''))}?</span><span class="recs-sheet-ask-short">Won?</span></th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>
    ${team && !total ? `<p>Scores are from ${esc(team)}'s side: W 2–1 means ${esc(team)} won 2–1.</p>` : ''}`;
}

// ----- Sample match (D84): a link-only preview of the pick evidence while no club matches are on -----
// ?preview=evidence puts a saved real card (Brighton v Brentford, 8 Nov, built by the production pick-evidence code)
// on today's board for the browser session, labelled as a preview; ?preview=priced shows the same match as Priced like
// this draws it (D160); ?preview=markets shows the wider list of markets on Everton v Chelsea, 17 Oct (D161);
// ?preview=off ends it. Nothing is written anywhere.
const PREVIEW_CARDS = {
  evidence: '/static/preview/pick-evidence-card.json',
  priced: '/static/preview/pick-evidence-priced-card.json',
  markets: '/static/preview/new-markets-card.json',
};
const PREVIEW_NOTES = {
  evidence: { played: '8 Nov', shows: 'the pick evidence' },
  priced: { played: '8 Nov', shows: 'the pick evidence' },
  markets: { played: '17 Oct', shows: 'the wider list of markets' },
};
function previewMode(search, stored) {
  const asked = new URLSearchParams(search || '').get('preview');
  if (asked === 'off') return null;
  if (Object.prototype.hasOwnProperty.call(PREVIEW_CARDS, asked)) return asked;
  return Object.prototype.hasOwnProperty.call(PREVIEW_CARDS, stored) ? stored : null;
}

// The saved card moved to three hours from now, on the next half hour, so it shows as an upcoming match today.
function previewMatchCard(card, now) {
  if (!card?.fixture || typeof card.fixture !== 'object') return null;
  const kickoff = new Date(now.getTime() + 3 * 3600 * 1000);
  const halfHours = Math.ceil(kickoff.getTime() / 1800000);
  const start = new Date(halfHours * 1800000).toISOString().replace('.000Z', 'Z');
  return { ...card, preview: true, fixture: { ...card.fixture, kickoff: start } };
}

// The board's line above the sample (plain text; the board escapes its notices).
function previewBoardNotice(f, mode = 'evidence') {
  const about = PREVIEW_NOTES[mode] || PREVIEW_NOTES.evidence;
  return `Preview: ${f.home} v ${f.away}, played on ${about.played}, is shown as a sample match so ${about.shows} can be seen. It is not a real fixture today.`;
}

function renderPreviewNote(f, mode = 'evidence') {
  const about = PREVIEW_NOTES[mode] || PREVIEW_NOTES.evidence;
  return `<p class="preview-note"><b>Preview.</b> ${esc(f.home)} v ${esc(f.away)} was played on ${about.played}. It is shown here as a sample match so ${about.shows} can be seen while no club matches are on. It is not a real fixture today.</p>`;
}

// Why a priced match's list is empty (D162, the block's most_likely_gap): the match page's words, then the card's.
const RECS_GAPS = {
  not_domestic: ["There are no Spix's picks in the European cups. Each one is checked against past matches at a similar price, and Spix only has those for the domestic leagues. You can still explore every market below.",
    "No Spix's picks in the European cups. You can still explore every market."],
  no_priced_rows: ["No Spix's picks on this match. None of the likely bets has enough past matches at a similar price to check it against. You can still explore every market below.",
    'No pick here: too few past matches at a similar price. You can still explore every market.'],
  no_candidate: ["No Spix's picks on this match. None of the likely bets has odds Spix would pick. You can still explore every market below.",
    'No pick here: none of the likely bets has odds Spix would pick. You can still explore every market.'],
  unavailable: ["Spix can't check its picks right now, so none are shown. Please look again later. You can still explore every market below.",
    "Spix can't check its picks right now. Please look again later."],
};
function recsGap(block) {
  return !block?.most_likely?.length && Object.hasOwn(RECS_GAPS, block?.most_likely_gap) ? RECS_GAPS[block.most_likely_gap] : null;
}

// Spix's picks and Value: the top of the match page (the data calls the first list most_likely, D163).
function renderRecommendations(f, view = {}) {
  const block = f.recommendations;
  if (!block) return '';
  const added = view.added || (() => false);
  const priced = recsPriced(block);
  const clock = priced ? recsClock(block.prices_as_of) : '';
  const short = block.evidence?.version === 'pick-evidence.v2';
  const cards = (block.most_likely || []).map((o, i) => {
    if (short) return renderRecsShortCard(f, o, i, view);
    const info = recsChanceInfo(o.chance, `recsInfo-ml-${i}`);
    return `
    <article class="recs-card">
      <span class="recs-label">${esc(recsMarketName(o.market))}</span>
      <h3 class="recs-pick">${esc(o.label)}</h3>
      <p class="recs-chance"><span class="recs-words">${esc(recsChance(o))}</span>${info.button}</p>
      ${info.text}
      ${renderRecsPickNote(block, o, i, view.leagueName)}
      <div class="recs-card-foot"><span class="recs-fig">${recsPrice(o.typical_price)}</span>${recsAddButton(`ml:${i}`, o, added(o))}</div>
    </article>`;
  }).join('');
  const gap = recsGap(block);
  const mostLikely = `
    <section class="recs-section" aria-labelledby="recsMostLikely">
      <div class="recs-head">
        <h2 class="recs-title" id="recsMostLikely">Spix's picks</h2>
        ${clock ? `<span class="recs-asof">Prices as of ${clock}</span>` : ''}
      </div>
      ${priced && gap ? `<p class="recs-note recs-gap">${esc(gap[0])}</p>` : priced
        ? `<div class="recs-strip${short ? ' is-short' : ''}">${cards}</div>`
        : '<p class="recs-note">The bookmakers haven\'t priced this match yet, so there are no suggestions. They usually appear a day or two before kick-off.</p>'}
    </section>`;
  if (!priced) return mostLikely;
  const values = (block.value || []).map((item, i) => {
    const leg = recsValueLeg(item, block);
    const info = leg.chance != null ? recsChanceInfo(leg.chance, `recsInfo-value-${i}`) : { button: '', text: '' };
    return `
      <article class="recs-value-card">
        <div class="recs-value-main">
          <span class="recs-label">${esc(recsMarketName(leg.market))}</span>
          <h3 class="recs-pick">${esc(leg.label)}</h3>
          ${leg.chance != null ? `<p class="recs-value-chance">${esc(recsChance(leg))}${info.button}</p>${info.text}` : ''}
          ${leg.whole ? `<p class="recs-value-chance">Exactly ${esc(leg.line)}${esc(RECS_UNITS[leg.market])}: you get your stake back.</p>` : ''}
        </div>
        ${leg.worth != null ? `<div class="recs-value-worth"><span>Worth it at</span><span class="recs-fig">${recsPrice(leg.worth)} or better</span></div>` : ''}
        ${recsAddButton(`value:${i}`, leg, added(leg))}
      </article>`;
  }).join('');
  return `${mostLikely}
    <section class="recs-section" aria-labelledby="recsValue">
      <h2 class="recs-title recs-head" id="recsValue">Value</h2>
      ${values || '<p class="recs-note">No value picks on this match today. The prices are about right.</p>'}
    </section>`;
}

// A wide read's open family and market (D161): the family asked for, else the open market's, else the first; in it,
// the open market, else the one last open in that family, else its first. Null when no family has a market.
function recsWideOpen(block, home, away, view = {}) {
  const families = recsFamilies(block, home, away);
  if (!families.length) return null;
  const has = (family, key) => family.markets.some(m => m.key === key);
  const family = families.find(x => x.id === view.fam) || families.find(x => has(x, view.open)) || families[0];
  const key = [view.open, view.famOpen?.[family.id]].find(k => has(family, k)) || family.markets[0].key;
  return { families, family, market: (block.markets || []).find(m => m.market === key) };
}

// Explore the match on a wide read (D161, option A): families, then the family's markets, then the market.
function renderWideExplorer(f, view = {}) {
  const block = f.recommendations;
  const opened = recsWideOpen(block, f.home, f.away, view);
  if (!opened) return '';
  const { families, family, market: open } = opened;
  const added = view.added || (() => false);
  const pills = families.map(x => `<button type="button" class="recs-fam${x === family ? ' is-on' : ''}" data-recs-fam="${esc(x.id)}" aria-pressed="${x === family}">${esc(x.name)}</button>`).join('');
  const tray = family.markets.length > 1
    ? `<div class="recs-mkts" role="group" aria-label="Markets">${family.markets.map(m => `<button type="button" class="recs-mkt${m.key === open.market ? ' is-on' : ''}" data-recs-tab="${esc(m.key)}" aria-pressed="${m.key === open.market}">${esc(m.choice)}</button>`).join('')}</div>`
    : '';
  const listed = recsMostLikelyOption(block, open);
  let body;
  if (!open.options?.length) {
    body = '<p class="recs-note recs-summary"><b>Nothing stands out here.</b> No bookmaker prices this market yet.</p>';
  } else {
    const pairs = RECS_TILE_MARKETS.has(open.market) ? [] : recsStepperPairs(open);
    let shown = open.options;
    let stepper = '';
    let note = recsExplainNote(open.market, null, f.home, f.away);
    if (pairs.length) {
      const index = recsLineIndex(open, view.line?.[open.market], listed);
      shown = pairs[index]?.options || [];
      if (RECS_HANDICAPS.has(open.market)) note = recsExplainNote(open.market, shown.find(o => o.side === 'home') || null, f.home, f.away);
      stepper = `
        <div class="recs-stepper">
          <button type="button" class="recs-step" data-recs-step="-1" aria-label="Lower line"${index <= 0 ? ' disabled' : ''}>−</button>
          <div class="recs-line" aria-live="polite"><span class="recs-line-text">${esc(pairs[index]?.text || '')}</span><span class="recs-line-pos">Line ${index + 1} of ${pairs.length}</span></div>
          <button type="button" class="recs-step" data-recs-step="1" aria-label="Higher line"${index >= pairs.length - 1 ? ' disabled' : ''}>+</button>
        </div>`;
    }
    const tiles = shown.map(o => {
      const mark = recsMark(open, o, listed);
      const width = Math.min(99, Math.max(1, Math.round(Number(o.chance) * 100)));
      return `
        <div class="recs-tile${mark ? ' is-pick' : ''}">
          ${mark ? `<span class="recs-pickmark">${mark}</span>` : ''}
          <span class="recs-option-label">${esc(o.label)}</span>
          <span class="recs-fig">${recsPrice(o.typical_price)}</span>
          <span class="recs-option-chance">${esc(recsChance(o))}</span>
          <span class="recs-bar" aria-hidden="true"><i style="width: ${width}%"></i></span>
          ${recsAddButton(`opt:${open.market}:${open.options.indexOf(o)}`, o, added(o))}
        </div>`;
    }).join('');
    body = `<p class="recs-note recs-summary">${esc(recsSummary(open, listed))}</p>
      ${note ? `<p class="recs-explain">${esc(note)}</p>` : ''}
      <div class="recs-swipe" data-recs-swipe>${stepper}<div class="recs-grid${shown.length > 2 ? ' recs-rows' : ''}">${tiles}</div></div>`;
  }
  return `
    <section class="recs-section recs-explore recs-wide" aria-labelledby="recsExplore">
      <h2 class="recs-title" id="recsExplore">Explore the match</h2>
      <div class="recs-fams" role="group" aria-label="Kinds of bet">${pills}</div>
      ${tray}
      <div class="recs-market">
        <h3 class="recs-h">${esc(recsMarketHeading(open.market, f.home, f.away))}</h3>
        ${body}
      </div>
    </section>`;
}

// "Explore the match": every market, the listed bet or the likelier side marked, Add on any option.
function renderMarketExplorer(f, view = {}) {
  const block = f.recommendations;
  if (block?.options_list === 'wide.v1') return renderWideExplorer(f, view);
  const markets = block?.markets || [];
  const open = markets.find(m => m.market === view.open) || markets[0];
  if (!open) return '';
  const added = view.added || (() => false);
  const listed = recsMostLikelyOption(block, open);
  const tabs = markets.map(m => `<button type="button" class="recs-tab${m === open ? ' is-on' : ''}" data-recs-tab="${esc(m.market)}" aria-pressed="${m === open}">${esc(recsMarketName(m.market))}</button>`).join('');
  let body;
  if (!open.options?.length) {
    body = '<p class="recs-note"><b>Nothing stands out here.</b> No bookmaker prices this market yet.</p>';
  } else {
    let shown = open.options;
    let stepper = '';
    if (!RECS_TILE_MARKETS.has(open.market)) {
      const pairs = recsStepperPairs(open);
      const index = recsLineIndex(open, view.line?.[open.market], listed);
      shown = pairs[index]?.options || [];
      stepper = `
        <div class="recs-stepper">
          <button type="button" class="recs-step" data-recs-step="-1" aria-label="Lower line"${index <= 0 ? ' disabled' : ''}>−</button>
          <div class="recs-line" aria-live="polite"><span class="recs-line-text">${esc(pairs[index]?.text || '')}</span><span class="recs-line-pos">Line ${index + 1} of ${pairs.length}</span></div>
          <button type="button" class="recs-step" data-recs-step="1" aria-label="Higher line"${index >= pairs.length - 1 ? ' disabled' : ''}>+</button>
        </div>`;
    }
    const tiles = shown.map(o => {
      const mark = recsMark(open, o, listed);
      return `
        <div class="recs-tile${mark ? ' is-pick' : ''}">
          ${mark ? `<span class="recs-pickmark">${mark}</span>` : ''}
          <span class="recs-option-label">${esc(o.label)}</span>
          <span class="recs-fig">${recsPrice(o.typical_price)}</span>
          <span class="recs-option-chance">${esc(recsChance(o))}</span>
          ${recsAddButton(`opt:${open.market}:${open.options.indexOf(o)}`, o, added(o))}
        </div>`;
    }).join('');
    body = `<p class="recs-note recs-summary">${esc(recsSummary(open, listed))}</p><div class="recs-swipe" data-recs-swipe>${stepper}<div class="recs-grid">${tiles}</div></div>`;
  }
  return `
    <section class="recs-section recs-explore" aria-labelledby="recsExplore">
      <h2 class="recs-title" id="recsExplore">Explore the match</h2>
      <div class="recs-tabs" role="group" aria-label="Markets">${tabs}</div>
      <div class="recs-market">${body}</div>
    </section>`;
}

// ----- Your bet: chances of legs together -----
const GRID_MARKETS = new Set(['moneyline', 'goals', 'btts', 'spreads']);

// Does a goal-market leg land at this score? A push (a whole line hit exactly) does not land.
function legLands(leg, home, away) {
  const { side, line } = leg;
  if (leg.market === 'moneyline') return side === 'home' ? home > away : side === 'away' ? away > home : home === away;
  if (leg.market === 'goals') return side === 'over' ? home + away > line : home + away < line;
  if (leg.market === 'btts') return side === 'yes' ? home > 0 && away > 0 : !(home > 0 && away > 0);
  if (leg.market === 'spreads') return side === 'home' ? home + line > away : away + line > home;
  return false;
}

// The chance every leg lands, from the score grid: independent Poisson goals for each
// team, 0-12, renormalised (as market_goal_model.score_probabilities). Null when a leg
// is outside the grid's markets or there is no grid.
function jointChance(legs, grid) {
  if (!grid || !Number.isFinite(grid.home) || !Number.isFinite(grid.away)) return null;
  if (!legs.length || legs.some(leg => !GRID_MARKETS.has(leg.market) || !leg.side)) return null;
  const poisson = (rate, goals) => {
    let value = Math.exp(-rate);
    for (let i = 1; i <= goals; i++) value *= rate / i;
    return value;
  };
  let total = 0, landed = 0;
  for (let home = 0; home <= 12; home++) {
    for (let away = 0; away <= 12; away++) {
      const weight = poisson(grid.home, home) * poisson(grid.away, away);
      total += weight;
      if (legs.every(leg => legLands(leg, home, away))) landed += weight;
    }
  }
  return landed / total;
}

// Why a match's legs can't go together, or null when they can.
function slipRefusal(legs, grid) {
  const corners = legs.filter(leg => leg.market === 'corners');
  const goals = legs.filter(leg => leg.market !== 'corners');
  if (corners.length && goals.length) return "Corners and goals from one match can't be combined yet.";
  if (goals.length < 2) return null;
  if (!grid) return 'Combining bets from one match needs prices for both teams.';
  const chance = jointChance(goals, grid);
  if (chance === null) return "Bets from one match can't be combined here yet.";
  if (chance < 1e-6) return legs.length === 2 ? "These two can't both win." : "These can't all win together.";
  return null;
}

// The chance the whole slip lands: one match's legs through its grid, matches multiplied.
// Null when any leg's chance is unknown.
function slipChance(slipLegs) {
  if (!slipLegs.length) return null;
  const matches = new Map();
  slipLegs.forEach(l => {
    const id = String(l.fixtureId || l.fixture);
    matches.set(id, [...(matches.get(id) || []), l]);
  });
  let chance = 1;
  for (const group of matches.values()) {
    const part = group.length === 1
      ? group[0].leg?.chance
      : jointChance(group.map(l => l.leg), group.find(l => l.grid)?.grid);
    if (part == null || !Number.isFinite(Number(part))) return null;
    chance *= Number(part);
  }
  return chance;
}

// Board links (D130): a team name or the referee opens its Research Area profile when the board's data names one
// (a team's Research Area id, a referee's key); otherwise the name stays plain text.
function boardTeamRoute(id) {
  return /^[1-9]\d*$/.test(String(id ?? '')) ? `teams/${id}` : null;
}
function boardRefereeRoute(referee) {
  return referee?.name && referee.key ? `referees/${encodeURIComponent(referee.key)}` : null;
}
function boardTeamName(name, id) {
  const route = boardTeamRoute(id);
  return route ? boardProfileLink(esc(name), route, name) : `<span>${esc(name)}</span>`;
}
function boardProfileLink(html, route, name) {
  return route
    ? `<a class="board-profile-link" href="/app#research/${route}" data-research-route="${route}" aria-label="${esc(name)}: Research Area profile">${html}</a>`
    : html;
}

// The referee line (D123): a whistle, the referee or TBD, then the match's value picks. Only the name gives way when
// the line runs short.
const RECS_WHISTLE = '<svg class="recs-ref-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="9" cy="14" r="5"/><path d="M12.5 10.5 21 7v4l-6 2.2"/><path d="M6 6.5 4.5 5M9 5.5V3.5M12 6.5l1.5-1.5"/></svg>';
function recsRefereeLine(referee, values) {
  const name = referee?.name
    ? boardProfileLink(`<span class="recs-ref-name">${esc(referee.name)}</span>`, boardRefereeRoute(referee), referee.name)
    : '<span class="recs-ref-tbd">TBD</span>';
  const value = values ? `<span class="recs-ref-v">· ${pluralise(values, 'value pick')}</span>` : '';
  return `<span class="recs-ref">${RECS_WHISTLE}<span class="sr-only">Referee </span>${name}${value}</span>`;
}

// D165: how many matches each league still has to come on the day, counted as its section heading counts them
// (called-off matches are listed there too; started ones are under Live).
function leagueDayCounts(rows, now = Date.now()) {
  const counts = {};
  rows.forEach(row => {
    const status = String(row.status || '').toUpperCase();
    const toCome = ['NS', 'TBD'].includes(status) && Date.parse(row.fixture?.kickoff) > now;
    if (!toCome && !['PST', 'CANC', 'AWD', 'WO'].includes(status)) return;
    counts[row.fixture.league] = (counts[row.fixture.league] || 0) + 1;
  });
  return counts;
}
// The leagues playing that day first, each part in Spix's usual order. No counts (null): the usual order.
function leagueDayOrder(ids, counts) {
  return { playing: ids.filter(id => counts?.[id]), rest: ids.filter(id => !counts?.[id]) };
}
// end league day

// The board card (D165): the match on top, then the first of Spix's picks and how much there is to see.
function renderRecsBoardCard(f, homeEmblem, awayEmblem, every = false) {
  const block = f.recommendations;
  const first = block?.most_likely?.[0];
  const time = `<span class="match-card-time">${esc(f.time)}</span>`;
  let bet;
  if (first) {
    // The odds tile (D125): the price on one line with its word, in the lime marker; no price, no tile.
    const choice = (item, more) => {
      const price = recsPrice(item.typical_price);
      const odds = price ? `<span class="recs-odds"><span class="recs-odds-l">Odds</span><span class="recs-fig">${price}</span></span>` : '';
      return `<div class="recs-board-choice${more}">
        <div class="recs-board-words">
          <p class="recs-board-pick">${esc(item.label)}</p>
          <p class="recs-board-chance">${esc(recsChance(item)).replace(/\d+%/, '<b>$&</b>')}</p>
        </div>
        ${odds}
      </div>`;
    };
    // On a quiet day (D170) the other picks are there too; style.css shows them once the card is wide.
    const rest = every ? block.most_likely.slice(1, 3) : [];
    bet = `<span class="recs-label">Spix's pick${rest.length ? '<span class="recs-board-more">s</span>' : ''}</span>
      ${choice(first, '')}${rest.map(item => choice(item, ' recs-board-more')).join('')}`;
  } else if (recsPriced(block)) {
    bet = `<span class="recs-label">Explore the match</span>
      <p class="recs-note">${esc(recsGap(block)?.[1] || 'Nothing stands out here. Every option can still be added.')}</p>`;
  } else {
    bet = `<span class="recs-label">Not priced yet</span>
      <p class="recs-note">Suggestions come once the bookmakers price this match.</p>`;
  }
  const values = block?.value?.length || 0;
  // The referee once the board's data carries the key (null: not named yet); until then the count of suggestions.
  const counts = f.referee !== undefined ? recsRefereeLine(f.referee, values)
    : recsPriced(block)
    ? [pluralise(recsSuggestionCount(block), 'suggestion'), values ? pluralise(values, 'value pick') : ''].filter(Boolean).join(' · ')
    : '';
  return `
    <div class="recs-board-match">
      <h3 class="recs-board-teams"><span class="recs-board-team">${homeEmblem}${boardTeamName(f.home, f.homeId)}</span><span class="sr-only"> versus </span><span class="recs-board-team">${awayEmblem}${boardTeamName(f.away, f.awayId)}</span></h3>
      ${time}
    </div>
    <div class="recs-board-bet">
      ${bet}
      <div class="recs-board-row">
        <span class="recs-board-count">${counts}</span>
        <button class="match-card-open" type="button" aria-label="View match: ${esc(f.home)} versus ${esc(f.away)}">View match <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M5 12h14m-6-6 6 6-6 6" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg></button>
      </div>
    </div>`;
}

// ----- Before kickoff (D71): a started match keeps the picks Spix had for it, with nothing to bet with. -----
const LIVE_STATUS_LABELS = {
  '1H': 'Live', '2H': 'Live', ET: 'Live', BT: 'Live', P: 'Live', INT: 'Live', LIVE: 'Live',
  HT: 'Half time', FT: 'Full time', AET: 'Full time', PEN: 'Full time',
  PST: 'Postponed', SUSP: 'Suspended', ABD: 'Abandoned', CANC: 'Cancelled', AWD: 'Match awarded', WO: 'Walkover',
  NS: 'Not started yet', TBD: 'Not started yet',
};

// A status the API could not give, or one we do not know, says only when the match kicked off.
function liveStatusLabel(status, time) {
  return LIVE_STATUS_LABELS[String(status?.short || '').toUpperCase()] || `Kicked off ${time}`;
}

// The entry, unless absent, of another version, without picks or switched off with ?recs=off. Labels and
// chances only: anything else an entry carries (a price) never reaches the card.
function beforeKickoffFor(entry, search, league) {
  if (!entry || entry.version !== 'before-kickoff.v1' || entry.fixture?.event_id == null) return null;
  if (new URLSearchParams(search || '').get('recs') === 'off') return null;
  const picks = (list, most) => (Array.isArray(list) ? list : [])
    .filter(item => item?.label && item.chance != null && Number.isFinite(Number(item.chance)))
    .slice(0, most)
    .map(item => ({ label: String(item.label), chance: Number(item.chance) }));
  const mostLikely = picks(entry.most_likely, 3);
  const value = picks(entry.value, 2);
  if (!mostLikely.length && !value.length) return null;
  return { id: String(entry.fixture.event_id), league: entry.fixture.league || league,
    readAt: entry.read_at || null, status: entry.status || null, most_likely: mostLikely, value };
}

// The list is on for a league when its board sends the key, even empty (D74); missing means the switch is off.
function beforeKickoffListOn(payload, search) {
  return Array.isArray(payload?.before_kickoff) && new URLSearchParams(search || '').get('recs') !== 'off';
}

function renderBeforeKickoffCard(f, homeEmblem, awayEmblem, leagueName) {
  const block = f.beforeKickoff;
  const row = item => `<li><span class="bk-pick">${esc(item.label)}</span><span class="bk-chance">${esc(chanceText(item.chance))}</span></li>`;
  const list = (title, items) => (items.length
    ? `<div class="bk-section"><span class="recs-label">${title}</span><ul class="bk-list">${items.map(row).join('')}</ul></div>` : '');
  const checked = block ? recsClock(block.readAt) : '';
  const body = block
    ? `${list("Spix's picks, before kickoff", block.most_likely)}${list('Value, before kickoff', block.value)}
    ${checked ? `<p class="bk-foot">Last checked at ${checked}, before kickoff.</p>` : ''}`
    : `<p class="bk-none">${esc(f.scheduleNote)}</p>`;
  return `
    <div class="bk-top"><span class="bk-time">${leagueName ? `${esc(leagueName)} · ` : ''}${esc(f.time)}</span><span class="bk-status">${esc(f.scheduleLabel)}</span></div>
    <h3 class="bk-teams">${homeEmblem}${boardTeamName(f.home, f.homeId)} <span class="bk-v">v</span> ${awayEmblem}${boardTeamName(f.away, f.awayId)}</h3>
    ${body}`;
}

// Started matches sit only under the Live tab (D73); every other view keeps the matches still to come.
function boardFixturesFor(fixtures, view) {
  return fixtures.filter(f => Boolean(f.afterKickoff) === (view === 'live'));
}

// How many cards fit side by side: 360px each with a 24px gap (style.css).
function boardColumns(width) {
  return Math.max(1, Math.floor((width + 24) / 384));
}

// The board's rows (D170), from each league's number of matches. Leagues keep their order and matches run left to
// right. A league that fits in what is left of a row sits there, so a short one may come before its turn; one longer
// than a row may start there and carry on below; a short one never splits. A row lists {group, from, count, at}.
function boardRows(sizes, cols) {
  const left = sizes.map((size, group) => ({ group, size })).filter(league => league.size > 0);
  const rows = [];
  let row = [], used = 0;
  const close = () => { if (row.length) rows.push(row); row = []; used = 0; };
  while (left.length) {
    const room = cols - used;
    const next = left[0].size <= room || left[0].size > cols ? 0 : left.findIndex(league => league.size <= room);
    if (next < 0) { close(); continue; }
    const [{ group, size }] = left.splice(next, 1);
    for (let from = 0; from < size;) {
      const count = Math.min(cols - used, size - from);
      row.push({ group, from, count, at: used });
      from += count; used += count;
      if (used === cols) close();
    }
  }
  close();
  return rows;
}

// The Live tab: matches in play first, then the finished ones, each in kickoff order. A match whose status
// is unknown counts as in play.
const FINISHED_CODES = new Set(['FT', 'AET', 'PEN', 'ABD']);
function liveBoardGroups(fixtures) {
  const byKickoff = (a, b) => String(a.kickoff).localeCompare(String(b.kickoff)) || String(a.id).localeCompare(String(b.id));
  const sorted = [...fixtures].sort(byKickoff);
  return { inPlay: sorted.filter(f => !FINISHED_CODES.has(f.liveShort)), finished: sorted.filter(f => FINISHED_CODES.has(f.liveShort)) };
}

// ----- Research Assistant (D93): answers about past numbers from the stats file (stats_answer.v1, D94) -----
const ASSISTANT_COMPETITIONS = {
  EPL: 'Premier League', LaLiga: 'La Liga', SerieA: 'Serie A', Bundesliga: 'Bundesliga', Ligue1: 'Ligue 1',
  UCL: 'Champions League', UEL: 'Europa League', UECL: 'Conference League', Championship: 'Championship',
  SuperLig: 'Süper Lig', Eredivisie: 'Eredivisie', PrimeiraLiga: 'Primeira Liga', all: 'all competitions',
};
const ASSISTANT_STATS = { xg: 'expected goals', fouls_drawn: 'fouls won' };
const ASSISTANT_EXAMPLES = [
  'How many corners do Brentford get away from home?', "How often do Brentford's away games go over 9.5 corners?",
  'How have Spurs been doing lately?', 'How many cards does Anthony Taylor give?', 'Which La Liga team wins the most corners?',
];
const ASSISTANT_TROUBLE = 'Spix could not read that question. Please try again.';

// How the question was read, in words: the call's parameters, never shown raw. A name picked from a "Which one?"
// card arrives as "#id"; `picked` maps each such id to the label the member chose.
function assistantReadAs(call, picked = {}) {
  if (!call?.params) return '';
  const p = call.params;
  const name = value => (String(value ?? '').startsWith('#') ? picked[value] : value) || null;
  const stat = p.stat ? ASSISTANT_STATS[p.stat] || String(p.stat).replaceAll('_', ' ') : null;
  const side = { against: 'against', match: 'in the match' }[p.side];
  const bits = {
    team_average: () => [name(p.team), stat && (side ? `${stat} ${side}` : stat)],
    line_record: () => [name(p.team), stat && `${p.direction || 'over'} ${p.line} ${stat}${side ? ` ${side}` : ''}`],
    recent_form: () => [name(p.team), 'recent form'],
    head_to_head: () => [name(p.team) && name(p.opponent) && `${name(p.team)} v ${name(p.opponent)}`, 'past meetings'],
    referee: () => [name(p.referee), stat, p.team_filter && `with ${name(p.team_filter)}`, p.line != null && `over ${p.line}`],
    player: () => [name(p.player), stat, p.at_least && `${p.at_least}+ a match`, p.starts_only && 'starts only'],
    leaders: () => [ASSISTANT_COMPETITIONS[p.competition] || p.competition,
      { team: 'teams', player: 'players', referee: 'referees' }[p.kind], stat && `${p.order === 'fewest' ? 'fewest' : 'most'} ${stat}`],
  }[call.type];
  if (!bits) return '';
  const words = bits();
  words.push({ home: 'at home', away: 'away' }[p.venue]);
  if (call.type !== 'leaders' && p.competition) words.push(ASSISTANT_COMPETITIONS[p.competition] || p.competition);
  if (Number.isInteger(p.season)) words.push(`${p.season}/${String(p.season + 1).slice(2)}`);
  if (p.last) words.push(`last ${p.last} matches`);
  return words.filter(Boolean).join(' · ');
}

// A pick from a "Which one?" card: the card's own call, unchanged except the picked field.
function assistantChoice(call, option) {
  return { type: call.type, params: { ...call.params, [option.field]: option.value } };
}

// The API words its refusals ({"detail": {"kind", "message"}}); anything else gets one plain line.
function assistantError(body, status) {
  if (status === 0) return { kind: 'offline', message: 'Spix could not be reached. Check your connection and try again.' };
  const detail = body?.detail;
  if (detail && typeof detail.message === 'string') return { kind: detail.kind || 'error', message: detail.message };
  return { kind: 'error', message: ASSISTANT_TROUBLE };
}

// `extra` is one more row, already drawn (the team's next match).
function assistantTable(table, extra = '') {
  if (!table?.columns?.length) return '';
  const numeric = value => value === '' || value == null || typeof value === 'number' || /^-?\d+(\.\d+)?%?$/.test(String(value));
  const right = table.columns.map((_, i) => table.rows.every(row => numeric(row[i])));
  const cell = (tag, value, i) => `<${tag}${right[i] ? ' class="n"' : ''}>${esc(value ?? '')}</${tag}>`;
  return `<div class="ra-table-wrap"><table class="ra-table"><thead><tr>${table.columns.map((c, i) => cell('th', c, i)).join('')}</tr></thead>`
    + `<tbody>${table.rows.map(row => `<tr>${row.map((v, i) => cell('td', v, i)).join('')}</tr>`).join('')}${extra}</tbody></table></div>`;
}

// The team's next match under a corners or goals answer (D95; the owner's option B, D96): what Spix expects in it as
// one more row of the For / Against / In the match table, and Spix's pick for it under the table, in the marker.
// Spix prices only the whole match's corners, so a corners row has a dash for each side.
const ASSISTANT_NEXT_COLUMNS = { For: 'for', Against: 'against', 'In the match': 'match' };

function assistantNextFigure(value) {
  const figure = Number(value);
  return value != null && Number.isFinite(figure) ? figure.toFixed(1) : '';
}

// '' when the read is not out, has no figures, or the table has no "In the match" column to line them up with.
function assistantNextRow(next, table) {
  const columns = table?.columns || [];
  if (next?.status !== 'read' || !next.expected || !columns.includes('In the match')) return '';
  return '<tr>' + columns.map((column, i) => {
    if (i === 0) return `<td class="ra-label">${esc(next.label)}</td>`;
    const key = ASSISTANT_NEXT_COLUMNS[column];
    const figure = key ? assistantNextFigure(next.expected[key]) : '';
    if (!figure) return '<td class="n ra-dash">–</td>';
    return `<td class="n${key === 'match' ? ' ra-strong' : ''}">${figure}</td>`;
  }).join('') + '</tr>';
}

// A card without such a table (a line question) says the match figure in a line of its own.
function assistantNextLine(next) {
  const figure = next?.status === 'read' ? assistantNextFigure(next.expected?.match) : '';
  if (!figure) return '';
  const unit = RECS_UNITS[next.market] || '';
  const label = String(next.label || '');
  const said = label.startsWith('Spix expects ')
    ? `Spix expects <b>${figure}</b>${esc(unit)} ${esc(label.slice('Spix expects '.length))}.`
    : `${esc(label)}: <b>${figure}</b>${esc(unit)}.`;
  return `<p class="ra-next">${said}</p>`;
}

// Spix's pick with a link to the match page; the note in grey when there is no pick, or the read is not out yet.
function assistantNextPick(next) {
  if (!next?.fixture) return '';
  if (next.status !== 'read') return next.note ? `<p class="ra-next quiet">${esc(next.note)}</p>` : '';
  const link = next.fixture.event_id == null ? ''
    : ` <button type="button" class="ra-inline" data-ra-match="${esc(next.fixture.event_id)}" data-ra-kickoff="${esc(next.fixture.kickoff)}">Match page</button>`;
  const pick = next.pick;
  if (!pick?.label) return next.note ? `<p class="ra-next quiet">${esc(next.note)}${link}</p>` : '';
  const chance = pick.chance == null || !Number.isFinite(Number(pick.chance)) ? ''
    : `, ${pick.chance < 0.25 ? 'a long shot: ' : ''}${chanceText(pick.chance)}`;
  const price = recsPrice(pick.typical_price);
  return `<p class="ra-next">Spix's pick for that match: <mark class="ra-mark">${esc(pick.label)}</mark>${chance}${price ? `, at ${price}` : ''}.${link}</p>`;
}

// When Spix's figures for the match were taken, for the card's footer.
function assistantNextAsOf(next) {
  const stamp = next?.status === 'read' && next.fixture ? utcStamp(next.prices_as_of) : null;
  if (!stamp) return '';
  const day = stamp.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' });
  return `Spix's figures for ${next.fixture.home_team} v ${next.fixture.away_team} as of ${day}, ${recsClock(next.prices_as_of)}`;
}

// The board's day (0 is today, up to 6) of a kickoff, or null when it is not on the board's week.
function boardDayOffset(kickoff, now = new Date()) {
  const start = new Date(kickoff);
  if (Number.isNaN(start.getTime())) return null;
  const day = moment => Date.UTC(moment.getFullYear(), moment.getMonth(), moment.getDate());
  const offset = Math.round((day(start) - day(now)) / 86400000);
  return offset >= 0 && offset < 7 ? offset : null;
}

// One stats_answer.v1 card. `entry` and `card` say where a "Which one?" card sits, so a pick can find its call.
function renderAssistantCard(answer, { open = false, entry = 0, card = 0 } = {}) {
  const quiet = ['declined', 'invalid', 'not_found', 'which'].includes(answer.type);
  const count = answer.matches?.rows?.length || 0;
  const more = count ? `<details class="ra-more"${open ? ' open' : ''}><summary>${ICONS.chevron}${count === 1 ? 'The match behind this' : `The ${count} matches behind this`}</summary>${assistantTable(answer.matches)}</details>` : '';
  const note = answer.note ? `<p class="ra-note${/^Small sample/.test(answer.note) ? ' warn' : ''}">${esc(answer.note)}</p>` : '';
  const options = answer.type === 'which' && answer.options?.length
    ? `<div class="ra-options">${answer.options.map((o, i) => `<button type="button" class="ra-chip" data-ra-pick="${entry}:${card}:${i}">${esc(o.label)}</button>`).join('')}</div>` : '';
  const fixtures = answer.type === 'declined' ? '<button type="button" class="ra-link" data-ra-fixtures>Go to Fixtures</button>' : '';
  const next = answer.next_match;
  const nextRow = assistantNextRow(next, answer.table);
  const nextLines = (nextRow ? '' : assistantNextLine(next)) + assistantNextPick(next);
  const asOf = assistantNextAsOf(next);
  return `<div class="ra-card${quiet ? ' quiet' : ''}">${answer.scope ? `<p class="ra-scope">${esc(answer.scope)}</p>` : ''}`
    + `<p class="ra-headline">${esc(answer.headline)}</p>${fixtures}`
    + `${answer.detail?.length ? `<div class="ra-detail">${answer.detail.map(d => `<p>${esc(d)}</p>`).join('')}</div>` : ''}`
    + `${assistantTable(answer.table, nextRow)}${nextLines}${note}${options}${more}`
    + `${answer.data_up_to && !quiet ? `<p class="ra-upto">Data up to ${esc(answer.data_up_to)}${asOf ? ` · ${esc(asOf)}` : ''}</p>` : ''}</div>`;
}

// A question and its answers. `entry.picked` maps each picked "#id" to its label.
function renderAssistantResult(entry, index) {
  const read = (entry.calls || []).map(call => assistantReadAs(call, entry.picked)).filter(Boolean);
  return `<article class="ra-result"><p class="ra-q">${esc(entry.question)}</p>`
    + `${read.length ? `<p class="ra-read">Read as: ${esc(read.join('; '))}</p>` : ''}`
    + (entry.answers || []).map((answer, card) => renderAssistantCard(answer, { entry: index, card })).join('') + '</article>';
}

// The question box for the API's status: a sign-in prompt for visitors, the box with what is left today for members,
// and the box switched off at the daily limit. `error` is the API's refusal, if it sent one.
function renderAssistantAsk(status, error = null, busy = false) {
  if (!status?.enabled) return '<p class="ra-off">The Research Assistant is not available right now.</p>';
  if (!status.signed_in) {
    return '<div class="ra-gate"><p class="ra-gate-lead">Sign in to ask the Research Assistant.</p>'
      + '<p class="ra-gate-sub">Free accounts can ask one question a day.</p>'
      + '<button type="button" class="ra-login" data-ra-login>Log in</button></div>';
  }
  const limit = Number(status.daily_limit) || 0;
  const remaining = Math.max(0, Number(status.remaining) || 0);
  const stopped = error && ['member_limit', 'site_limit'].includes(error.kind);
  const off = stopped || remaining === 0;
  const stop = stopped ? error.message
    : remaining === 0 ? `You have asked ${pluralise(limit, 'question')} today, the most for your account. You can ask again tomorrow.` : '';
  const search = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true"><circle cx="11" cy="11" r="6.5" stroke="currentColor" stroke-width="1.7"/><path d="m16 16 4 4" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>';
  return `<label class="sr-only" for="raQuestion">Your question</label>`
    + `<div class="ra-field${off ? ' off' : ''}">${search}<input id="raQuestion" name="question" maxlength="300" autocomplete="off" enterkeyhint="send" placeholder="Ask about a team, player or referee"${off ? ' disabled' : ''}${busy ? ' readonly' : ''}>`
    + `<button class="ra-send" type="submit"${off || busy ? ' disabled' : ''}>${busy ? 'Reading…' : 'Ask'}</button></div>`
    + (stop ? `<p class="ra-stop" role="status">${esc(stop)}</p>`
      : `<div class="ra-help"><span>${remaining} of ${pluralise(limit, 'question')} left today</span><span>Up to 300 characters</span></div>`
        + (error ? `<p class="ra-error" role="alert">${esc(error.message)}</p>` : ''));
}

// The Matchday fixture search (D126). Names fold to plain lower-case letters, so "genc" finds Gençlerbirliği; each
// typed word must start a word of the teams' or the league's name. Only matches not yet started are searched.
const FIXTURE_SEARCH_SPLIT = /[\s\-.'’/()]+/;
const FIXTURE_SEARCH_SHOWN = 20;
function fixtureSearchFold(value) {
  return String(value ?? '').normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase();
}

function fixtureSearch(rows, query, leagues) {
  const words = fixtureSearchFold(query).split(FIXTURE_SEARCH_SPLIT).filter(Boolean);
  if (!words.length) return [];
  const byId = Object.fromEntries((leagues || []).map(league => [league.id, league]));
  return (rows || [])
    .filter(row => row?.fixture && (!row.status || ['NS', 'TBD'].includes(row.status)))
    .map(row => {
      const f = row.fixture, league = byId[f.league] || { name: f.league };
      return { row, league, name: fixtureSearchFold([f.home_team, f.away_team, league.name].join(' ')).split(FIXTURE_SEARCH_SPLIT) };
    })
    .filter(({ name }) => words.every(word => name.some(part => part.startsWith(word))))
    .map(({ row, league }) => ({
      id: String(row.fixture.event_id), league: row.fixture.league, leagueName: league.name, leagueLogo: league.logo || null,
      home: row.fixture.home_team, away: row.fixture.away_team, kickoff: row.fixture.kickoff,
      homeLogo: row.visuals?.home_team_logo || null, awayLogo: row.visuals?.away_team_logo || null, words,
    }))
    .sort((a, b) => Date.parse(a.kickoff) - Date.parse(b.kickoff) || a.home.localeCompare(b.home));
}

// A team's name with the typed starts of its words in bold, on the name's own letters (accents kept).
function fixtureSearchMark(name, words) {
  const chars = Array.from(String(name));
  const folded = chars.map(fixtureSearchFold);
  const bold = new Array(chars.length).fill(false);
  chars.forEach((char, i) => {
    if (i > 0 && !FIXTURE_SEARCH_SPLIT.test(chars[i - 1])) return;
    const rest = folded.slice(i).join('');
    const word = words.filter(w => rest.startsWith(w)).sort((a, b) => b.length - a.length)[0];
    for (let j = i, seen = 0; word && j < chars.length && seen < word.length; j++) { bold[j] = true; seen += folded[j].length; }
  });
  return chars.map((char, i) => (bold[i] && !bold[i - 1] ? '<b>' : '') + esc(char) + (bold[i] && !bold[i + 1] ? '</b>' : '')).join('');
}

function renderFixtureSearch(hits, query, { now = new Date(), active = 0 } = {}) {
  if (!hits.length) return `<p class="fx-empty">No match for “${esc(String(query).trim())}” in the next 7 days.</p>`;
  const midnight = moment => new Date(moment.getFullYear(), moment.getMonth(), moment.getDate()).getTime();
  const dayLabel = kickoff => {
    const start = new Date(kickoff);
    const offset = Math.round((midnight(start) - midnight(now)) / 86400000);
    return offset === 0 ? 'Today' : offset === 1 ? 'Tomorrow'
      : start.toLocaleDateString('en-GB', { weekday: 'long', day: 'numeric', month: 'short' });
  };
  const crest = src => (src ? `<img src="${esc(src)}" alt="" loading="lazy">` : '<span class="fx-crest-blank"></span>');
  const groups = [];
  hits.slice(0, FIXTURE_SEARCH_SHOWN).forEach((hit, i) => {
    const day = dayLabel(hit.kickoff);
    if (groups.at(-1)?.day !== day) groups.push({ day, rows: [] });
    const time = new Date(hit.kickoff).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' });
    groups.at(-1).rows.push(`<div class="fx-row${i === active ? ' on' : ''}" role="option" id="fixtureSearchOption${i}" aria-selected="${i === active}" data-index="${i}" data-event-id="${esc(hit.id)}" data-kickoff="${esc(hit.kickoff)}">`
      + `<span class="fx-crests" aria-hidden="true">${crest(hit.homeLogo)}${crest(hit.awayLogo)}</span>`
      + `<span class="fx-main"><span class="fx-teams">${fixtureSearchMark(hit.home, hit.words)} <span class="fx-v">v</span> ${fixtureSearchMark(hit.away, hit.words)}</span>`
      + `<span class="fx-meta">${hit.leagueLogo ? `<img src="${esc(hit.leagueLogo)}" alt="">` : ''}${esc(hit.leagueName)}</span></span>`
      + `<span class="fx-time">${esc(time)}</span></div>`);
  });
  const foot = hits.length > FIXTURE_SEARCH_SHOWN
    ? `<p class="fx-count fx-more">Showing ${FIXTURE_SEARCH_SHOWN} of ${hits.length} matches. Keep typing to narrow it.</p>`
    : `<p class="fx-count">${pluralise(hits.length, 'match', 'matches')} in the next 7 days</p>`;
  return groups.map((group, g) => `<div class="fx-group" role="group" aria-labelledby="fixtureSearchDay${g}"><p class="fx-day" id="fixtureSearchDay${g}">${esc(group.day)}</p>${group.rows.join('')}</div>`).join('') + foot;
}

// ----- Bet tracker (D143 phase 4): the slip's "Follow these legs" switch and the Tracked page -----
// Everything drawn from bet-tracker.v1 (/api/bets). No price, payout or bookmaker link is ever shown here.
const TRACKER_COUNTED = ['goals', 'corners', 'cards'];
const trackerUnit = (market, n) => ({ goals: n === 1 ? 'goal' : 'goals', corners: n === 1 ? 'corner' : 'corners', cards: n === 1 ? 'card' : 'cards' }[market]);
const trackerLondon = (iso, options) => new Date(iso).toLocaleString('en-GB', { timeZone: 'Europe/London', ...options });
const trackerKickoff = iso => (iso ? `${trackerLondon(iso, { weekday: 'short' })} ${trackerLondon(iso, { hour: '2-digit', minute: '2-digit' })}` : '');
const trackerScore = leg => (leg.score && leg.score.home != null && leg.score.away != null ? `${leg.score.home}–${leg.score.away}` : '');

function trackerLegChip(leg) {
  const status = leg.match_status;
  const at = status === 'HT' ? 'HT' : leg.minute != null ? `${leg.minute}'` : '';
  const chip = (cls, words) => `<span class="tk-chip ${cls}">${esc(words)}</span>`;
  switch (leg.state) {
    case 'live': return chip('live', at ? `Live · ${at}` : 'Live');
    case 'won': return chip('won', 'Won');
    case 'lost': return chip('lost', 'Lost');
    case 'half_won': return chip('won', 'Half won');
    case 'half_lost': return chip('lost', 'Half lost');
    case 'stake_back': return chip('back', 'Stake back');
    case 'void': return chip('back', 'Void');
    case 'unknown': return chip('unknown', "Can't follow");
    default: return chip('waiting', status === 'PST' ? 'Postponed' : trackerKickoff(leg.kickoff));
  }
}

// A box for each goal, corner or card an Over needs, filled as they come; for an Under, the room it has and the one
// that loses it. A live leg with no count yet gets empty, greyed boxes: never a 0 the feed has not sent.
function trackerLegMeter(leg) {
  if (!TRACKER_COUNTED.includes(leg.market) || !Number.isFinite(leg.needed) || leg.needed < 1 || leg.needed > 40) return '';
  const boxes = leg.needed;
  if (leg.count == null) {
    if (leg.state !== 'live') return '';
    return `<div class="tk-meter wait" aria-hidden="true">${'<i></i>'.repeat(boxes)}</div>`;
  }
  let html = '';
  if (leg.side === 'under') {
    for (let i = 0; i < leg.needed - 1; i++) html += `<i${i < leg.count ? ' class="f"' : ''}></i>`;
    html += '<i class="x"></i>';
    return `<div class="tk-meter under${leg.state === 'lost' ? ' lost' : ''}" aria-hidden="true">${html}</div>`;
  }
  for (let i = 0; i < leg.needed; i++) html += `<i${i < leg.count ? ' class="f"' : ''}></i>`;
  return `<div class="tk-meter${leg.state === 'lost' ? ' lost' : ''}" aria-hidden="true">${html}</div>`;
}

function trackerLegLine(leg) {
  const score = trackerScore(leg);
  const tail = score ? ` · ${score}` : '';
  // A leg decided before full time keeps the figures of that moment: said with its minute, never as the final ones.
  const early = leg.state !== 'live' && leg.match_status !== 'FT' && leg.minute != null && ['1H', 'HT', '2H', 'ET', 'BT'].includes(leg.match_status);
  if (leg.note) return esc(leg.note);
  if (leg.state === 'waiting') return `Kicks off ${esc(trackerKickoff(leg.kickoff))}. Spix starts counting at kickoff.`;
  if (leg.state === 'unknown') return "Spix can't follow this leg.";
  if (TRACKER_COUNTED.includes(leg.market)) {
    if (leg.count == null) return leg.state === 'live' ? `Waiting for the first ${trackerUnit(leg.market, 2)} figures${tail}` : esc(score);
    if (leg.state === 'live') {
      if (leg.side === 'under') {
        const room = leg.needed - 1 - leg.count;
        return `<b>${leg.count} so far</b> · wins at ${leg.needed - 1} or fewer, ${room} to spare${tail}`;
      }
      const left = leg.needed - leg.count;
      return `<b>${leg.count} of ${leg.needed}</b> · ${left} more ${trackerUnit(leg.market, left)} wins it${tail}`;
    }
    const needed = leg.side === 'under' ? `needed ${leg.needed - 1} or fewer` : `needed ${leg.needed}`;
    if (early) return `<b>${leg.count} ${trackerUnit(leg.market, leg.count)}</b> by ${leg.minute}' · ${needed}`;
    return `<b>${leg.count} ${trackerUnit(leg.market, leg.count)}</b> · ${needed}${tail}`;
  }
  if (leg.market === 'btts' && leg.state === 'live' && score) {
    const side = leg.side === 'no' ? null : !leg.score.home ? leg.home_team : !leg.score.away ? leg.away_team : null;
    return `<b>${esc(score)}</b>${side ? ` · ${esc(side)} need a goal` : ''}`;
  }
  if (!score) return '';
  return leg.state === 'live' ? `<b>${esc(score)}</b>` : `<b>${esc(score)}</b> ${early ? `at ${leg.minute}'` : 'at full time'}`;
}

function renderTrackerLeg(leg) {
  const scored = leg.market === 'btts' && leg.state === 'live' && leg.score && leg.score.home != null
    ? `<div class="tk-btts"><span${leg.score.home ? ' class="y"' : ''}>${esc(leg.home_team)} ${leg.score.home ? '✓' : '·'}</span><span${leg.score.away ? ' class="y"' : ''}>${esc(leg.away_team)} ${leg.score.away ? '✓' : '·'}</span></div>`
    : '';
  const line = trackerLegLine(leg);
  return `<div class="tk-leg"><div class="tk-leg-top"><div><p class="tk-fx">${esc(leg.home_team)} v ${esc(leg.away_team)}</p>`
    + `<p class="tk-pick">${esc(leg.label)}</p></div>${trackerLegChip(leg)}</div>${trackerLegMeter(leg)}${scored}`
    + (line ? `<p class="tk-line">${line}</p>` : '') + '</div>';
}

function trackerBetSummary(bet) {
  const s = bet.summary || {};
  const muted = bet.muted ? ' · muted' : '';
  if (bet.status === 'stopped') return `Stopped${s.won ? ` · ${s.won} won` : ''}`;
  if (bet.status === 'finished') return s.lost ? `Lost · ${s.won} of ${s.legs} legs won` : `Won · all ${s.legs} legs`;
  const started = (bet.legs || []).some(l => l.state !== 'waiting');
  if (!started) return `Waiting · ${s.legs} ${s.legs === 1 ? 'leg' : 'legs'}${muted}`;
  return (s.won ? `${s.won} won · ` : '') + `${s.open} open${muted}`;
}

// The name a bet gets when the member leaves the field empty: the first kickoff's day in London, "night" from 17:00.
function trackerDefaultName(kickoffs) {
  const first = (kickoffs || []).filter(Boolean).map(k => new Date(k)).filter(d => !Number.isNaN(d.getTime())).sort((a, b) => a - b)[0];
  if (!first) return 'My bet';
  const day = first.toLocaleString('en-GB', { timeZone: 'Europe/London', weekday: 'long' });
  const hour = Number(first.toLocaleString('en-GB', { timeZone: 'Europe/London', hour: '2-digit', hour12: false }));
  return hour >= 17 ? `${day} night` : day;
}

function trackerError(data, status) {
  if (status === 0) return { kind: 'offline', message: "Spix couldn't be reached. Check your connection and try again." };
  const detail = data?.detail;
  if (detail && typeof detail === 'object' && !Array.isArray(detail) && detail.message) return { kind: detail.kind || 'error', message: detail.message };
  return { kind: 'error', message: "Spix couldn't follow this bet. Please try again." };
}

// The slip's legs as /api/bets wants them, or null when one can't be followed (the older lists carry no market).
function trackerSlipLegs(legs) {
  if (!legs?.length) return null;
  const out = [];
  for (const l of legs) {
    if (!l.leg?.market || !/^[0-9]{1,12}$/.test(String(l.fixtureId || ''))) return null;
    const m = l.match || {};
    out.push({ event_id: String(l.fixtureId), market: l.leg.market, side: l.leg.side, line: l.leg.line ?? null,
      home_team: m.home ?? null, away_team: m.away ?? null, kickoff: m.kickoff ?? null, league: m.league ?? null });
  }
  return out;
}

// The slip's row: a switch, then the name field once following.
function trackerSlipRow(state) {
  const on = Boolean(state.on);
  const blocked = state.blocked === 'old';
  const sub = blocked ? "Bets with legs from the older lists can't be followed."
    : on ? `Updates ${state.telegram ? 'on Telegram and ' : ''}on the <button type="button" class="tk-link" data-tk-open>Tracking</button> page`
    : state.telegram ? 'Spix counts each leg and messages you on Telegram.' : 'Spix keeps count on the Tracking page.';
  const name = on && state.bet
    ? `<label class="tk-name"><span>Name this bet <em>(optional)</em></span><input id="trackerName" type="text" maxlength="60" autocomplete="off" value="${esc(state.bet.name || '')}" data-tk-name="${esc(state.bet.id)}"></label>`
    : '';
  const error = state.error ? `<p class="tk-error" role="alert">${esc(state.error.message)}</p>` : '';
  return `<div class="tk-row-top"><span class="tk-row-words"><span class="tk-row-title">${on ? 'Following these legs' : 'Follow these legs'}</span>`
    + `<span class="tk-row-sub">${sub}</span></span>`
    + `<button type="button" class="tk-switch" role="switch" aria-checked="${on}" aria-label="Follow these legs"${blocked ? ' disabled' : ''}${state.busy ? ' aria-busy="true"' : ''} data-tk-switch></button></div>`
    + name + error;
}

function renderTrackerActions(bet, options) {
  if (bet.status !== 'tracking') return '';
  if (options.confirmStop === bet.id) {
    return `<div class="tk-actions"><span>Stop following ${esc(bet.name || 'this bet')}?</span>`
      + `<button type="button" class="tk-btn" data-tk-stop-yes="${bet.id}">Stop</button><button type="button" class="tk-btn quiet" data-tk-stop-no>Keep</button></div>`;
  }
  return '<div class="tk-actions">'
    + (options.telegram ? `<button type="button" class="tk-btn quiet" data-tk-mute="${bet.id}" aria-pressed="${Boolean(bet.muted)}">${bet.muted ? 'Unmute' : 'Mute'}</button>` : '')
    + `<button type="button" class="tk-btn quiet" data-tk-rename="${bet.id}">Rename</button>`
    + `<button type="button" class="tk-btn quiet" data-tk-stop="${bet.id}">Stop following</button></div>`;
}

const trackerTally = bet => `<span class="tk-tally" aria-hidden="true">${(bet.legs || []).map(l => `<i class="${['won', 'half_won'].includes(l.state) ? 'won' : ['lost', 'half_lost'].includes(l.state) ? 'lost' : l.state === 'live' ? 'live' : ''}"></i>`).join('')}</span>`;

function renderTrackerBet(bet, options = {}) {
  const title = options.renaming === bet.id
    ? `<form class="tk-rename" data-tk-rename-form="${bet.id}"><input type="text" maxlength="60" value="${esc(bet.name || '')}" aria-label="Bet name"><button type="submit" class="tk-btn">Save</button></form>`
    : `<h3 class="tk-bet-name">${esc(bet.name || 'My bet')}</h3>`;
  return `<article class="tk-bet" data-tk-bet="${bet.id}"><header class="tk-bet-head"><div>${title}<p class="tk-bet-sub">${esc(trackerBetSummary(bet))}</p></div>${trackerTally(bet)}</header>`
    + (bet.legs || []).map(renderTrackerLeg).join('') + renderTrackerActions(bet, options) + '</article>';
}

function renderTrackerList(bets, selectedId) {
  return bets.map(bet => `<button type="button" class="tk-row${bet.id === selectedId ? ' on' : ''}" data-tk-select="${bet.id}"${bet.id === selectedId ? ' aria-current="true"' : ''}>`
    + `<span><span class="tk-row-name">${esc(bet.name || 'My bet')}</span><span class="tk-row-meta">${esc(trackerBetSummary(bet))}</span></span>${trackerTally(bet)}</button>`).join('');
}

function renderTrackerDetail(bet, options = {}) {
  const updates = (bet.updates || []).slice().reverse();
  const feed = updates.length
    ? `<section class="tk-feed"><h4>Updates so far</h4><ul>${updates.map(u => `<li><time datetime="${esc(u.at)}">${esc(trackerLondon(u.at, { hour: '2-digit', minute: '2-digit' }))}</time><span>${esc(u.text)}</span></li>`).join('')}</ul></section>`
    : '';
  return renderTrackerBet(bet, options) + feed;
}

function renderTrackerEmpty(view, signedIn) {
  if (!signedIn) return '<div class="tk-empty"><p>Sign in to see the bets you follow.</p><button type="button" class="tk-btn" data-tk-login>Sign in</button></div>';
  return view === 'finished'
    ? '<div class="tk-empty"><p>No finished bets yet. A bet moves here once its last match ends.</p></div>'
    : '<div class="tk-empty"><p>Nothing followed right now. Placed a bet? Turn on "Follow these legs" in the slip and Spix keeps count of each leg here.</p></div>';
}

// ----- End of pure render helpers -----

function showToast(msg, type = 'info') {
  const container = document.getElementById('toastContainer');
  const toast = document.createElement('div');
  toast.className = 'toast ' + type;
  toast.textContent = msg;
  container.appendChild(toast);
  setTimeout(() => toast.remove(), 2700);
}

function toggleFaq(btn) {
  const expanded = btn.getAttribute('aria-expanded') === 'true';
  btn.setAttribute('aria-expanded', String(!expanded));
  const answer = btn.nextElementSibling;
  answer.classList.toggle('open', !expanded);
}

// ----- Presentation: motion, focus and navigation (no prediction logic) -----
const ui = {
  reducedMotion: window.matchMedia('(prefers-reduced-motion: reduce)'),
  animations: new WeakMap(),
  modal: null,
  focusable(root) {
    return [...root.querySelectorAll('button, a[href], input, [tabindex="0"]')]
      .filter(el => !el.disabled && !el.closest('[inert]') && el.getClientRects().length);
  },
  enter(el, direction = 1) {
    const running = this.animations.get(el);
    const live = running ? getComputedStyle(el) : null;
    const from = live ? { opacity: live.opacity, transform: live.transform }
      : { opacity: 0, transform: `translateY(${direction * 8}px)` };
    running?.cancel();
    if (this.reducedMotion.matches || !el.animate) return;
    const animation = el.animate([from, { opacity: 1, transform: 'translateY(0)' }],
      { duration: 230, easing: 'cubic-bezier(.2,.8,.2,1)' });
    this.animations.set(el, animation);
    animation.onfinish = () => this.animations.delete(el);
  },
  // Exact critically damped spring. Retargeting preserves position AND velocity.
  spring(draw, settled) {
    const state = { value: 0, velocity: 0, target: 0, frame: 0, last: 0 };
    const tick = time => {
      const dt = Math.min((time - state.last) / 1000, 0.05);
      state.last = time;
      const offset = state.value - state.target;
      const coefficient = state.velocity + 24 * offset;
      const decay = Math.exp(-24 * dt);
      state.value = state.target + (offset + coefficient * dt) * decay;
      state.velocity = (state.velocity - 24 * coefficient * dt) * decay;
      if (Math.abs(state.value - state.target) < .001 && Math.abs(state.velocity) < .01) {
        state.value = state.target; state.velocity = 0; state.frame = 0;
        draw(state.value); settled?.(state.target); return;
      }
      draw(state.value);
      state.frame = requestAnimationFrame(tick);
    };
    state.set = target => {
      state.target = target;
      if (this.reducedMotion.matches) {
        cancelAnimationFrame(state.frame); state.frame = 0;
        state.value = target; state.velocity = 0;
        draw(target); settled?.(target);
      } else if (!state.frame) {
        state.last = performance.now(); state.frame = requestAnimationFrame(tick);
      }
    };
    this.reducedMotion.addEventListener('change', () => state.set(state.target));
    return state;
  },
  overlay(id, backdropId, open, close) {
    const el = document.getElementById(id), backdrop = document.getElementById(backdropId);
    if (!el._motion) {
      const draw = value => {
        backdrop.style.opacity = value;
        if (id === 'betSlip') {
          const axis = window.matchMedia('(max-width: 1100px)').matches ? 'Y' : 'X';
          el.style.transform = `translate${axis}(${(1 - value) * 100}%)`;
        } else if (id === 'mobileMenu') {
          // The panel slides in from the right and pushes the page by its own
          // width; the backdrop dims what remains visible.
          el.style.transform = `translateX(${(1 - value) * 100}%)`;
          document.documentElement.style.setProperty('--menu-shift', `${-value * el.offsetWidth}px`);
          document.body.classList.toggle('menu-shifted', value > 0);
        } else {
          el.style.opacity = value;
          el.style.transform = `translate(-50%, -50%) scale(${.97 + .03 * value})`;
        }
      };
      draw(0);
      el._motion = this.spring(draw, target => {
        if (!target) { el.classList.add('hidden'); backdrop.classList.add('hidden'); }
      });
      window.addEventListener('resize', () => draw(el._motion.value));
    }
    if (open) {
      if (this.modal?.el === el) return;
      this.modal?.close();
      const trigger = document.activeElement;
      el.classList.remove('hidden'); backdrop.classList.remove('hidden');
      el.inert = false;
      // Inert only the background branches; keep the dialog and its scrim usable.
      const disabled = [];
      let branch = el;
      while (branch.parentElement && branch !== document.body) {
        [...branch.parentElement.children].forEach(sibling => {
          if (sibling !== branch && sibling !== backdrop && !sibling.contains(backdrop)
              && !sibling.inert && !['SCRIPT', 'STYLE'].includes(sibling.tagName)) {
            sibling.inert = true; disabled.push(sibling);
          }
        });
        branch = branch.parentElement;
      }
      this.modal = { el, close, trigger, disabled };
      document.body.classList.add('overlay-open');
      (el.querySelector('[autofocus]') || this.focusable(el)[0] || el).focus({ preventScroll: true });
    } else {
      el.inert = true;
      if (this.modal?.el === el) {
        const { trigger, disabled } = this.modal;
        disabled.forEach(node => { node.inert = false; });
        this.modal = null;
        document.body.classList.remove('overlay-open');
        if (trigger?.isConnected && trigger.getClientRects().length) trigger.focus({ preventScroll: true });
      }
    }
    el._motion.set(open ? 1 : 0);
  },
  scrollTo(id) {
    document.getElementById(id)?.scrollIntoView({ behavior: this.reducedMotion.matches ? 'instant' : 'smooth' });
  },
};

document.addEventListener('keydown', event => {
  if (!ui.modal) return;
  if (event.key === 'Escape') { event.preventDefault(); ui.modal.close(); return; }
  if (event.key !== 'Tab') return;
  const items = ui.focusable(ui.modal.el), first = items[0], last = items[items.length - 1];
  if (!first) { event.preventDefault(); return; }
  if (event.shiftKey && (document.activeElement === first || !ui.modal.el.contains(document.activeElement))) {
    event.preventDefault(); last.focus();
  } else if (!event.shiftKey && (document.activeElement === last || !ui.modal.el.contains(document.activeElement))) {
    event.preventDefault(); first.focus();
  }
});

const router = {
  state: null,
  positions: new Map(),
  focusTargets: new Map(),
  sequence: 0,
  key(state) { return `${state.page}:${state.tab}:${state.matchId || ''}:${state.researchRoute || ''}`; },
  remember() {
    if (!this.state) return;
    this.state.scrollY = window.scrollY;
    this.positions.set(this.key(this.state), window.scrollY);
    history.replaceState(this.state, '');
  },
  go(page, tab = 'fixtures', restored = null, researchRoute = null, extra = {}) {
    const previous = this.state;
    if (!restored) {
      this.remember();
      if (previous) this.focusTargets.set(this.key(previous), document.activeElement);
    }
    const next = restored || { spix: true, page, tab,
      matchId: tab === 'match' ? appModule.currentMatch?.id : null,
      researchRoute: tab === 'research' ? researchRoute || appModule.researchRoute || 'players' : null, ...extra };
    if (previous && this.key(previous) === this.key(next) && !restored) return;
    ui.modal?.close();
    this.state = next;
    const token = ++this.sequence;
    document.body.dataset.page = page;
    document.getElementById('landingPage').classList.toggle('hidden', page !== 'landing');
    document.getElementById('appPage').classList.toggle('hidden', page !== 'app');
    document.querySelectorAll('.landing-nav').forEach(el => el.classList.toggle('hidden', page !== 'landing'));
    document.querySelectorAll('.app-nav').forEach(el => el.classList.toggle('hidden', page !== 'app'));
    auth._updateUI();
    const ready = page === 'app' ? (tab === 'research'
      ? customElements.whenDefined('spix-research').then(() => document.querySelector('spix-research').showRoute(next.researchRoute || 'players', { backToBoard: Boolean(next.fromBoard) }))
      : tab === 'assistant' ? window.spixAssistant.show() : tab === 'tracked' ? window.spixTracker.show()
      : tab === 'scores' ? (window.spixFixtures ? window.spixFixtures.show() : Promise.resolve())
      : tab === 'parlays' ? (window.spixParlays ? window.spixParlays.show() : Promise.resolve()) : appModule.init()) : Promise.resolve();
    if (tab === 'research') appModule.researchRoute = next.researchRoute || 'players';
    appModule.currentTab = tab;
    const viewId = { fixtures: 'viewFixtures', 'best-bets': 'viewBestBets', research: 'viewResearch', assistant: 'viewAssistant', tracked: 'viewTracked', scores: 'viewScores', parlays: 'viewParlays', match: 'viewMatch' }[tab];
    document.querySelectorAll('.app-view').forEach(el => el.classList.toggle('hidden', el.id !== viewId));
    document.querySelectorAll('[data-view]').forEach(el => {
      const active = el.dataset.view === tab;
      el.classList.toggle('active', active);
      if (active) el.setAttribute('aria-current', 'page'); else el.removeAttribute('aria-current');
    });
    const url = page === 'app' ? '/app' + (tab === 'best-bets' ? '#best-bets' : tab === 'research' ? '#research/' + next.researchRoute : tab === 'assistant' ? '#assistant' : tab === 'tracked' ? '#tracked' : tab === 'scores' ? '#fixtures' : tab === 'parlays' ? '#parlays' : '') : '/';
    if (!restored) history[previous ? 'pushState' : 'replaceState'](next, '', url + (previous ? '' : location.search));
    const view = document.getElementById(page === 'app' ? viewId : 'landingPage');
    ui.enter(view, restored ? -1 : 1);
    if (previous) window.spixLogo?.drop(); // D48: the ball drops on a page change, never on first load
    const top = restored?.scrollY ?? this.positions.get(this.key(next)) ?? 0;
    window.scrollTo({ top, behavior: 'instant' });
    const focus = this.focusTargets.get(this.key(next));
    const heading = view.querySelector('h1, .match-teams-title, .page-title');
    if (previous) {
      const target = focus?.isConnected && focus.getClientRects().length ? focus : heading;
      if (target) { if (target === heading) target.tabIndex = -1; target.focus({ preventScroll: true }); }
    }
    ready.then(() => {
      if (token === this.sequence && Math.abs(window.scrollY - top) < 2) {
        window.scrollTo({ top, behavior: 'instant' });
      }
    }).catch(error => console.warn('Page content could not load', error));
  },
  // D133: a profile opened from a board name goes back the same way the match page does.
  backToBoard() {
    if (['match', 'research'].includes(this.state?.tab) && this.state.fromBoard) history.back();
    else this.go('app', 'fixtures');
  },
};
history.scrollRestoration = 'manual';
let scrollRecordTimer;
window.addEventListener('scroll', () => {
  if (router.state) router.state.scrollY = window.scrollY;
  clearTimeout(scrollRecordTimer);
  scrollRecordTimer = setTimeout(() => router.remember(), 150);
}, { passive: true });
window.addEventListener('popstate', event => {
  const state = event.state;
  if (!state?.spix) return;
  if (state.tab === 'match' && appModule.fixtureIndex[state.matchId]
      && !appModule.fixtureIndex[state.matchId].isScheduleOnly) {
    // Render detail before restoring history, without adding a second entry.
    appModule._restoringRoute = state;
    appModule._showMatch(state.matchId);
  } else router.go(state.page, state.tab === 'match' ? 'fixtures' : state.tab,
    state.tab === 'match' ? { ...state, tab: 'fixtures', matchId: null } : state);
});

// Paid membership is not offered until the single-plan price and terms are configured.

// ----- Auth -----
const auth = {
  _token: null,
  _user: null,

  async init() {
    // 1. Check for one-time auth code in URL (from Discord OAuth redirect)
    const params = new URLSearchParams(window.location.search);
    const code = params.get('code');
    if (code) {
      // Clean URL immediately so code doesn't linger in browser history
      window.history.replaceState({}, '', window.location.pathname);
      try {
        const resp = await fetch('/auth/exchange', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ code }),
        });
        if (resp.ok) {
          const data = await resp.json();
          this._token = data.token;
          localStorage.setItem('jwt', data.token);
        }
      } catch (e) {
        console.error('Auth code exchange failed:', e);
      }
    }

    // 2. Check localStorage for existing token
    if (!this._token) {
      this._token = localStorage.getItem('jwt');
    }

    // 3. Validate token by fetching user profile
    if (this._token) {
      try {
        const resp = await fetch('/auth/me', {
          headers: { 'Authorization': 'Bearer ' + this._token },
        });
        if (resp.ok) {
          this._user = await resp.json();
          this._updateUI();
          // If we came from OAuth, go to app view
          if (code) router.go('app');
          return;
        }
      } catch (e) {
        console.error('Auth check failed:', e);
      }
      // Token invalid — clear it
      this._token = null;
      this._user = null;
      localStorage.removeItem('jwt');
    }
  },

  _updateUI() {
    const loginBtn = document.getElementById('loginBtn');
    const badge = document.getElementById('userBadge');
    const avatar = document.getElementById('userAvatar');
    const name = document.getElementById('userName');
    const onLanding = document.body.dataset.page !== 'app';
    if (loginBtn) loginBtn.classList.toggle('hidden', !onLanding || Boolean(this._user));
    if (badge) badge.classList.toggle('hidden', !onLanding || !this._user);
    window.spixAssistant?.onAuth(); // D93: the Research Assistant asks again when someone signs in or out
    window.spixTracker?.onAuth(); // D143: the tracker too
    if (!this._user) return;
    if (avatar) {
      if (this._user.avatar_url) {
        avatar.src = this._user.avatar_url;
        avatar.hidden = false;
      } else {
        // Email users — hide avatar img, the name is enough
        avatar.hidden = true;
      }
    }
    if (name) name.textContent = this._user.username || this._user.email || '';
  },

  isLoggedIn() { return !!this._user; },
  getToken() { return this._token; },
  getTier() { return this._user ? this._user.tier : 'free'; },

  logout() {
    this._token = null;
    this._user = null;
    localStorage.removeItem('jwt');
    const loginBtn = document.getElementById('loginBtn');
    const badge = document.getElementById('userBadge');
    if (loginBtn) loginBtn.classList.remove('hidden');
    if (badge) badge.classList.add('hidden');
    router.go('landing');
    showToast('Logged out', 'info');
  },

  showMenu() {
    if (!this._user) return;
    if (confirm('Log out of Spix?')) this.logout();
  },

  requireLogin() {
    if (this.isLoggedIn()) return true;
    this.showLoginModal();
    return false;
  },

  // ----- Login Modal -----
  _isSignup: false,

  showLoginModal() {
    this._isSignup = false;
    this._renderModalState();
    document.getElementById('authError').classList.add('hidden');
    ui.overlay('authModal', 'authBackdrop', true, () => this.hideLoginModal());
  },

  hideLoginModal() {
    ui.overlay('authModal', 'authBackdrop', false, () => this.hideLoginModal());
    document.getElementById('authError').classList.add('hidden');
    document.getElementById('authForm').reset();
  },

  toggleMode() {
    this._isSignup = !this._isSignup;
    document.getElementById('authError').classList.add('hidden');
    this._renderModalState();
  },

  _renderModalState() {
    const title = document.getElementById('authModalTitle');
    const btn = document.getElementById('authSubmitBtn');
    const toggle = document.getElementById('authToggle');
    const pw = document.getElementById('authPassword');
    if (this._isSignup) {
      title.textContent = 'Create your account';
      btn.textContent = 'Sign Up';
      toggle.innerHTML = 'Already have an account? <a href="#" onclick="event.preventDefault(); auth.toggleMode()">Log in</a>';
      pw.setAttribute('autocomplete', 'new-password');
      pw.setAttribute('minlength', '8');
    } else {
      title.textContent = 'Log in to Spix';
      btn.textContent = 'Log In';
      toggle.innerHTML = 'Don\'t have an account? <a href="#" onclick="event.preventDefault(); auth.toggleMode()">Sign up</a>';
      pw.setAttribute('autocomplete', 'current-password');
      pw.removeAttribute('minlength');
    }
  },

  async submitEmailForm() {
    const email = document.getElementById('authEmail').value.trim();
    const password = document.getElementById('authPassword').value;
    const errorEl = document.getElementById('authError');
    const btn = document.getElementById('authSubmitBtn');

    if (!email || !password) return;

    btn.disabled = true;
    btn.textContent = this._isSignup ? 'Creating account...' : 'Logging in...';
    errorEl.classList.add('hidden');

    try {
      const endpoint = this._isSignup ? '/auth/signup' : '/auth/login';
      const resp = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email, password }),
      });

      const data = await resp.json();

      if (!resp.ok) {
        errorEl.textContent = data.detail || 'Something went wrong';
        errorEl.classList.remove('hidden');
        btn.disabled = false;
        this._renderModalState();
        return;
      }

      // Success — store token and load user
      this._token = data.token;
      localStorage.setItem('jwt', data.token);

      const meResp = await fetch('/auth/me', {
        headers: { 'Authorization': 'Bearer ' + this._token },
      });
      if (meResp.ok) {
        this._user = await meResp.json();
        this._updateUI();
      }

      this.hideLoginModal();
      showToast(this._isSignup ? 'Account created!' : 'Welcome back!', 'success');
    } catch (e) {
      errorEl.textContent = 'Connection error — please try again';
      errorEl.classList.remove('hidden');
    }

    btn.disabled = false;
    this._renderModalState();
  }
};

// Run auth init on page load
auth.init();

// ----- Bet Slip -----
const slip = {
  legs: [],
  open: false,
  onChange: null,

  toggle() {
    this.open = !this.open;
    const el = document.getElementById('betSlip');
    el.classList.toggle('open', this.open);
    document.querySelectorAll('[aria-controls="betSlip"]').forEach(button => {
      button.setAttribute('aria-expanded', String(this.open));
    });
    ui.overlay('betSlip', 'slipBackdrop', this.open, () => { if (this.open) this.toggle(); });
    this.researchBar();
  },

  // The Research Area's floating next-match bar sits 8 px above the slip's mobile bar (D107): the research element
  // cannot see that bar through its shadow root, so it is told the bar's height and whether the slip is open.
  researchBar() {
    const host = document.querySelector?.('spix-research');
    if (!host) return;
    const bar = document.getElementById('slipMobileBar');
    const shown = bar && getComputedStyle(bar).display !== 'none';
    host.style.setProperty('--slip-bar-h', shown ? `${bar.offsetHeight}px` : '0px');
    host.toggleAttribute('data-slip-open', this.open);
  },

  add(fixture, pick, odds, market, options = {}) {
    const key = fixture + '|' + pick;
    if (this.legs.find(l => l.key === key)) { this.remove(key); return false; }
    const fixtureId = String(options.fixtureId || fixture);
    const leg = options.leg || null;
    const sameFixture = this.legs.filter(l => String(l.fixtureId || l.fixture) === fixtureId);
    // Legs from the older flows carry no leg: one selection per fixture, as before.
    if (sameFixture.length && (!leg || sameFixture.some(l => !l.leg))) {
      showToast(
        'This slip accepts one selection per fixture. Same-game combined odds need a verified bookmaker quote.',
        'error',
      );
      return null;
    }
    // One leg per market per match: another line of the same market replaces the first.
    const replaced = leg ? sameFixture.filter(l => l.leg.market === leg.market) : [];
    if (leg) {
      const kept = sameFixture.filter(l => !replaced.includes(l));
      const grid = options.grid || kept.find(l => l.grid)?.grid || null;
      const refusal = slipRefusal(kept.map(l => l.leg).concat([leg]), grid);
      if (refusal) {
        this._notice(refusal);
        return null;
      }
    }
    this.legs = this.legs.filter(l => !replaced.includes(l));
    this.legs.push({ key, fixture, fixtureId, pick, odds, market, leg, grid: options.grid || null, match: options.match || null });
    this.notice = '';
    this._render();
    this._update();
    if (!this.open) this.toggle();
    return true;
  },

  // A whole parlay at once (D175): all of its legs or none. `fresh` empties the slip first. Legs already in it stay.
  addAll(legs, { fresh = false } = {}) {
    const before = this.legs;
    if (fresh) this.legs = [];
    for (const args of legs) {
      if (this.legs.some(l => l.key === `${args[0]}|${args[1]}`)) continue;
      if (this.add(...args) !== null) continue;
      this.legs = before; // refused: the slip says why, and is as it was
      this._render();
      this._update();
      return false;
    }
    return true;
  },

  _notice(text) {
    this.notice = text;
    this._render();
    if (!this.open) this.toggle();
  },

  remove(key) {
    this.legs = this.legs.filter(l => l.key !== key);
    this.notice = '';
    this._render();
    this._update();
    // sync add buttons
    document.querySelectorAll('[data-slip-key]').forEach(btn => {
      if (btn.dataset.slipKey === key) btn.classList.remove('added');
    });
  },

  clear() {
    this.legs = [];
    this.notice = '';
    this._render();
    this._update();
    document.querySelectorAll('.fixture-add-btn.added, .market-add-btn.added').forEach(b => b.classList.remove('added'));
  },

  setStake(v) {
    document.getElementById('slipStake').value = v;
    this._calcPayout();
  },

  _render() {
    const legsEl = document.getElementById('slipLegs');
    const notice = document.getElementById('slipNotice');
    notice.textContent = this.notice || '';
    notice.classList.toggle('hidden', !this.notice);
    if (!this.legs.length) {
      legsEl.innerHTML = '<div class="slip-empty">Tap Add on any option to start your bet. You can mix Spix\'s picks with your own.</div>';
      document.getElementById('slipQuality').classList.add('hidden');
      return;
    }
    legsEl.innerHTML = this.legs.map(l => {
      const price = !l.leg ? esc(String(l.odds))
        : l.odds != null ? recsPrice(l.odds)
        : l.leg.worth != null ? `worth it at ${recsPrice(l.leg.worth)}+` : '';
      return `
      <div class="slip-leg">
        <div class="slip-leg-fixture">${esc(l.fixture)}</div>
        <div class="slip-leg-pick">${esc(l.pick)}</div>
        <div class="slip-leg-odds mono">${price}</div>
        <button class="slip-leg-remove" aria-label="Remove ${esc(l.pick)} from slip" onclick="slip.remove('${esc(l.key).replace(/'/g,"\\'")}')">${ICONS.close}</button>
      </div>
    `;
    }).join('');
  },

  // The prices multiply only when each match has one priced leg: legs from one
  // match are not independent, and no total price is shown for them (D63).
  _totalPrice() {
    if (!this.legs.length) return null;
    const matches = new Set(this.legs.map(l => String(l.fixtureId || l.fixture)));
    if (matches.size !== this.legs.length) return null;
    const prices = this.legs.map(l => (l.odds == null ? NaN : parseFloat(l.odds)));
    return prices.every(Number.isFinite) ? prices.reduce((acc, price) => acc * price, 1) : null;
  },

  _update() {
    if (this.onChange) this.onChange();
    const n = this.legs.length;
    ['slipCount','slipToggleCount','slipMobileCount','menuSlipCount'].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.textContent = n;
    });
    document.getElementById('slipToggle')?.classList.toggle('has-legs', n > 0); // D151: the header's slip fills in
    const combined = this._totalPrice();
    const oddsStr = combined === null ? '--' : combined.toFixed(2);
    // Without a total price a stake has nothing to multiply, so the stake area steps aside.
    document.getElementById('slipFoot').classList.toggle('no-total', n > 0 && combined === null);
    ['slipOdds','slipMobileOdds'].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.textContent = oddsStr;
    });
    // The chance, said once, when every leg's chance is known.
    const chance = slipChance(this.legs);
    document.getElementById('slipChance').classList.toggle('hidden', chance === null);
    if (chance !== null) {
      document.getElementById('slipChanceLabel').textContent = n === 1 ? 'Chance it lands' : n === 2 ? 'Chance both land' : `Chance all ${n} land`;
      document.getElementById('slipChanceWords').textContent = chancePercent(chance);
    }
    const check = document.getElementById('slipCheck');
    check.textContent = "Check the price in your bookmaker's app before you place it.";
    check.classList.toggle('hidden', n === 0);
    this._calcPayout();

    // mobile bar
    const bar = document.getElementById('slipMobileBar');
    if (bar) bar.classList.toggle('hidden', n === 0);
    this.researchBar();
    globalThis.spixTracker?.onSlipChange(); // D143; globalThis so the slip also runs outside a browser (tests)
    globalThis.spixParlays?.onSlipChange(); // D175
  },

  _calcPayout() {
    const stake = parseFloat(document.getElementById('slipStake').value) || 0;
    const combined = this._totalPrice();
    document.getElementById('slipPayout').textContent = combined === null && this.legs.length
      ? '--'
      : '$' + (stake && combined !== null ? (stake * combined).toFixed(2) : '0.00');
  }
};

// ----- Mobile section menu (below 820 px, D151; the section row takes over on wider screens) -----
const mobileMenu = {
  open: false,
  phone: window.matchMedia('(max-width: 819px)'),

  set(open) {
    if (this.open === open) return;
    this.open = open;
    document.querySelectorAll('[aria-controls="mobileMenu"]').forEach(button => {
      button.setAttribute('aria-expanded', String(open));
      button.setAttribute('aria-label', open ? 'Close menu' : 'Open menu');
    });
    ui.overlay('mobileMenu', 'menuBackdrop', open, () => this.close());
  },
  toggle() { this.set(!this.open); },
  close() { this.set(false); },
  go(tab) {
    this.close();
    app.switchTab(tab);
  },
  openSlip() {
    this.close();
    if (!slip.open) slip.toggle();
  },
};
// Leaving phone width with the menu open would strand a hidden dialog.
mobileMenu.phone.addEventListener('change', event => { if (!event.matches) mobileMenu.close(); });

// ----- Research Assistant (D93) -----
// The tab shows only while /api/research-assistant/status says it is on. Answers stay on the page, newest first,
// until it is reloaded; the last one goes along with the next question, so a follow-up like "and at home?" works.
const assistant = {
  status: null,
  entries: [],
  previous: null,
  error: null,
  busy: false,
  _signedIn: null,
  _sequence: 0,

  _headers(json = false) {
    const headers = json ? { 'Content-Type': 'application/json' } : {};
    const token = auth.getToken();
    if (token) headers.Authorization = 'Bearer ' + token;
    return headers;
  },

  async _post(path, body) {
    try {
      const response = await fetch(`/api/research-assistant/${path}`, { method: 'POST', headers: this._headers(true), body: JSON.stringify(body) });
      return { response, data: await response.json().catch(() => null) };
    } catch (e) {
      return { response: { ok: false, status: 0 }, data: null };
    }
  },

  async refresh() {
    const token = ++this._sequence;
    this._signedIn = auth.isLoggedIn();
    let status = { enabled: false };
    try {
      const response = await fetch('/api/research-assistant/status', { headers: this._headers() });
      if (response.ok) status = await response.json();
    } catch (e) { /* the tab stays hidden */ }
    if (token !== this._sequence) return;
    this.status = status;
    if (!status.signed_in) { this.entries = []; this.previous = null; }
    document.documentElement.dataset.assistant = status.enabled ? 'on' : 'off';
    this.render();
  },

  // Called whenever the page's sign-in state is redrawn: ask again only when it changed.
  onAuth() {
    if (this._signedIn !== null && auth.isLoggedIn() !== this._signedIn) this.refresh();
  },

  show() {
    this.error = null;
    this.render();
    return this.refresh();
  },

  async ask(question) {
    question = question.trim();
    if (!question || this.busy) return;
    this.busy = true;
    this.error = null;
    this.render(question);
    const { response, data } = await this._post('ask', { question, previous: this.previous });
    this.busy = false;
    if (response.ok && data) {
      this.entries.unshift({ question: data.question, calls: data.calls || [], answers: data.answers || [], picked: {} });
      this.previous = { question: data.question, calls: data.calls || [] };
      if (this.status && Number.isFinite(data.remaining)) this.status.remaining = data.remaining;
      this.render('', data.answers?.[0]?.headline);
      return;
    }
    this.error = assistantError(data, response.status);
    if (response.status === 401) return this.refresh();
    this.render(question);
  },

  async choose(entryIndex, cardIndex, optionIndex) {
    const entry = this.entries[entryIndex];
    const option = entry?.answers[cardIndex]?.options?.[optionIndex];
    const shown = entry?.calls[cardIndex];
    if (!option || !shown || this.busy) return;
    this.busy = true;
    this.error = null;
    this.render();
    const { response, data } = await this._post('choose', assistantChoice(shown, option));
    this.busy = false;
    if (response.ok && data?.answers?.length) {
      entry.answers.splice(cardIndex, 1, ...data.answers);
      entry.calls.splice(cardIndex, 1, ...(data.calls || []));
      entry.picked = { ...entry.picked, [option.value]: option.label };
      if (entryIndex === 0) this.previous = { question: entry.question, calls: entry.calls };
      this.render('', data.answers[0].headline);
      return;
    }
    this.error = assistantError(data, response.status);
    if (response.status === 401) return this.refresh();
    this.render();
  },

  // `draft` is put back in the box; `said` is read out to screen readers once an answer arrives.
  render(draft = null, said = '') {
    const form = document.getElementById('assistantForm');
    if (!form) return;
    const kept = draft ?? document.getElementById('raQuestion')?.value ?? '';
    form.innerHTML = renderAssistantAsk(this.status, this.error, this.busy);
    const input = document.getElementById('raQuestion');
    if (input) input.value = kept;
    // Examples only fill the box, so they show only while there is a box to fill (not at a limit).
    document.getElementById('assistantTry').hidden = !(input && !input.disabled && !this.entries.length);
    document.getElementById('assistantThread').innerHTML = this.entries.map(renderAssistantResult).join('');
    document.getElementById('assistantUpto').textContent = this.status?.data_up_to ? `Data up to ${this.status.data_up_to}` : '';
    if (said) document.getElementById('assistantSaid').textContent = said;
  },

  bind() {
    const view = document.getElementById('viewAssistant');
    document.getElementById('assistantTry').innerHTML = '<span>Try</span>'
      + ASSISTANT_EXAMPLES.map(q => `<button type="button" class="ra-chip" data-ra-example>${esc(q)}</button>`).join('');
    view.addEventListener('submit', event => {
      event.preventDefault();
      this.ask(document.getElementById('raQuestion')?.value || '');
    });
    view.addEventListener('click', event => {
      const target = event.target.closest('[data-ra-pick], [data-ra-example], [data-ra-fixtures], [data-ra-match], [data-ra-login]');
      if (!target) return;
      if (target.hasAttribute('data-ra-pick')) this.choose(...target.dataset.raPick.split(':').map(Number));
      else if (target.hasAttribute('data-ra-match')) app.openFixture(target.dataset.raMatch, target.dataset.raKickoff);
      else if (target.hasAttribute('data-ra-example')) {
        // An example fills the box; asking stays the member's own step.
        const input = document.getElementById('raQuestion');
        if (input && !input.disabled) { input.value = target.textContent; input.focus(); }
      } else if (target.hasAttribute('data-ra-fixtures')) app.switchTab('fixtures');
      else auth.showLoginModal();
    });
  },
};
window.spixAssistant = assistant;
assistant.bind();
assistant.refresh();

// ----- Bet tracker (D143 phase 4) -----
// The slip's "Follow these legs" switch. It shows only while /api/bets answers (404 while SPIX_BET_TRACKER is off).
// Turning it on follows the slip's legs as they are. If a leg is then added or removed before any kickoff, the bet is
// replaced (DELETE removes a bet whose matches have not started). Once a match has kicked off, or the slip is cleared,
// the slip lets go of the bet, which stays on the Tracked page.
const tracker = {
  enabled: false,
  telegram: false,
  bet: null,        // the bet the slip's switch follows, as the API returned it
  followed: '',     // the slip's legs it was made from
  busy: false,
  error: null,
  _signedIn: null,

  _headers(json = false) {
    const headers = json ? { 'Content-Type': 'application/json' } : {};
    const token = auth.getToken();
    if (token) headers.Authorization = 'Bearer ' + token;
    return headers;
  },

  async _call(method, path = '', body) {
    try {
      const response = await fetch('/api/bets' + path, { method, headers: this._headers(body !== undefined),
        body: body === undefined ? undefined : JSON.stringify(body) });
      return { response, data: await response.json().catch(() => null) };
    } catch (e) {
      return { response: { ok: false, status: 0 }, data: null };
    }
  },

  async refresh() {
    this._signedIn = auth.isLoggedIn();
    let enabled = false;
    let live = null;
    try {
      const response = await fetch('/api/bets?status=tracking', { headers: this._headers() });
      enabled = response.status !== 404;
      if (response.ok) live = (await response.json())?.bets || [];
    } catch (e) { /* stays hidden */ }
    let telegram = false;
    if (enabled && this._signedIn) {
      try {
        const response = await fetch('/api/telegram', { headers: this._headers() });
        if (response.ok) telegram = Boolean((await response.json())?.linked);
      } catch (e) { /* no Telegram wording */ }
    }
    this.enabled = enabled;
    this.telegram = telegram;
    if (!this._signedIn) { this.bet = null; this.followed = ''; }
    document.documentElement.dataset.tracker = enabled ? 'on' : 'off';
    this._count(live);
    this.renderSlip();
  },

  _count(live) {
    const el = document.getElementById('trackedCount');
    if (!el) return;
    el.textContent = live?.length ? String(live.length) : '';
    el.classList.toggle('hidden', !live?.length);
  },

  // ----- The Tracked page -----
  view: 'tracking',
  bets: null,
  selected: null,
  renaming: null,
  confirmStop: null,
  pageError: null,
  _timer: null,

  show() {
    this.renaming = null;
    this.confirmStop = null;
    return this.load();
  },

  async load() {
    clearTimeout(this._timer);
    if (!auth.isLoggedIn()) { this.bets = null; this.renderPage(); return; }
    const { response, data } = await this._call('GET', '');
    if (response.ok) { this.bets = data?.bets || []; this.pageError = null; }
    else if (response.status === 401) this.bets = null;
    else this.pageError = trackerError(data, response.status);
    this._count((this.bets || []).filter(b => b.status === 'tracking'));
    if (this.bet) this.bet = (this.bets || []).find(b => b.id === this.bet.id && b.status === 'tracking') || this.bet;
    this.renderPage();
    // Every 60 s while the page is open and a bet is still followed, the pace the tracker reads matches.
    if ((this.bets || []).some(b => b.status === 'tracking')) {
      this._timer = setTimeout(() => { if (appModule.currentTab === 'tracked' && !document.hidden && this.renaming === null) this.load(); else this._timer = null; }, 60000);
    }
  },

  _shown() {
    const bets = (this.bets || []).filter(b => (this.view === 'tracking' ? b.status === 'tracking' : b.status !== 'tracking'));
    return this.view === 'tracking' ? bets : bets.sort((a, b) => String(b.finished_at || b.updated_at).localeCompare(String(a.finished_at || a.updated_at)));
  },

  renderPage() {
    const body = document.getElementById('trackedBody');
    if (!body) return;
    document.querySelectorAll('[data-tk-view]').forEach(tab => tab.setAttribute('aria-selected', String(tab.dataset.tkView === this.view)));
    const live = (this.bets || []).filter(b => b.status === 'tracking').length;
    document.getElementById('trackedTabLive').textContent = live ? `Live · ${live}` : 'Live';
    const error = this.pageError ? `<p class="tk-error" role="alert">${esc(this.pageError.message)}</p>` : '';
    if (this.bets === null) { body.innerHTML = error + renderTrackerEmpty(this.view, auth.isLoggedIn()); return; }
    const bets = this._shown();
    if (!bets.length) { body.innerHTML = error + renderTrackerEmpty(this.view, true); return; }
    if (!bets.some(b => b.id === this.selected)) this.selected = bets[0].id;
    const options = { telegram: this.telegram, renaming: this.renaming, confirmStop: this.confirmStop };
    const chosen = bets.find(b => b.id === this.selected);
    // Desktop: the list beside the chosen bet and its updates. Phone: every bet open, one under the other.
    body.innerHTML = error
      + `<div class="tk-split"><nav class="tk-list" aria-label="Bets">${renderTrackerList(bets, this.selected)}</nav>`
      + `<div class="tk-detail">${renderTrackerDetail(chosen, options)}</div></div>`
      + `<div class="tk-stack">${bets.map(b => renderTrackerBet(b, options)).join('')}</div>`;
    const input = body.querySelector('.tk-rename input');
    if (input && input.getClientRects().length) input.focus();
    else body.querySelectorAll('.tk-rename input').forEach(i => { if (i.getClientRects().length) i.focus(); });
  },

  async _patch(id, change) {
    const { response, data } = await this._call('PATCH', `/${id}`, change);
    if (!response.ok) this.pageError = trackerError(data, response.status);
    await this.load();
  },

  async stop(id) {
    this.confirmStop = null;
    const { response, data } = await this._call('DELETE', `/${id}`);
    if (!response.ok && response.status !== 404) this.pageError = trackerError(data, response.status);
    if (this.bet?.id === id) { this.bet = null; this.followed = ''; this.renderSlip(); }
    await this.load();
  },

  bindPage() {
    const view = document.getElementById('viewTracked');
    if (!view) return;
    view.addEventListener('click', event => {
      const t = event.target.closest('[data-tk-view], [data-tk-select], [data-tk-rename], [data-tk-mute], [data-tk-stop], [data-tk-stop-yes], [data-tk-stop-no], [data-tk-login]');
      if (!t) return;
      const id = key => Number(t.dataset[key]);
      if (t.dataset.tkView) { this.view = t.dataset.tkView; this.confirmStop = null; this.renaming = null; this.renderPage(); }
      else if (t.dataset.tkSelect) { this.selected = id('tkSelect'); this.confirmStop = null; this.renaming = null; this.renderPage(); }
      else if (t.dataset.tkRename) { this.renaming = id('tkRename'); this.confirmStop = null; this.renderPage(); }
      else if (t.dataset.tkMute) this._patch(id('tkMute'), { muted: t.getAttribute('aria-pressed') !== 'true' });
      else if (t.dataset.tkStopYes) this.stop(id('tkStopYes'));
      else if (t.dataset.tkStop) { this.confirmStop = id('tkStop'); this.renaming = null; this.renderPage(); }
      else if (t.hasAttribute('data-tk-stop-no')) { this.confirmStop = null; this.renderPage(); }
      else auth.showLoginModal();
    });
    view.addEventListener('submit', event => {
      const form = event.target.closest('[data-tk-rename-form]');
      if (!form) return;
      event.preventDefault();
      const betId = Number(form.dataset.tkRenameForm);
      const bet = (this.bets || []).find(b => b.id === betId);
      const name = form.querySelector('input').value.trim() || trackerDefaultName((bet?.legs || []).map(l => l.kickoff));
      this.renaming = null;
      this._patch(betId, { name });
    });
    view.addEventListener('keydown', event => {
      if (event.key === 'Escape' && (this.renaming !== null || this.confirmStop !== null)) { this.renaming = null; this.confirmStop = null; this.renderPage(); }
    });
  },

  onAuth() {
    if (this._signedIn !== null && auth.isLoggedIn() !== this._signedIn) {
      this.refresh();
      if (appModule.currentTab === 'tracked') this.load();
    }
  },

  _slipKey(legs) { return legs ? JSON.stringify(legs.map(l => [l.event_id, l.market, l.side, l.line])) : ''; },
  _started(bet) { return (bet?.legs || []).some(l => l.state !== 'waiting' || Date.parse(l.kickoff) <= Date.now()); },

  async follow() {
    if (!auth.isLoggedIn()) { auth.showLoginModal(); return; }
    const legs = trackerSlipLegs(slip.legs);
    if (!legs || this.busy) return;
    this.busy = true;
    this.error = null;
    this.renderSlip();
    const name = trackerDefaultName(legs.map(l => l.kickoff));
    const { response, data } = await this._call('POST', '', { name, legs });
    this.busy = false;
    if (response.ok && data?.id != null) {
      this.bet = data;
      this.followed = this._slipKey(legs);
    } else {
      this.error = trackerError(data, response.status);
      if (response.status === 401) auth.showLoginModal();
    }
    this.renderSlip();
  },

  async unfollow() {
    if (!this.bet || this.busy) return;
    this.busy = true;
    this.error = null;
    this.renderSlip();
    const { response, data } = await this._call('DELETE', `/${this.bet.id}`);
    this.busy = false;
    if (response.ok || response.status === 404) { this.bet = null; this.followed = ''; }
    else this.error = trackerError(data, response.status);
    this.renderSlip();
  },

  async rename(value) {
    if (!this.bet) return;
    const legs = this.bet.legs || [];
    const name = value.trim() || trackerDefaultName(legs.map(l => l.kickoff));
    if (name === this.bet.name) return;
    const { response, data } = await this._call('PATCH', `/${this.bet.id}`, { name });
    if (response.ok && data?.id != null) this.bet = data;
    else this.error = trackerError(data, response.status);
    this.renderSlip();
  },

  // The slip changed: replace an unstarted bet with the new legs, or let a started one go.
  async onSlipChange() {
    if (!this.enabled) return;
    if (!this.bet || this.busy) { this.renderSlip(); return; }
    const legs = trackerSlipLegs(slip.legs);
    if (this._slipKey(legs) === this.followed) { this.renderSlip(); return; }
    // An emptied slip (the bet placed, the slip cleared) or a started bet: the slip lets go and the bet stays followed.
    if (!legs || this._started(this.bet)) { this.bet = null; this.followed = ''; this.renderSlip(); return; }
    const name = this.bet.name;
    await this.unfollow();
    if (this.bet) return;
    this.busy = true;
    this.renderSlip();
    const { response, data } = await this._call('POST', '', { name, legs });
    this.busy = false;
    if (response.ok && data?.id != null) { this.bet = data; this.followed = this._slipKey(legs); }
    else this.error = trackerError(data, response.status);
    this.renderSlip();
  },

  renderSlip() {
    const el = document.getElementById('trackerSlip');
    if (!el) return;
    const show = this.enabled && slip.legs.length > 0;
    el.classList.toggle('hidden', !show);
    if (!show) { el.innerHTML = ''; return; }
    const typing = document.activeElement?.id === 'trackerName' ? document.activeElement.value : null;
    const blocked = !this.bet && !trackerSlipLegs(slip.legs) ? 'old' : null;
    el.innerHTML = trackerSlipRow({ on: Boolean(this.bet), bet: this.bet, telegram: this.telegram, busy: this.busy, error: this.error, blocked });
    el.classList.toggle('on', Boolean(this.bet));
    if (typing !== null) {
      const input = document.getElementById('trackerName');
      if (input) { input.value = typing; input.focus(); }
    }
  },

  bind() {
    const el = document.getElementById('trackerSlip');
    if (!el) return;
    el.addEventListener('click', event => {
      if (event.target.closest('[data-tk-switch]')) { if (this.bet) this.unfollow(); else this.follow(); }
      else if (event.target.closest('[data-tk-open]') && document.getElementById('viewTracked')) { if (slip.open) slip.toggle(); app.switchTab('tracked'); }
    });
    el.addEventListener('change', event => { if (event.target.id === 'trackerName') this.rename(event.target.value); });
    el.addEventListener('keydown', event => { if (event.target.id === 'trackerName' && event.key === 'Enter') event.target.blur(); });
  },
};
window.spixTracker = tracker;
tracker.bind();
tracker.bindPage();
tracker.refresh();

document.getElementById('slipStake').addEventListener('input', () => slip._calcPayout());
slip._render();
slip._update();

// ----- App Module -----
const appModule = {
  LEAGUES: [
    { id: 'EPL', name: 'Premier League', color: '#3D195B', logo: '/static/league-logos/39.png' },
    { id: 'LaLiga', name: 'La Liga', color: '#EE8707', logo: '/static/league-logos/140.png' },
    { id: 'SerieA', name: 'Serie A', color: '#024494', logo: '/static/league-logos/135.png' },
    { id: 'Bundesliga', name: 'Bundesliga', color: '#D20515', logo: '/static/league-logos/78.png' },
    { id: 'Ligue1', name: 'Ligue 1', color: '#DAE025', logo: '/static/league-logos/61.png' },
    { id: 'Championship', name: 'Championship', color: '#1D4ED8', logo: '/static/league-logos/40.png' },
    { id: 'SuperLig', name: 'Süper Lig', color: '#E30A17', logo: '/static/league-logos/203.png' },
    { id: 'Eredivisie', name: 'Eredivisie', color: '#F97316', logo: '/static/league-logos/88.png' },
    { id: 'PrimeiraLiga', name: 'Primeira Liga', color: '#15803D', logo: '/static/league-logos/94.png' },
    { id: 'BelgianProLeague', name: 'Jupiler Pro League', color: '#EAB308', logo: '/static/league-logos/144.png' },
    { id: 'UCL', name: 'Champions League', color: '#001489', logo: '/static/league-logos/2.png' },
    { id: 'UEL', name: 'Europa League', color: '#F97316', logo: '/static/league-logos/3.png' },
    { id: 'UECL', name: 'Conference League', color: '#22C55E', logo: '/static/league-logos/848.png' },
  ],

  FIXTURES: [
    { id: 1, league: 'epl', home: 'Arsenal', away: 'Chelsea', time: '20:00', pick: 'Over 2.5 Goals', odds: 1.87, edge: 8.5, conf: 'high',
      markets: {
        goals: [ { pick: 'Over 2.5', odds: 1.87, edge: 8.5, conf: 'high', proj: '2.94 expected goals', rec: true }, { pick: 'Under 2.5', odds: 2.00, edge: -8.5, conf: 'low', proj: '' } ],
        btts: [ { pick: 'BTTS Yes', odds: 1.75, edge: 6.1, conf: 'high', proj: '73% model prob', rec: true }, { pick: 'BTTS No', odds: 2.10, edge: -6.1, conf: 'low', proj: '' } ],
        corners: [ { pick: 'Over 9.5', odds: 1.91, edge: 5.3, conf: 'med', proj: '10.2 expected', rec: false }, { pick: 'Under 9.5', odds: 1.92, edge: -5.3, conf: 'low', proj: '' } ],
        moneyline: [ { pick: 'Arsenal', odds: 2.10, edge: 4.2, conf: 'med', proj: 'Home 48%', rec: false }, { pick: 'Draw', odds: 3.40, edge: -2.1, conf: 'low', proj: 'Draw 27%' }, { pick: 'Chelsea', odds: 3.50, edge: -1.9, conf: 'low', proj: 'Away 25%' } ],
      }
    },
    { id: 2, league: 'laliga', home: 'Barcelona', away: 'Atletico', time: '21:00', pick: 'Over 9.5 Corners', odds: 1.91, edge: 7.2, conf: 'high',
      markets: {
        goals: [ { pick: 'Over 2.5', odds: 1.72, edge: 3.1, conf: 'med', proj: '2.61 expected', rec: false }, { pick: 'Under 2.5', odds: 2.15, edge: -3.1, conf: 'low', proj: '' } ],
        corners: [ { pick: 'Over 9.5', odds: 1.91, edge: 7.2, conf: 'high', proj: '10.8 expected', rec: true }, { pick: 'Under 9.5', odds: 1.91, edge: -7.2, conf: 'low', proj: '' } ],
        btts: [ { pick: 'BTTS Yes', odds: 1.80, edge: 2.1, conf: 'med', proj: '62% model prob', rec: false } ],
        moneyline: [ { pick: 'Barcelona', odds: 1.95, edge: 5.5, conf: 'high', proj: 'Home 51%', rec: true }, { pick: 'Draw', odds: 3.50, edge: -1.0, conf: 'low', proj: 'Draw 26%' }, { pick: 'Atletico', odds: 4.10, edge: -4.0, conf: 'low', proj: 'Away 23%' } ],
      }
    },
    { id: 3, league: 'bundesliga', home: 'Bayern', away: 'Dortmund', time: '18:30', pick: 'BTTS Yes', odds: 1.72, edge: 5.2, conf: 'med',
      markets: {
        goals: [ { pick: 'Over 3.5', odds: 1.85, edge: 6.4, conf: 'high', proj: '3.82 expected', rec: true }, { pick: 'Under 3.5', odds: 2.00, edge: -6.4, conf: 'low', proj: '' } ],
        btts: [ { pick: 'BTTS Yes', odds: 1.72, edge: 5.2, conf: 'med', proj: '68% model prob', rec: true }, { pick: 'BTTS No', odds: 2.20, edge: -5.2, conf: 'low', proj: '' } ],
        corners: [ { pick: 'Over 10.5', odds: 1.95, edge: 3.8, conf: 'med', proj: '11.1 expected', rec: false } ],
        moneyline: [ { pick: 'Bayern', odds: 1.60, edge: 7.2, conf: 'high', proj: 'Home 62%', rec: true }, { pick: 'Draw', odds: 4.20, edge: -2.0, conf: 'low', proj: 'Draw 20%' }, { pick: 'Dortmund', odds: 5.50, edge: -3.5, conf: 'low', proj: 'Away 18%' } ],
      }
    },
    { id: 4, league: 'seriea', home: 'Juventus', away: 'AC Milan', time: '20:45', pick: 'Under 3.5 Cards', odds: 2.05, edge: 9.1, conf: 'high',
      markets: {
        cards: [ { pick: 'Under 3.5 Cards', odds: 2.05, edge: 9.1, conf: 'high', proj: '2.8 expected', rec: true }, { pick: 'Over 3.5 Cards', odds: 1.80, edge: -9.1, conf: 'low', proj: '' } ],
        goals: [ { pick: 'Under 2.5', odds: 1.95, edge: 4.2, conf: 'med', proj: '2.1 expected', rec: false }, { pick: 'Over 2.5', odds: 1.90, edge: -4.2, conf: 'low', proj: '' } ],
        btts: [ { pick: 'BTTS No', odds: 2.00, edge: 3.5, conf: 'med', proj: '55% no prob', rec: false } ],
        moneyline: [ { pick: 'Juventus', odds: 2.30, edge: 2.8, conf: 'med', proj: 'Home 43%', rec: false }, { pick: 'Draw', odds: 3.20, edge: 1.5, conf: 'med', proj: 'Draw 31%' }, { pick: 'AC Milan', odds: 3.10, edge: -4.2, conf: 'low', proj: 'Away 26%' } ],
      }
    },
    { id: 5, league: 'ligue1', home: 'PSG', away: 'Marseille', time: '21:00', pick: 'PSG -1.5', odds: 2.20, edge: 4.8, conf: 'med',
      markets: {
        moneyline: [ { pick: 'PSG', odds: 1.50, edge: 6.1, conf: 'high', proj: 'Home 67%', rec: true }, { pick: 'Draw', odds: 4.50, edge: -3.2, conf: 'low', proj: 'Draw 18%' }, { pick: 'Marseille', odds: 6.00, edge: -4.0, conf: 'low', proj: 'Away 15%' } ],
        goals: [ { pick: 'Over 2.5', odds: 1.65, edge: 7.3, conf: 'high', proj: '3.1 expected', rec: true }, { pick: 'Under 2.5', odds: 2.30, edge: -7.3, conf: 'low', proj: '' } ],
        btts: [ { pick: 'BTTS Yes', odds: 1.90, edge: 3.1, conf: 'med', proj: '61% model prob', rec: false } ],
        corners: [ { pick: 'Over 9.5', odds: 1.88, edge: 4.5, conf: 'med', proj: '10.4 expected', rec: false } ],
      }
    },
    { id: 6, league: 'ucl', home: 'Real Madrid', away: 'Man City', time: '20:00', pick: 'Over 2.5 Goals', odds: 1.75, edge: 6.8, conf: 'high',
      markets: {
        goals: [ { pick: 'Over 2.5', odds: 1.75, edge: 6.8, conf: 'high', proj: '3.2 expected', rec: true }, { pick: 'Under 2.5', odds: 2.10, edge: -6.8, conf: 'low', proj: '' } ],
        btts: [ { pick: 'BTTS Yes', odds: 1.70, edge: 8.2, conf: 'high', proj: '76% model prob', rec: true }, { pick: 'BTTS No', odds: 2.25, edge: -8.2, conf: 'low', proj: '' } ],
        corners: [ { pick: 'Over 10.5', odds: 1.93, edge: 4.1, conf: 'med', proj: '11.3 expected', rec: false } ],
        moneyline: [ { pick: 'Real Madrid', odds: 2.40, edge: 3.5, conf: 'med', proj: 'Home 42%', rec: false }, { pick: 'Draw', odds: 3.30, edge: 1.2, conf: 'med', proj: 'Draw 30%' }, { pick: 'Man City', odds: 3.00, edge: -4.5, conf: 'low', proj: 'Away 28%' } ],
      }
    },
  ],

  currentTab: 'fixtures',
  currentMatch: null,
  currentMarketTab: 'goals',
  activeLeague: 'all',
  activeDate: 0,
  fixtures: [],
  bestBets: [],
  fixtureIndex: {},
  matchReadSource: 'loading',
  initialized: false,
  _requestId: 0,
  _matchReadPollTimer: null,
  _lastMatchReadPollAt: 0,

  async init() {
    if (!this.initialized) {
      this._buildDateStrips();
      this._buildLeagueFilters();
      this._initFixtureSearch();
      this._installMatchReadPolling();
      this.initialized = true;
      // D132: the board's content stays hidden through the first load, so an empty board never shows for the 300 ms
      // before the cover; the cover brings it back as it fades, or at once when the load beats it.
      this._initialLoad = this._loadMatchday();
      if (window.spixCover) {
        document.body.classList.add('ld-hold');
        window.spixCover(this._initialLoad, {label: "Getting today's matches ready", logo: document.querySelector('.logo-word')?.outerHTML || '',
          onReveal: () => document.body.classList.remove('ld-hold')});
      }
    }
    return this._initialLoad;
  },

  _installMatchReadPolling() {
    // The worker updates persisted cards; the browser only polls the read-only
    // delivery API. Avoid a web socket/model call and avoid repeatedly hitting
    // the local legacy-preview fallback if the published board is unavailable.
    if (this._matchReadPollTimer || !window.setInterval) return;
    const poll = () => {
      if (document.visibilityState === 'hidden' || router.state?.page !== 'app') return;
      if (!['published', 'not-published', 'schedule', 'unavailable'].includes(this.matchReadSource)) return;
      this._lastMatchReadPollAt = Date.now();
      this._loadMatchday({ background: true });
    };
    this._matchReadPollTimer = window.setInterval(poll, 90 * 1000);
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState !== 'visible') return;
      // A user returning after a worker release should not need a manual
      // refresh, while a quick tab switch should not trigger duplicate calls.
      if (Date.now() - this._lastMatchReadPollAt >= 30 * 1000) poll();
    });
  },

  switchTab(tab) {
    const restored = this._restoringRoute;
    this._restoringRoute = null;
    const fromBoard = tab === 'match' && router.state?.page === 'app'
      && ['fixtures', 'best-bets'].includes(router.state.tab);
    router.go('app', tab, restored);
    if (fromBoard && !restored) {
      router.state.fromBoard = true;
      router.remember();
    }
  },

  // Today and the next 6 days in the reader's own calendar, as timetable weeks (D145): large dates under week names.
  _buildDateStrips() {
    const today = new Date();
    const days = Array.from({ length: 7 }, (_, i) => {
      const d = new Date(today);
      d.setDate(today.getDate() + i);
      return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
    });
    ['dateStrip','bestBetsDateStrip'].forEach(id => {
      const strip = document.getElementById(id);
      if (!strip) return;
      strip.innerHTML = ttStrip(days, days[0], (day, cell) => {
        const i = days.indexOf(day), on = i === this.activeDate;
        return `<button type="button" class="date-chip tt-day${on ? ' active' : ''}" data-date-offset="${i}" aria-pressed="${on}" aria-label="${cell.label}">${cell.html}</button>`;
      });
      strip.onclick = event => {
        const btn = event.target.closest('[data-date-offset]');
        if (btn) this._setActiveDate(Number(btn.dataset.dateOffset));
      };
    });
  },

  _setActiveDate(offset) {
    if (this.activeDate === offset) return;
    this.activeDate = offset;
    this._syncDateChips();
    return this._loadMatchday();
  },

  _syncDateChips() {
    document.querySelectorAll('.date-chip').forEach(btn => {
      btn.classList.toggle('active', Number(btn.dataset.dateOffset) === this.activeDate);
      btn.setAttribute('aria-pressed', String(Number(btn.dataset.dateOffset) === this.activeDate));
    });
    // Keep the chosen day in view on a phone: the strip scrolls, never the page.
    document.querySelectorAll('.date-strip').forEach(strip => {
      const on = strip.querySelector('.date-chip.active');
      if (!on || strip.scrollWidth <= strip.clientWidth) return;
      const left = on.getBoundingClientRect().left - strip.getBoundingClientRect().left + strip.scrollLeft;
      strip.scrollLeft = left - (strip.clientWidth - on.offsetWidth) / 2;
    });
  },

  // The fixture search (D126). The next 7 days' schedule loads once, when the box is first used, and is kept for
  // 10 minutes (1 minute when a day failed to load); the 90 s board refresh never touches it.
  _fixtureSearchCache: null,
  _fixtureSearchLoad: null,

  async _fixtureSearchRows() {
    const cache = this._fixtureSearchCache;
    if (cache && Date.now() - cache.at < cache.keep) return cache.rows;
    this._fixtureSearchLoad ??= Promise.allSettled(Array.from({ length: 7 }, async (_, offset) => {
      const response = await fetch(`/api/match-reads/schedule/${this._selectedDateISO(offset)}`);
      if (!response.ok) throw new Error(`Fixture schedule ${response.status}`);
      const payload = await response.json();
      return Array.isArray(payload.fixtures) ? payload.fixtures : [];
    })).then(results => {
      const loaded = results.filter(result => result.status === 'fulfilled');
      if (!loaded.length) throw new Error('The matches could not be loaded. Please try again shortly.');
      const rows = [...new Map(loaded.flatMap(result => result.value)
        .map(row => [String(row?.fixture?.event_id), row])).values()];
      const keep = (loaded.length === results.length ? 10 : 1) * 60 * 1000;
      this._fixtureSearchCache = { at: Date.now(), keep, rows };
      return rows;
    }).finally(() => { this._fixtureSearchLoad = null; });
    return this._fixtureSearchLoad;
  },

  _initFixtureSearch() {
    const input = document.getElementById('fixtureSearchInput');
    const list = document.getElementById('fixtureSearchResults');
    const status = document.getElementById('fixtureSearchStatus');
    if (!input || !list) return;
    let hits = [], active = 0, query = '', timer = null;
    const shown = () => Math.min(hits.length, FIXTURE_SEARCH_SHOWN);
    const close = () => {
      list.hidden = true;
      input.setAttribute('aria-expanded', 'false');
      input.removeAttribute('aria-activedescendant');
    };
    const show = html => {
      list.innerHTML = html;
      list.hidden = false;
      input.setAttribute('aria-expanded', 'true');
    };
    const paint = () => {
      show(renderFixtureSearch(hits, query, { active }));
      if (shown()) input.setAttribute('aria-activedescendant', `fixtureSearchOption${active}`);
      else input.removeAttribute('aria-activedescendant');
    };
    const run = async () => {
      query = input.value;
      if (!query.trim()) { hits = []; close(); if (status) status.textContent = ''; return; }
      if (!this._fixtureSearchCache) show('<p class="fx-empty">Loading the next 7 days of matches…</p>');
      let rows;
      try {
        rows = await this._fixtureSearchRows();
      } catch (error) {
        if (input.value === query) show(`<p class="fx-empty">${esc(error.message)}</p>`);
        return;
      }
      if (input.value !== query) return;
      hits = fixtureSearch(rows, query, this.LEAGUES);
      active = 0;
      paint();
      if (status) status.textContent = hits.length ? `${pluralise(hits.length, 'match', 'matches')} found` : 'No match found';
    };
    const pick = hit => {
      if (!hit) return;
      input.value = '';
      hits = [];
      close();
      input.blur();
      this._openSearchResult(hit);
    };
    input.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(run, 120); });
    input.addEventListener('focus', () => { if (input.value.trim()) run(); });
    input.addEventListener('blur', close);
    input.addEventListener('keydown', event => {
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
        if (list.hidden || !shown()) return;
        event.preventDefault();
        active = (active + (event.key === 'ArrowDown' ? 1 : shown() - 1)) % shown();
        paint();
        document.getElementById(`fixtureSearchOption${active}`)?.scrollIntoView({ block: 'nearest' });
      } else if (event.key === 'Enter') {
        if (list.hidden || !shown()) return;
        event.preventDefault();
        pick(hits[active]);
      } else if (event.key === 'Escape' && !list.hidden) {
        event.preventDefault();
        close();
      }
    });
    // Keep the focus in the box while a result is pressed, so the list does not close before the click lands.
    list.addEventListener('mousedown', event => event.preventDefault());
    list.addEventListener('click', event => {
      const option = event.target.closest('.fx-row');
      if (option) pick(hits[Number(option.dataset.index)]);
    });
  },

  // A picked result: the board moves to its day and league in one load. A match with a Match Read opens as
  // "View match" does; one without is scrolled to and outlined for a moment.
  async _openSearchResult(hit) {
    const offset = boardDayOffset(hit.kickoff);
    const chip = [...document.querySelectorAll('#leagueFilters .league-chip')].find(btn => btn.dataset.league === hit.league)
      || document.querySelector('#leagueFilters .league-all');
    const dayChanged = offset !== null && offset !== this.activeDate;
    const leagueChanged = Boolean(chip) && chip.dataset.league !== this.activeLeague;
    if (dayChanged) {
      this.activeDate = offset;
      this._syncDateChips();
    }
    if (leagueChanged) {
      this.activeLeague = chip.dataset.league;
      this._syncLeagueChips(chip);
      this._revealLeague(chip);
    }
    if (dayChanged || leagueChanged) await this._loadMatchday();
    const fixture = this.fixtures.find(f => String(f.id) === hit.id);
    if (fixture && !fixture.isScheduleOnly && !fixture.afterKickoff) {
      this._showMatch(fixture.id);
      return;
    }
    const card = [...document.querySelectorAll('#fixturesContainer [data-fixture-id]')].find(el => el.dataset.fixtureId === hit.id);
    if (!card) return;
    card.classList.add('fx-found');
    const still = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    card.scrollIntoView({ block: 'center', behavior: still ? 'auto' : 'smooth' });
    setTimeout(() => card.classList.remove('fx-found'), 2400);
  },

  // Opens a match page from outside the board (the Research Assistant's next match, D96): the match's day first,
  // then the match. A match the board cannot show (another league chosen, or past its week) leaves the board open.
  async openFixture(eventId, kickoff) {
    this.switchTab('fixtures');
    await this.init();
    const offset = boardDayOffset(kickoff);
    if (offset !== null) await this._setActiveDate(offset);
    this._showMatch(eventId);
  },

  _buildLeagueFilters() {
    const filters = document.getElementById('leagueFilters');
    if (!filters) return;
    this._leagueResizeObserver?.disconnect();
    filters.innerHTML = `
      <button class="league-chip league-all" data-league="all" aria-label="All leagues">All leagues</button>
      <button class="league-chip league-live hidden" data-league="live" aria-label="Matches that have started">Live</button>
      <div class="league-scroll-wrap">
        <div class="league-viewport" id="leagueViewport">
          <div class="league-scroll-content">
            ${this.LEAGUES.map(league => `<button class="league-chip" data-league="${esc(league.id)}">
              <span class="league-logo" aria-hidden="true"><img src="${esc(league.logo)}" width="20" height="20" alt="" decoding="async" draggable="false"></span>
              <span>${esc(league.name)}</span>
            </button>`).join('')}
            <span class="league-selected-line" aria-hidden="true"></span>
          </div>
        </div>
      </div>
      <div class="league-scroll-controls hidden">
        <button class="league-scroll-button league-scroll-prev" aria-label="Scroll to earlier leagues" aria-controls="leagueViewport">
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M10 3L5 8l5 5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </button>
        <button class="league-scroll-button league-scroll-next" aria-label="Scroll to more leagues" aria-controls="leagueViewport">
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M6 3l5 5-5 5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </button>
      </div>`;
    filters.querySelectorAll('.league-chip').forEach(button => {
      button.setAttribute('aria-controls', 'fixturesContainer');
      button.addEventListener('click', () => {
        const changed = this.activeLeague !== button.dataset.league;
        this.activeLeague = button.dataset.league;
        this._syncLeagueChips(button);
        this._revealLeague(button);
        if (changed) this._loadMatchday();
      });
    });
    filters.querySelectorAll('.league-logo img').forEach(img => {
      img.addEventListener('error', () => { img.parentElement.style.visibility = 'hidden'; }, { once: true });
    });
    const viewport = filters.querySelector('.league-viewport');
    viewport.addEventListener('scroll', () => this._queueLeagueRailUpdate(), { passive: true });
    filters.querySelector('.league-scroll-prev').onclick = () => this._scrollLeagues(-1);
    filters.querySelector('.league-scroll-next').onclick = () => this._scrollLeagues(1);
    // Toolbar arrows move focus; Enter/Space activate the focused filter.
    // Browsing league names alone does not trigger a stream of data requests.
    filters.onkeydown = event => {
      const button = event.target.closest('.league-chip');
      if (!button || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      const buttons = [...filters.querySelectorAll('.league-chip:not(.hidden)')];
      const current = buttons.indexOf(button);
      const index = event.key === 'Home' ? 0 : event.key === 'End' ? buttons.length - 1
        : Math.max(0, Math.min(buttons.length - 1, current + (event.key === 'ArrowRight' ? 1 : -1)));
      buttons.forEach(item => { item.tabIndex = item === buttons[index] ? 0 : -1; });
      buttons[index].focus({ preventScroll: true });
      this._revealLeague(buttons[index]);
    };
    this._syncLeagueChips([...filters.querySelectorAll('.league-chip')]
      .find(button => button.dataset.league === this.activeLeague) || filters.querySelector('.league-all'));
    if (window.ResizeObserver) {
      this._leagueResizeObserver = new ResizeObserver(() => this._queueLeagueRailUpdate());
      this._leagueResizeObserver.observe(viewport);
      this._leagueResizeObserver.observe(filters.querySelector('.league-scroll-content'));
    }
    document.fonts?.ready.then(() => this._queueLeagueRailUpdate());
  },

  _syncLiveChip(count) {
    const chip = document.querySelector('#leagueFilters .league-live');
    if (!chip) return;
    chip.classList.toggle('hidden', !count);
    chip.closest('#leagueFilters').classList.toggle('has-live', Boolean(count));
    this._queueLeagueRailUpdate();
  },

  // D165: the leagues playing on the chosen day come first, with how many matches they have. Without counts
  // (the schedule did not load, or nobody plays) every league keeps its usual place.
  _syncLeagueDay(counts) {
    const content = document.querySelector('#leagueFilters .league-scroll-content');
    if (!content) return;
    const chips = new Map([...content.querySelectorAll('.league-chip')].map(chip => [chip.dataset.league, chip]));
    const { playing, rest } = leagueDayOrder(this.LEAGUES.map(league => league.id), counts);
    const key = playing.map(id => `${id}:${counts[id]}`).join();
    if (key === this._leagueDayKey && content.dataset.day === key) return;
    const reordered = String(this._leagueDayKey || '').replace(/:\d+/g, '') !== playing.join();
    this._leagueDayKey = content.dataset.day = key;
    const focused = content.contains(document.activeElement) ? document.activeElement : null;
    content.querySelectorAll('.league-day-count, .league-day-gap').forEach(node => node.remove());
    content.classList.toggle('has-day', playing.length > 0);
    const line = content.querySelector('.league-selected-line');
    [...playing, ...rest].forEach(id => {
      const chip = chips.get(id);
      chip.classList.toggle('is-playing', playing.includes(id));
      if (playing.includes(id)) {
        chip.insertAdjacentHTML('beforeend', `<span class="league-day-count"><span aria-hidden="true">${counts[id]}</span><span class="sr-only">, ${pluralise(counts[id], 'match', 'matches')}</span></span>`);
      } else if (playing.length && id === rest[0]) {
        line.insertAdjacentHTML('beforebegin', '<span class="league-day-gap" aria-hidden="true"></span>');
      }
      content.insertBefore(chip, line);
    });
    focused?.focus({ preventScroll: true });
    if (reordered) {
      const active = content.querySelector('.league-chip.active');
      if (active) this._revealLeague(active);
      else document.getElementById('leagueViewport').scrollLeft = 0;
    }
    this._queueLeagueRailUpdate();
  },

  _syncLeagueChips(activeBtn) {
    document.querySelectorAll('#leagueFilters .league-chip').forEach(button => {
      const active = button === activeBtn;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', String(active));
      button.tabIndex = active ? 0 : -1;
    });
    this._queueLeagueRailUpdate();
  },

  _queueLeagueRailUpdate() {
    if (this._leagueRailFrame) return;
    this._leagueRailFrame = requestAnimationFrame(() => {
      this._leagueRailFrame = 0;
      this._updateLeagueRail();
    });
  },

  _updateLeagueRail() {
    const filters = document.getElementById('leagueFilters');
    const viewport = filters?.querySelector('.league-viewport');
    if (!viewport?.clientWidth) return;
    const controls = filters.querySelector('.league-scroll-controls');
    const gap = parseFloat(getComputedStyle(filters).columnGap) || 0;
    // Measure the space available without arrows to avoid making their own
    // width create a permanent overflow state at a breakpoint.
    const available = viewport.clientWidth + controls.offsetWidth + (controls.offsetWidth ? gap : 0);
    const overflow = viewport.scrollWidth > available + 1;
    controls.classList.toggle('hidden', !overflow);
    const maxScroll = viewport.scrollWidth - viewport.clientWidth;
    const atStart = viewport.scrollLeft <= 2;
    const atEnd = viewport.scrollLeft >= maxScroll - 2;
    filters.classList.toggle('can-scroll-left', overflow && !atStart);
    filters.classList.toggle('can-scroll-right', overflow && !atEnd);
    filters.querySelector('.league-scroll-prev').disabled = !overflow || atStart;
    filters.querySelector('.league-scroll-next').disabled = !overflow || atEnd;
    const active = filters.querySelector('.league-scroll-content .league-chip.active');
    const line = filters.querySelector('.league-selected-line');
    line.style.opacity = active ? '1' : '0';
    if (active) line.style.transform = `translateX(${active.offsetLeft}px) scaleX(${active.offsetWidth})`;
  },

  _revealLeague(button) {
    const viewport = document.getElementById('leagueViewport');
    if (!viewport) return;
    const behavior = ui.reducedMotion.matches ? 'instant' : 'smooth';
    if (['all', 'live'].includes(button.dataset.league)) { viewport.scrollTo({ left: 0, behavior }); return; }
    const target = button.getBoundingClientRect(), windowRect = viewport.getBoundingClientRect();
    if (target.left < windowRect.left + 12) viewport.scrollBy({ left: target.left - windowRect.left - 12, behavior });
    else if (target.right > windowRect.right - 12) viewport.scrollBy({ left: target.right - windowRect.right + 12, behavior });
  },

  _scrollLeagues(direction) {
    const viewport = document.getElementById('leagueViewport');
    if (!viewport) return;
    viewport.scrollBy({ left: direction * Math.max(140, viewport.clientWidth * .7),
      behavior: ui.reducedMotion.matches ? 'instant' : 'smooth' });
  },

  _selectedDateISO(offset = this.activeDate) {
    const selected = new Date();
    // Midday avoids DST and UTC-boundary surprises when a user selects a date.
    selected.setHours(12, 0, 0, 0);
    selected.setDate(selected.getDate() + offset);
    const year = selected.getFullYear();
    const month = String(selected.getMonth() + 1).padStart(2, '0');
    const day = String(selected.getDate()).padStart(2, '0');
    return `${year}-${month}-${day}`;
  },

  _formatFixtureTime(kickoff) {
    if (!kickoff) return 'Time TBC';
    const timestamp = new Date(kickoff);
    if (Number.isNaN(timestamp.getTime())) return 'Time TBC';
    return timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
  },

  _formatMarketPick(result) {
    const decision = result.decision || {};
    const quote = decision.quote || {};
    if (decision.status !== 'recommended' || !quote.side) return 'No qualified bet';

    const side = String(quote.side).replace(/\b\w/g, char => char.toUpperCase());
    if (result.market?.group === 'btts') return `BTTS ${side}`;
    if (quote.line === null || quote.line === undefined) return side;
    if (result.market?.group === 'spreads') {
      return `${side} ${Number(quote.line) >= 0 ? '+' : ''}${quote.line}`;
    }
    return `${side} ${quote.line}`;
  },

  _formatProjection(result) {
    const value = result.projection?.value;
    if (value === null || value === undefined || Number.isNaN(Number(value))) return 'Projection unavailable';
    const group = result.market?.group;
    if (group === 'btts' || group === 'moneyline') return `${(Number(value) * 100).toFixed(1)}% model probability`;
    const labels = { goals: 'goals', corners: 'corners', cards: 'cards', sot: 'shots on target', spreads: 'goal difference' };
    return `${Number(value).toFixed(2)} projected ${labels[group] || 'value'}`;
  },

  _formatMatchReadSelection(selection) {
    const raw = selection?.model_probability;
    const probability = raw === null || raw === undefined ? NaN : Number(raw);
    const label = selection?.probability_basis === 'asian_equivalent_non_push'
      ? 'Asian price-comparison probability'
      : selection?.probability_source === 'market' ? 'market probability' : 'model probability';
    if (Number.isFinite(probability)) return `${(probability * 100).toFixed(1)}% ${label}`;
    return 'Model probability unavailable';
  },

  _normaliseMatchReadCard(card, leagueId) {
    const selections = Array.isArray(card.selections) ? card.selections : [];
    const core = selections.find(selection => selection.role === 'core') || selections[0] || null;
    const markets = {};
    selections.forEach(selection => {
      const group = selection.market?.group;
      if (!group) return;
      const odds = selection.odds == null ? NaN : Number(selection.odds);
      const edge = selection.value_edge == null ? NaN : Number(selection.value_edge);
      markets[group] = [{
        pick: selection.pick || 'Selection unavailable',
        odds: Number.isFinite(odds) ? odds : null,
        edge: Number.isFinite(edge) ? edge * 100 : null,
        conf: selection.confidence || 'low',
        rec: card.status === 'recommended' && Number.isFinite(odds),
        proj: this._formatMatchReadSelection(selection),
        reason: selection.role === 'core' ? 'Core Match Read selection.' : 'Supporting Match Read selection.',
        bookmaker: selection.bookmaker || '',
        role: selection.role || 'supporting',
      }];
    });

    const coreOdds = core?.odds == null ? NaN : Number(core.odds);
    const coreEdge = core?.value_edge == null ? NaN : Number(core.value_edge);
    const fixture = card.fixture || {};
    const update = card.update || {};
    const status = card.status || 'unavailable';
    const briefing = card.briefing || {};
    const visuals = card.visuals || {};
    const rawMetrics = card.metrics || {};
    const finite = value => (value == null || !Number.isFinite(Number(value)) ? null : Number(value));
    const probabilities = rawMetrics.result_probabilities || null;
    const fromText = briefingFigures(briefing.bullets, briefing.summary || card.thesis);
    // Structured card metrics first; the deterministic briefing wording only
    // when the API response predates them.
    const balance = probabilities
      && [probabilities.home, probabilities.draw, probabilities.away].every(value => finite(value) !== null)
      ? { home: finite(probabilities.home) * 100, draw: finite(probabilities.draw) * 100, away: finite(probabilities.away) * 100 }
      : fromText.resultBalance;
    const projectedTotal = finite(rawMetrics.projected_total_goals) ?? fromText.projectedTotal;
    const teamGoals = finite(rawMetrics.team_goals?.home) !== null
      ? { home: finite(rawMetrics.team_goals?.home), away: finite(rawMetrics.team_goals?.away) }
      : fromText.teamGoals;
    return {
      id: String(fixture.event_id || card.id),
      matchReadId: card.id,
      matchReadVersion: card.version,
      matchReadStage: card.stage,
      isMatchRead: true,
      league: leagueId || fixture.league,
      home: fixture.home_team || 'Home team TBC',
      away: fixture.away_team || 'Away team TBC',
      homeId: fixture.home_team_id ?? null, awayId: fixture.away_team_id ?? null,
      kickoff: fixture.kickoff,
      time: this._formatFixtureTime(fixture.kickoff),
      pick: core?.pick || (status === 'no_bet' ? 'No bet' : 'Unavailable'),
      market: core?.market?.group || null,
      odds: Number.isFinite(coreOdds) ? coreOdds : null,
      edge: Number.isFinite(coreEdge) ? coreEdge * 100 : null,
      conf: core?.confidence || status,
      best: status === 'recommended' && Boolean(core) && Number.isFinite(coreOdds),
      status,
      thesis: card.thesis || '',
      briefing: {
        summary: briefing.summary || '',
        bullets: Array.isArray(briefing.bullets) ? briefing.bullets.slice(0, 3) : [],
      },
      metrics: { projectedTotal, teamGoals, resultBalance: balance },
      visuals: {
        homeTeamLogo: visuals.home_team_logo || '',
        awayTeamLogo: visuals.away_team_logo || '',
        leagueLogo: visuals.league_logo || '',
      },
      isPreliminary: Boolean(card.timing?.is_preliminary),
      selections,
      alternatives: Array.isArray(card.game_script?.alternative_candidates)
        ? card.game_script.alternative_candidates
        : [],
      selectionRelationship: card.game_script?.selection_relationship || '',
      tags: Array.isArray(card.game_script?.tags) ? card.game_script.tags : [],
      // D123: undefined while the board's data has no referee key, null until one is named.
      referee: !('referee' in fixture) ? undefined
        : fixture.referee?.name ? { name: String(fixture.referee.name), key: fixture.referee.referee_key || null } : null,
      update,
      markets,
      recommendations: recommendationsFor(card, window.location.search),
    };
  },

  _indexFixtures(fixtures) {
    fixtures.forEach(fixture => {
      if (fixture?.id) this.fixtureIndex[String(fixture.id)] = fixture;
    });
  },

  _allowsLegacyPreview() {
    const host = String(window.location.hostname || '').toLowerCase();
    return host === 'localhost' || host === '127.0.0.1' || host === '::1';
  },

  _normaliseFixture(raw, leagueId) {
    const markets = {};
    (raw.market_results || []).forEach(result => {
      const group = result.market?.group;
      if (!group) return;
      const decision = result.decision || {};
      const quote = decision.quote || {};
      const recommended = decision.status === 'recommended' && Number.isFinite(Number(quote.odds));
      markets[group] = [{
        pick: this._formatMarketPick(result),
        odds: recommended ? Number(quote.odds) : null,
        edge: Number.isFinite(Number(decision.value_edge)) ? Number(decision.value_edge) * 100 : null,
        conf: decision.confidence || 'low',
        rec: recommended,
        proj: this._formatProjection(result),
        reason: decision.reason || '',
        bookmaker: quote.bookmaker || '',
      }];
    });

    const bestBet = raw.best_bet;
    return {
      id: String(raw.event_id),
      league: leagueId,
      home: raw.home_team,
      away: raw.away_team,
      kickoff: raw.kickoff,
      time: this._formatFixtureTime(raw.kickoff),
      pick: bestBet?.pick || 'No qualified bet',
      odds: Number.isFinite(Number(bestBet?.odds)) ? Number(bestBet.odds) : null,
      edge: Number.isFinite(Number(bestBet?.edge)) ? Number(bestBet.edge) * 100 : null,
      conf: bestBet?.confidence || 'no-bet',
      best: Boolean(bestBet && Number.isFinite(Number(bestBet.odds))),
      markets,
    };
  },

  _buildBestBetsFromFixtures(fixtures = this.fixtures) {
    const confidenceRank = { high: 3, medium: 2, low: 1 };
    return fixtures
      .filter(fixture => fixture.best && ['high', 'medium'].includes(fixture.conf))
      .sort((a, b) => (
        (confidenceRank[b.conf] || 0) - (confidenceRank[a.conf] || 0)
        || (b.edge || 0) - (a.edge || 0)
      ))
      .slice(0, 5);
  },

  _normaliseScheduledFixture(row, analysisAvailable) {
    const fixture = row.fixture || {};
    const status = String(row.status || '').toUpperCase();
    const scheduled = ['NS', 'TBD'].includes(status) && Date.parse(fixture.kickoff) > Date.now();
    const labels = { PST: 'Postponed', CANC: 'Cancelled', ABD: 'Abandoned', SUSP: 'Suspended',
      FT: 'Full time', AET: 'Full time', PEN: 'Full time', AWD: 'Match awarded', WO: 'Walkover' };
    const label = scheduled
      ? (analysisAvailable ? 'Analysis pending' : 'Analysis temporarily unavailable')
      : (labels[status] || (['NS', 'TBD', '1H', 'HT', '2H', 'ET', 'BT', 'P', 'LIVE', 'INT'].includes(status)
        ? 'Match started' : 'Schedule status unavailable'));
    return {
      id: String(fixture.event_id), league: fixture.league,
      home: fixture.home_team || 'Home team TBC', away: fixture.away_team || 'Away team TBC',
      homeId: fixture.home_team_id ?? null, awayId: fixture.away_team_id ?? null,
      kickoff: fixture.kickoff, time: this._formatFixtureTime(fixture.kickoff),
      isScheduleOnly: true, scheduled, status: 'pending', scheduleLabel: label,
      scheduleNote: scheduled
        ? (analysisAvailable ? 'A Match Read will appear here once it is published.' : 'Please check back for the latest Match Read.')
        : 'No pre-match recommendation is available for this fixture.',
      best: false, odds: null, edge: null, selections: [], markets: {},
      visuals: { homeTeamLogo: row.visuals?.home_team_logo || '', awayTeamLogo: row.visuals?.away_team_logo || '' },
    };
  },

  // A started match in a league that sent before-kickoff picks (D71): its picks if it had any, the
  // live status when known, and a true sentence if it had none. Not a postponed or called-off match.
  _afterKickoff(fixture, row, picks) {
    if (['PST', 'CANC', 'AWD', 'WO'].includes(String(row.status || '').toUpperCase())) return fixture;
    const live = picks?.status || row.live_status;
    const label = live ? liveStatusLabel(live, fixture.time)
      : fixture.scheduleLabel === 'Match started' ? `Kicked off ${fixture.time}` : fixture.scheduleLabel;
    return { ...fixture, afterKickoff: true, beforeKickoff: picks || null, scheduleLabel: label,
      liveShort: String(live?.short || row.status || '').toUpperCase(),
      scheduleNote: picks ? fixture.scheduleNote : 'Spix had no picks for this match before kickoff.' };
  },

  _mergeSchedule(schedule, cards, availableLeagues, beforeKickoff = new Map(), listedLeagues = new Set()) {
    const published = new Map(cards.map(card => [String(card.id), card]));
    const pickedLeagues = new Set([...beforeKickoff.values()].map(picks => picks.league).concat([...listedLeagues]));
    const merged = new Map();
    schedule.forEach(row => {
      let fixture = this._normaliseScheduledFixture(row, availableLeagues.has(row.fixture?.league));
      if (!fixture.scheduled && pickedLeagues.has(fixture.league)) fixture = this._afterKickoff(fixture, row, beforeKickoff.get(fixture.id));
      const read = published.get(fixture.id);
      // A known postponement/cancellation or kickoff must not become actionable
      // because an earlier published card still exists.
      merged.set(fixture.id, fixture.scheduled && read ? read : fixture);
    });
    // Preserve valid public reads if their fixture is temporarily absent from
    // the schedule response. An unavailable schedule is not a withdrawal.
    cards.forEach(card => { if (!merged.has(String(card.id))) merged.set(String(card.id), card); });
    return [...merged.values()].sort((a, b) => String(a.kickoff).localeCompare(String(b.kickoff))
      || String(a.league).localeCompare(String(b.league)) || String(a.id).localeCompare(String(b.id)));
  },

  // D84: the sample match is on for this browser session once ?preview=evidence (or =priced, D160) was opened,
  // until ?preview=off. Returns which one, or null.
  _previewOn() {
    let stored = null;
    try { stored = sessionStorage.getItem('spix-preview'); } catch (error) { /* storage blocked: the query alone decides */ }
    const mode = previewMode(window.location.search, stored);
    try {
      if (mode) sessionStorage.setItem('spix-preview', mode);
      else sessionStorage.removeItem('spix-preview');
    } catch (error) { /* storage blocked */ }
    return mode;
  },

  // D84: the sample match for today's board, when the preview is on and its league is being shown.
  async _previewFixture(requestedLeagues) {
    const mode = this.activeDate === 0 ? this._previewOn() : null;
    if (!mode) return null;
    this._previewCards = this._previewCards || {};
    if (this._previewCards[mode] === undefined) {
      try {
        const response = await fetch(PREVIEW_CARDS[mode]);
        this._previewCards[mode] = response.ok ? await response.json() : null;
      } catch (error) {
        this._previewCards[mode] = null;
      }
    }
    const card = previewMatchCard(this._previewCards[mode], new Date());
    if (!card || !requestedLeagues.some(league => league.id === card.fixture.league)) return null;
    return { ...this._normaliseMatchReadCard(card, card.fixture.league), isPreview: true, previewMode: mode };
  },

  async _loadMatchday({ background = false } = {}) {
    const requestId = ++this._requestId;
    const containers = ['fixturesContainer', 'bestBetsContainer'].map(id => document.getElementById(id));
    containers.forEach(el => el?.setAttribute('aria-busy', 'true'));
    try {
      await this._fetchMatchday(requestId, background);
    } finally {
      if (requestId === this._requestId) {
        containers.forEach(el => el?.setAttribute('aria-busy', 'false'));
        if (!background) containers.forEach(el => { if (el) ui.enter(el); });
      }
    }
  },

  async _fetchMatchday(requestId, background) {
    const container = document.getElementById('fixturesContainer');
    const bestBetsContainer = document.getElementById('bestBetsContainer');
    if (!container || !bestBetsContainer) return;

    const targetDate = this._selectedDateISO();
    const everyLeague = ['all', 'live'].includes(this.activeLeague);
    const requestedLeagues = everyLeague
      ? this.LEAGUES
      : this.LEAGUES.filter(league => league.id === this.activeLeague);

    if (!background) {
      this.fixtures = [];
      this.bestBets = [];
      this.fixtureIndex = {};
      this.matchReadSource = 'loading';
      this._renderFixtures({ loading: true });
      this._renderBestBets({ loading: true });
    }

    // The whole day whichever league is chosen: the league filters show every league's number of matches (D165).
    const scheduleUrl = `/api/match-reads/schedule/${targetDate}`;
    const responses = await Promise.allSettled([
      (async () => {
        const response = await fetch(scheduleUrl);
        if (!response.ok) throw new Error('Fixture schedule could not be loaded');
        const payload = await response.json();
        if (!Array.isArray(payload.fixtures)) throw new Error('Invalid fixture schedule');
        return payload.fixtures;
      })(),
      ...requestedLeagues.map(async league => {
        const response = await fetch(`/api/match-reads/${encodeURIComponent(league.id)}/${targetDate}`);
        if (!response.ok) throw new Error(`${league.name} Match Reads could not be loaded (${response.status})`);
        const payload = await response.json();
        if (!Array.isArray(payload.cards)) throw new Error('Invalid Match Read board');
        return { league, payload };
      }),
    ]);
    const preview = await this._previewFixture(requestedLeagues);
    if (requestId !== this._requestId) return;

    const [scheduleResponse, ...boardResponses] = responses;
    const scheduleLoaded = scheduleResponse.status === 'fulfilled';
    const day = scheduleLoaded ? scheduleResponse.value : [];
    this._syncLeagueDay(scheduleLoaded ? leagueDayCounts(day) : null);
    const requestedIds = new Set(requestedLeagues.map(league => league.id));
    const schedule = day.filter(row => requestedIds.has(row.fixture?.league));
    const successfulBoards = boardResponses.filter(result => result.status === 'fulfilled');
    const availableLeagues = new Set(successfulBoards.map(result => result.value.league.id));
    const persistedCards = successfulBoards.flatMap(result => result.value.payload.cards
      .map(card => this._normaliseMatchReadCard(card, result.value.league.id)));
    if (preview) persistedCards.push(preview);
    const beforeKickoff = new Map();
    const listedLeagues = new Set(successfulBoards
      .filter(result => beforeKickoffListOn(result.value.payload, window.location.search))
      .map(result => result.value.league.id));
    successfulBoards.forEach(result => {
      const entries = Array.isArray(result.value.payload.before_kickoff) ? result.value.payload.before_kickoff : [];
      entries.forEach(entry => {
        const picks = beforeKickoffFor(entry, window.location.search, result.value.league.id);
        if (picks) beforeKickoff.set(picks.id, picks);
      });
    });
    const fixtures = this._mergeSchedule(schedule, persistedCards, availableLeagues, beforeKickoff, listedLeagues);
    const notices = [];
    if (preview) notices.push(previewBoardNotice(preview, preview.previewMode));
    if (!scheduleLoaded) notices.push('The full fixture schedule could not be loaded. Showing published Match Reads only.');
    const failed = boardResponses.length - successfulBoards.length;
    if (failed) notices.push(`${failed} league${failed === 1 ? '' : 's'} could not load its analyses. Please try again shortly.`);

    let bestBets = [];
    if (persistedCards.length) {
      // The shortlist still comes exclusively from the published-card endpoint.
      // Schedule-only fixtures cannot participate in ranking or bet selection.
      try {
        const response = await fetch(`/api/match-reads/best/${targetDate}`);
        if (!response.ok) throw new Error('Best Match Reads could not be loaded');
        const payload = await response.json();
        bestBets = (Array.isArray(payload.cards) ? payload.cards : [])
          .map(card => this._normaliseMatchReadCard(card, card.fixture?.league));
      } catch (error) {
        console.warn('Persisted Best Match Reads unavailable; using board cards only.', error);
        bestBets = this._buildBestBetsFromFixtures(persistedCards);
      }
    }
    if (requestId !== this._requestId) return;
    // Remove any known non-actionable schedule state from this display too;
    // never replace a published recommendation with an invented selection.
    const closedIds = new Set(fixtures.filter(f => f.isScheduleOnly && !f.scheduled).map(f => f.id));
    bestBets = bestBets.filter(f => !closedIds.has(String(f.id)));
    const notice = notices.join(' ');
    const unchanged = background && JSON.stringify(this.fixtures) === JSON.stringify(fixtures)
      && JSON.stringify(this.bestBets) === JSON.stringify(bestBets) && this._boardNotice === notice;
    this._boardNotice = notice;
    this.fixtures = fixtures;
    this.bestBets = bestBets;
    this.fixtureIndex = {};
    this._indexFixtures(fixtures);
    this._indexFixtures(bestBets);
    this.matchReadSource = persistedCards.length ? 'published' : scheduleLoaded ? 'schedule' : 'unavailable';
    if (unchanged) return;
    if (!scheduleLoaded && !successfulBoards.length) {
      this._renderFixtures({ error: 'The fixture schedule and Match Reads are temporarily unavailable. Please try again shortly.' });
      this._renderBestBets({ error: 'Published Best Bets are temporarily unavailable.' });
      return;
    }
    this._renderFixtures({ notice,
      emptyMessage: scheduleLoaded ? 'No fixtures are listed for this matchday.' : 'No published Match Reads are available.',
      emptyHint: scheduleLoaded ? 'Try another date or league.' : 'The full schedule is temporarily unavailable.',
    });
    this._renderBestBets();
  },

  async _loadLegacyPreview(requestId, targetDate, requestedLeagues) {
    const responses = await Promise.allSettled(requestedLeagues.map(async league => {
      const response = await fetch(`/api/fixtures/${encodeURIComponent(league.id)}/${targetDate}`);
      if (!response.ok) throw new Error(`${league.name} could not be loaded (${response.status})`);
      const payload = await response.json();
      return { league, payload };
    }));
    if (requestId !== this._requestId) return;

    const successful = responses.filter(result => result.status === 'fulfilled');
    if (!successful.length) {
      this._renderFixtures({ error: 'Published Match Reads are unavailable, and the local preview could not be loaded.' });
      this._renderBestBets({ error: 'Best of Today is unavailable while Match Reads are loading.' });
      return;
    }

    this.matchReadSource = 'legacy-preview';
    this.fixtures = successful.flatMap(result => (
      result.value.payload.fixtures.map(fixture => this._normaliseFixture(fixture, result.value.league.id))
    ));
    this._indexFixtures(this.fixtures);
    this.bestBets = this._buildBestBetsFromFixtures();
    const failed = responses.length - successful.length;
    const previewNotice = 'Development preview — persisted Match Reads are unavailable. These legacy calculations are not published recommendations and are not part of the official track record.';
    this._renderFixtures({
      notice: failed
        ? `${previewNotice} ${failed} league${failed === 1 ? '' : 's'} could not be loaded.`
        : previewNotice,
    });
    this._renderBestBets({ notice: 'Development preview only — not published Match Reads.' });
  },

  _renderFixtures(state = {}) {
    const container = document.getElementById('fixturesContainer');
    if (!container) return;
    container.classList.remove('is-live', 'is-rows', 'is-quiet', 'is-one');
    if (state.loading) {
      container.innerHTML = window.spixLoader?.('card', {label: 'Preparing the matchday board', cards: 3,
        steps: ['Loading the fixture schedule', 'Loading the published Match Reads', 'Preparing the matchday board']})
        ?? '<div class="empty-state"><p>Preparing the matchday board…</p><span class="empty-state-hint">Loading the fixture schedule and published Match Reads.</span></div>';
      return;
    }
    if (state.error) {
      container.innerHTML = `<div class="error-state"><p>${esc(state.error)}</p><button class="retry-btn" onclick="appModule._loadMatchday()">Try again</button></div>`;
      return;
    }
    // Started matches have their own tab (D73). It shows only while there are some; without them, or with
    // the before-kickoff list off, the board is as it was.
    const startedCount = this.fixtures.filter(f => f.afterKickoff).length;
    if (this.activeLeague === 'live' && !startedCount) {
      this.activeLeague = 'all';
      this._syncLeagueChips(document.querySelector('#leagueFilters .league-all'));
    }
    this._syncLiveChip(startedCount);
    const live = this.activeLeague === 'live';
    container.classList.toggle('is-live', live);
    const fixtures = boardFixturesFor(this.fixtures, this.activeLeague);
    const sections = [];
    if (live) {
      const { inPlay, finished } = liveBoardGroups(fixtures);
      if (inPlay.length) sections.push({ name: 'In play', fxs: inPlay });
      if (finished.length) sections.push({ name: 'Finished', fxs: finished });
    } else {
      const byLeague = {};
      fixtures.forEach(f => { (byLeague[f.league] = byLeague[f.league] || []).push(f); });
      Object.entries(byLeague).forEach(([leagueId, fxs]) => sections.push({
        league: this.LEAGUES.find(l => l.id === leagueId) || { name: leagueId }, fxs }));
    }
    container.innerHTML = '';
    if (state.notice) {
      const notice = document.createElement('p');
      notice.className = 'empty-state-hint';
      notice.style.margin = '0 0 16px';
      notice.textContent = state.notice;
      container.appendChild(notice);
    }
    if (!fixtures.length) {
      const message = startedCount ? 'No more matches to come here today.' : state.emptyMessage || 'No fixtures for this selection.';
      const hint = startedCount ? 'Matches that have started are under Live.'
        : state.emptyHint || 'There may be no matches in the selected leagues on this date.';
      container.innerHTML += `<div class="empty-state"><div class="empty-state-icon"><svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.2"><circle cx="12" cy="12" r="10"/><path d="M12 8v4M12 16h.01"/></svg></div><p>${esc(message)}</p><span class="empty-state-hint">${esc(hint)}</span></div>`;
      return;
    }
    sections.forEach(({ league, name, fxs }) => {
      const group = document.createElement('section');
      group.className = 'league-group';
      group.setAttribute('aria-label', league ? league.name : name);
      const crest = league?.logo
        ? `<span class="league-crest" aria-hidden="true"><img src="${esc(league.logo)}" alt=""></span>`
        : '';
      group.innerHTML = `<div class="league-header"><div class="league-header-left">${crest}<h2 class="league-name">${esc(league ? league.name : name)}</h2></div><span class="league-count">${esc(pluralise(fxs.length, 'match', 'matches'))}</span></div>`;
      fxs.forEach((f, i) => {
        if (f.isMatchRead || f.isScheduleOnly) {
          const own = league || this.LEAGUES.find(l => l.id === f.league) || { name: f.league };
          group.appendChild(this._createMatchReadFixtureCard(f, own, i, live, fixtures.length < 3));
          return;
        }
        const slipKey = `${f.home} vs ${f.away}|${f.pick}`;
        const inSlip = slip.legs.find(l => l.key === slipKey);
        const row = document.createElement('div');
        row.className = 'fixture-row';
        const confidenceLabel = f.best
          ? f.conf.toUpperCase()
          : f.status === 'unavailable' ? 'UNAVAILABLE' : 'NO BET';
        const confidenceClass = f.best ? f.conf : 'no-bet';
        const supportingCount = f.isMatchRead ? Math.max(0, (f.selections || []).length - 1) : 0;
        const supportingLabel = supportingCount
          ? ` + ${supportingCount} aligned angle${supportingCount === 1 ? '' : 's'}`
          : '';
        const updateLabel = f.isMatchRead && f.update?.is_updated && f.update?.label
          ? `<span class="match-read-update-label">${esc(f.update.label)}</span>`
          : '';
        const addButton = f.best
          ? `<button class="fixture-add-btn${inSlip ? ' added' : ''}" data-fixture-add="${esc(f.id)}">${addButtonContent(Boolean(inSlip), false)}</button>`
          : '<span class="fixture-add-placeholder" aria-hidden="true"></span>';
        row.innerHTML = `
          <span class="fixture-num mono">${i + 1}</span>
          <div class="fixture-match">
            <button class="fixture-teams" type="button" aria-label="Open Match Read: ${esc(f.home)} versus ${esc(f.away)}">${esc(f.home)} <span class="fixture-vs">v</span> ${esc(f.away)}</button>
            <div class="fixture-meta-line"><span class="fixture-time mono">${esc(f.time)}</span>${updateLabel}</div>
          </div>
          <span class="fixture-pick-text">${esc(f.pick)}${esc(supportingLabel)}</span>
          <span class="conf-badge ${esc(confidenceClass)}">${esc(confidenceLabel)}</span>
          <span class="fixture-odds-val mono">${f.odds ? esc(String(f.odds)) : '—'}</span>
          <span class="fixture-edge mono ${f.edge && f.edge > 0 ? 'edge-pos' : ''}">${Number.isFinite(f.edge) ? `${f.edge >= 0 ? '+' : ''}${esc(f.edge.toFixed(1))}%` : '—'}</span>
          ${addButton}
        `;
        // The whole row opens the read for pointer users; the team-name button
        // is the keyboard and screen-reader entry point.
        row.onclick = () => this._showMatch(f.id);
        const add = row.querySelector('[data-fixture-add]');
        if (add) add.addEventListener('click', event => {
          event.stopPropagation();
          this._toggleSlipFromFixture(f.id);
        });
        group.appendChild(row);
      });
      container.appendChild(group);
    });
    this._placeBoard();
    if (!this._boardObserver && window.ResizeObserver) {
      this._boardObserver = new ResizeObserver(() => this._placeBoard());
      this._boardObserver.observe(container);
    }
  },

  // Gives the board's headings and cards their places for the width there is (D170), and again when it changes: the
  // window, the bet slip opening, the tab coming into view. Nothing is drawn afresh, so focus and scroll stay.
  _placeBoard() {
    const container = document.getElementById('fixturesContainer');
    if (!container) return;
    const groups = [...container.querySelectorAll('.league-group')];
    if (!groups.length || container.classList.contains('is-live')) return;
    const lead = container.firstElementChild === groups[0] ? 1 : 2; // a notice takes the first line
    const cards = groups.map(group => [...group.children].filter(el => !el.matches('.league-header')));
    const total = cards.reduce((sum, list) => sum + list.length, 0), width = boardColumns(container.clientWidth);
    const placed = `${width}|${lead}|${cards.map(list => list.length).join()}`;
    if (container.dataset.placed === placed && container.classList.contains('is-rows') === width > 1) return;
    container.dataset.placed = placed;
    container.querySelectorAll('.league-header.is-again').forEach(el => el.remove());
    container.classList.toggle('is-rows', width > 1);
    container.classList.toggle('is-quiet', width > 1 && total < width);
    container.classList.toggle('is-one', total === 1);
    container.style.setProperty('--board-cols', Math.min(width, total));
    if (width === 1) {
      groups.forEach(group => [...group.children].forEach(el => { el.style.gridArea = ''; el.classList.remove('is-lower'); }));
      return;
    }
    let line = lead, shared = false;
    boardRows(cards.map(list => list.length), Math.min(width, total)).forEach((row, index) => {
      // A row says its leagues' names when one starts in it, when they share it, or when the row above was shared.
      const named = shared || row.length > 1 || row.some(part => part.from === 0);
      row.forEach(part => {
        const own = cards[part.group].slice(part.from, part.from + part.count);
        if (named) {
          let header = groups[part.group].querySelector('.league-header');
          if (part.from) {
            header = header.cloneNode(true);
            header.classList.add('is-again');
            header.setAttribute('aria-hidden', 'true');
            header.querySelector('.league-count')?.remove();
            own[0].before(header);
          }
          header.classList.toggle('is-lower', index > 0);
          header.style.gridArea = `${line} / ${part.at + 1} / auto / span ${part.count}`;
        }
        own.forEach((card, i) => { card.style.gridArea = `${line + (named ? 1 : 0)} / ${part.at + i + 1}`; });
      });
      line += named ? 2 : 1;
      shared = row.length > 1;
    });
  },

  _createMatchReadFixtureCard(f, league, index, named = false, every = false) {
    // The card's content is read in full by assistive technology; the "View
    // Match Read" button is its keyboard entry point, while a click anywhere
    // on the card opens the read for pointer users.
    const card = document.createElement('article');
    card.className = 'match-read-fixture-card';
    card.dataset.fixtureId = String(f.id);
    if (f.isScheduleOnly) card.classList.add('schedule-fixture-card');

    const initials = team => String(team || '?')
      .split(/\s+/)
      .filter(Boolean)
      .slice(0, 2)
      .map(part => part[0])
      .join('')
      .toUpperCase() || '?';
    const emblem = (url, label, className) => {
      const safeUrl = /^https?:\/\//i.test(String(url || '')) ? esc(url) : '';
      const fallback = esc(initials(label));
      return `<span class="match-card-emblem ${className}${safeUrl ? '' : ' is-fallback'}">${safeUrl ? `<img src="${safeUrl}" alt="" loading="lazy">` : ''}<span aria-hidden="true">${fallback}</span></span>`;
    };
    const bullets = Array.isArray(f.briefing?.bullets) ? f.briefing.bullets.slice(0, 3) : [];
    const figures = figuresMarkup(f.metrics, f.home, f.away, 'match-card-figures');
    const notes = bullets.filter(bullet => !restatesFigures(bullet, f.metrics));
    const bulletMarkup = notes.length
      ? `<ul class="match-card-signals">${notes.map(bullet => `<li>${esc(bullet)}</li>`).join('')}</ul>`
      : '';
    const briefingMarkup = bullets.length || figures
      ? figures + bulletMarkup
      : '<ul class="match-card-signals"><li class="match-card-briefing-pending">Full fixture briefing will appear after the next model refresh.</li></ul>';
    const updateLabel = f.update?.is_updated && f.update?.label
      ? `<span class="match-card-updated">${esc(f.update.label)}</span>`
      : '';
    const statusLabel = f.isScheduleOnly ? f.scheduleLabel : f.isPreliminary
      ? 'Preliminary Match Read'
      : f.status === 'recommended'
      ? 'Match Read ready'
      : f.status === 'no_bet' ? 'No bet released' : 'Assessment unavailable';
    const statusClass = f.isScheduleOnly ? 'pending' : f.isPreliminary
      ? 'preliminary'
      : f.status === 'recommended' ? 'ready' : f.status === 'no_bet' ? 'no-bet' : 'unavailable';

    const openButton = f.isScheduleOnly
      ? ''
      : `<button class="match-card-open" type="button" aria-label="View Match Read: ${esc(f.home)} versus ${esc(f.away)}">View Match Read <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M5 12h14m-6-6 6 6-6 6" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg></button>`;

    if (f.afterKickoff) {
      card.classList.add('bk-card');
      card.innerHTML = renderBeforeKickoffCard(f, emblem(f.visuals?.homeTeamLogo, f.home, 'home'), emblem(f.visuals?.awayTeamLogo, f.away, 'away'),
        named ? league?.name : '');
    } else if (f.recommendations && !f.isScheduleOnly) {
      card.classList.add('recs-board-card');
      card.innerHTML = renderRecsBoardCard(f, emblem(f.visuals?.homeTeamLogo, f.home, 'home'), emblem(f.visuals?.awayTeamLogo, f.away, 'away'), every);
    } else card.innerHTML = `
      ${updateLabel ? `<div class="match-card-topline">${updateLabel}</div>` : ''}
      <div class="match-card-match"><h3 class="match-card-teams">
        <span class="match-card-team home">${emblem(f.visuals?.homeTeamLogo, f.home, 'home')}<span>${boardProfileLink(esc(f.home), boardTeamRoute(f.homeId), f.home)}</span></span>
        <span class="sr-only"> versus </span>
        <span class="match-card-team away">${emblem(f.visuals?.awayTeamLogo, f.away, 'away')}<span>${boardProfileLink(esc(f.away), boardTeamRoute(f.awayId), f.away)}</span></span>
      </h3><span class="match-card-time">${esc(f.time)}</span></div>
      ${f.isScheduleOnly
        ? `<p class="match-card-schedule-note empty-state-hint">${esc(f.scheduleNote)}</p>`
        : briefingMarkup}
      <div class="match-card-footer">
        <span class="match-card-status ${statusClass}">${esc(statusLabel)}</span>
        ${openButton}
      </div>
    `;
    card.querySelectorAll('img').forEach(image => {
      image.addEventListener('error', () => {
        const emblemNode = image.closest('.match-card-emblem');
        if (emblemNode) emblemNode.classList.add('is-fallback');
        image.remove();
      }, { once: true });
    });
    this._bindProfileLinks(card);
    if (f.isScheduleOnly) return card;
    card.addEventListener('click', event => {
      if (event.target.closest('[data-research-route]')) return;
      this._showMatch(f.id);
    });
    return card;
  },

  // D130: a name opens its Research Area profile in place; a modified click (new tab, new window) keeps the browser's
  // own behaviour. Neither opens the card.
  _bindProfileLinks(card) {
    card.querySelectorAll('[data-research-route]').forEach(link => link.addEventListener('click', event => {
      event.stopPropagation();
      if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      router.go('app', 'research', null, link.dataset.researchRoute, { fromBoard: true });
    }));
  },

  _matchReadQuoteUsable(f, pick, odds) {
    if (f.isScheduleOnly) return false;
    if (!f.isMatchRead) return true;
    const selected = (f.selections || []).find(s => s.pick === pick && Number(s.odds) === odds);
    if (f.status !== 'recommended' || !selected || !Number.isFinite(odds) || odds <= 1) return false;
    const expiry = selected.explanation?.expires_at;
    if (selected.justification && !expiry) return false;
    return !expiry || Date.parse(expiry) > Date.now();
  },

  _toggleSlipFromFixture(fxId) {
    const f = this.fixtures.find(x => String(x.id) === String(fxId)) || this.fixtureIndex[String(fxId)];
    if (!f || !f.best || !Number.isFinite(f.odds)) return;
    if (!this._matchReadQuoteUsable(f, f.pick, f.odds)) {
      showToast('This selection needs a current verified price.', 'error');
      return;
    }
    const slipKey = `${f.home} vs ${f.away}|${f.pick}`;
    const added = slip.add(f.home + ' vs ' + f.away, f.pick, f.odds, 'Best Pick', { fixtureId: f.id });
    document.querySelectorAll('[data-fixture-add]').forEach(btn => {
      if (btn.dataset.fixtureAdd !== String(f.id)) return;
      if (added === false) { btn.innerHTML = addButtonContent(false, false); btn.classList.remove('added'); }
      else if (added === true) { btn.innerHTML = addButtonContent(true, false); btn.classList.add('added'); }
    });
  },

  _showMatch(fxId) {
    const f = this.fixtures.find(x => String(x.id) === String(fxId)) || this.fixtureIndex[String(fxId)];
    if (!f || f.isScheduleOnly) return;
    this.currentMatch = f;
    this.currentMarketTab = Object.keys(f.markets)[0];
    const league = this.LEAGUES.find(l => l.id === f.league) || { name: f.league };

    const crest = league.logo
      ? `<span class="league-crest" aria-hidden="true"><img src="${esc(league.logo)}" alt=""></span>`
      : '';
    const dot = '<span aria-hidden="true">·</span>';
    const meta = `<div class="match-meta">${crest}<span>${esc(league.name)}</span>${dot}<span>${matchDay(this._selectedDateISO())}</span>${dot}<span>${esc(f.time)}</span></div>`;
    document.getElementById('matchHeader').innerHTML = renderMatchTop(f, meta) || `
      <div class="match-hero">
        <h1 class="match-teams-title">${esc(f.home)}&nbsp;<span class="match-teams-vs">v</span> ${esc(f.away)}</h1>
        ${meta}
      </div>
    `;

    const summary = document.getElementById('matchReadSummary');
    if (f.isMatchRead) {
      // The Match Read itself is the public product.  Do not duplicate its
      // selections in the old all-markets panel, where users could mistake
      // two correlated fixture angles for an independently priced parlay.
      this._renderMatchReadSummary(f);
      const tabs = document.getElementById('marketTabs');
      tabs.innerHTML = '';
      tabs.classList.add('hidden');
      document.getElementById('matchMarkets').innerHTML = '';
    } else {
      if (summary) summary.innerHTML = '';
      this._buildMarketTabs(f);
      if (this.currentMarketTab) this._renderMarkets(f, this.currentMarketTab);
      else document.getElementById('matchMarkets').innerHTML = '<div class="empty-state"><p>No market decisions are available for this fixture yet.</p></div>';
    }
    this.switchTab('match');
    this._loadMatchTop(f);
    this._loadLineups(f);
  },

  // The form, the referee and the comparison (D185) come from the Research Area's match answer, after the page is up.
  // An error or a sample match leaves them out.
  async _loadMatchTop(f) {
    const part = name => document.getElementById('matchHeader')?.querySelector(`[data-mt="${name}"]`);
    if (!part('more')) return;
    let body = null;
    if (!f.isPreview) {
      try {
        const response = await fetch(`/api/research/matches/${encodeURIComponent(f.id)}`);
        if (response.ok) body = await response.json();
      } catch (error) { /* left out */ }
    }
    if (this.currentMatch !== f || !part('more')) return;
    for (const side of ['home', 'away']) part(side).innerHTML = renderMatchForm(body?.teams?.[side]?.last_matches);
    part('more').innerHTML = renderMatchExpected(f, body);
  },

  // Line-ups (D134): from the Research Area's light line-ups route (D135; the names and kickoff are the card's), shown
  // under the Match Read once it answers and asked again every 5 minutes while an eleven may still come. An error, a
  // preview card or a missing lineups.js shows nothing; a player's name opens the profile as the board's names do
  // (D130), so its Back returns here.
  async _loadLineups(f) {
    clearTimeout(this._lineupsTimer);
    const box = document.getElementById('matchLineups');
    if (!box) return;
    if (box.dataset.event !== String(f.id)) { box.innerHTML = ''; box.dataset.event = String(f.id); }
    if (f.isPreview || typeof window.spixLineups !== 'function') return;
    let match;
    try {
      const response = await fetch(`/api/research/matches/${encodeURIComponent(f.id)}/lineups`);
      if (!response.ok) return;
      const body = await response.json();
      match = { fixture: { kickoff: f.kickoff, home: { name: f.home }, away: { name: f.away } }, lineups: body.lineups ?? null };
    } catch (error) { return; }
    if (this.currentMatch !== f || router.state?.tab !== 'match') return;
    box.innerHTML = window.spixLineups(match, { title: '<h2 class="recs-title">Line-ups</h2>' });
    this._bindProfileLinks(box);
    const again = window.luRecheckIn(match, new Date());
    if (again) this._lineupsTimer = setTimeout(() => { if (this.currentMatch === f && router.state?.tab === 'match') this._loadLineups(f); }, again);
  },

  _renderMatchReadSummary(f) {
    const container = document.getElementById('matchReadSummary');
    if (!container) return;
    if (f.recommendations) {
      this._renderRecommendationsPage(f, container);
      return;
    }
    const marketLabels = MARKET_LABELS;
    const selections = Array.isArray(f.selections) ? f.selections : [];
    const updateLabel = f.update?.is_updated && f.update?.label
      ? `<span class="match-read-update-label">${esc(f.update.label)}</span>`
      : `<span class="match-read-stage-label">${f.isPreliminary ? 'Preliminary pre-match read' : 'Pre-match read'}</span>`;
    const noBetCopy = f.status === 'no_bet'
      ? 'No selection was released: the fixture was assessed but no current price qualified.'
      : 'No selection was released because the fixture cannot be assessed safely yet.';
    // Caveats that every selection repeats word for word are shown once,
    // after the selections, instead of under each one.
    const explanationLines = selection => {
      const e = selection.explanation;
      return e ? [e.uncertainty, e.price_conditions].filter(Boolean) : [];
    };
    const sharedLines = selections.length > 1
      ? explanationLines(selections[0]).filter(line => selections.every(s => explanationLines(s).includes(line)))
      : [];
    const actionable = selections.length
      ? `<div class="match-read-selections">${selections.map((selection, index) => {
          const odds = selection.odds == null ? NaN : Number(selection.odds);
          const edge = selection.value_edge == null ? NaN : Number(selection.value_edge);
          const role = selection.role === 'core' ? 'Core' : 'Supporting';
          const market = marketLabels[selection.market?.group] || selection.market?.group || 'Market';
          const slipKey = `${f.home} vs ${f.away}|${selection.pick}`;
          const inSlip = slip.legs.find(leg => leg.key === slipKey);
          const explanation = selection.explanation;
          const restated = String(explanation?.reasoning || '').match(/^.*?@\s*\d+(?:\.\d+)?\s*\(([^)]+)\)\.\s*/);
          const bookmaker = selection.bookmaker || (restated ? restated[1] : '');
          const reasoning = restated ? explanation.reasoning.slice(restated[0].length) : explanation?.reasoning;
          const quoteFresh = !explanation?.expires_at || Date.parse(explanation.expires_at) > Date.now();
          const canAdd = f.status === 'recommended' && Number.isFinite(odds) && odds > 1 && quoteFresh;
          const addButton = canAdd
            ? `<button class="market-add-btn${inSlip ? ' added' : ''}" data-match-read-add="${index}">${addButtonContent(Boolean(inSlip), true)}</button>`
            : '';
          return `<div class="match-read-selection" data-recommendation-id="${esc(selection.recommendation_id || '')}">
            <div class="match-read-selection-main">
              <h3 class="match-read-selection-pick">${esc(market)}: ${esc(selection.pick || 'Selection unavailable')}</h3>
              <span class="match-read-role ${selection.role === 'core' ? 'core' : ''}">${esc(role)}</span>
              <span class="conf-badge ${esc(selection.confidence || 'low')}">${esc(String(selection.confidence || 'low').toUpperCase())}${selection.justification ? ' SUPPORT' : ''}</span>
              ${Number.isFinite(edge) ? `<span class="value-badge ${edge > 0.06 ? 'strong' : 'good'}">${edge >= 0 ? '+' : ''}${esc((edge * 100).toFixed(1))}% probability edge</span>` : ''}
            </div>
            <div class="match-read-selection-quote">
              <span class="match-read-price"><span class="market-line-odds mono">${Number.isFinite(odds) ? esc(String(odds)) : '—'}</span>${bookmaker ? `<span class="match-read-bookmaker">${esc(bookmaker)}</span>` : ''}</span>
              ${addButton}
            </div>
            ${explanation ? `<div class="match-read-selection-explanation">
              ${[reasoning, explanation.uncertainty, explanation.price_conditions]
                .filter(line => line && !sharedLines.includes(line))
                .map(line => `<p>${esc(line)}</p>`).join('')}
              ${!quoteFresh ? '<p>Quote expired. Wait for a current price.</p>' : ''}
            </div>` : ''}
          </div>`;
        }).join('')}</div>${sharedLines.length ? `<div class="match-read-shared"><p class="match-read-shared-title">Applies to every selection</p>${sharedLines.map(line => `<p>${esc(line)}</p>`).join('')}</div>` : ''}`
      : `<p class="match-read-no-selection">${esc(noBetCopy)}</p>`;
    container.innerHTML = `
      <section class="match-read-summary" aria-label="Published Match Read">
        <div class="match-read-summary-head">${updateLabel}</div>
        ${this._matchReadResearch(f)}
        ${actionable}
        ${f.selectionRelationship ? `<p class="match-read-relationship">${esc(f.selectionRelationship)}</p>` : ''}
      </section>
    `;
    container.querySelectorAll('[data-match-read-add]').forEach(button => {
      button.addEventListener('click', () => {
        const selection = selections[Number(button.dataset.matchReadAdd)];
        const odds = Number(selection?.odds);
        if (!selection || f.status !== 'recommended' || !Number.isFinite(odds) || odds <= 1) return;
        if (selection.explanation?.expires_at && !(Date.parse(selection.explanation.expires_at) > Date.now())) {
          button.disabled = true;
          button.textContent = 'Quote expired';
          return;
        }
        const added = slip.add(
          f.home + ' vs ' + f.away,
          selection.pick,
          odds,
          'Match Read',
          { fixtureId: f.id },
        );
        if (added === false) {
          button.innerHTML = addButtonContent(false, true);
          button.classList.remove('added');
        } else if (added === true) {
          button.innerHTML = addButtonContent(true, true);
          button.classList.add('added');
        }
      });
    });
  },

  // The read's own research: thesis, model figures and key points.
  _matchReadResearch(f) {
    // A key point is dropped when every figure in it already appears in the thesis.
    const thesisText = String(f.briefing?.summary || f.thesis || '');
    const allPoints = Array.isArray(f.briefing?.bullets) ? f.briefing.bullets : [];
    const restatesThesis = point => {
      const figures = String(point).match(/\d+(?:\.\d+)?/g) || [];
      return thesisText && figures.length > 0 && figures.every(figure => thesisText.includes(figure));
    };
    const keyPoints = allPoints.filter(point => !restatesThesis(point) && !restatesFigures(point, f.metrics));
    return `
      <p class="match-read-thesis">${esc(f.briefing?.summary || f.thesis || 'No fixture-level briefing is available yet.')}</p>
      ${figuresMarkup(f.metrics, f.home, f.away, 'match-read-figures')}
      ${keyPoints.length ? `<ul class="match-read-key-points">${keyPoints.map(point => `<li>${esc(point)}</li>`).join('')}</ul>` : ''}`;
  },

  // The recommendation layer's match page: Spix's picks, Value, Explore the match,
  // then the Match Read's research. Its Value list replaces the old selection list.
  _renderRecommendationsPage(f, container) {
    container.innerHTML = `${f.isPreview ? renderPreviewNote(f, f.previewMode) : ''}
      <div class="recs" id="recsBlock"></div>
      <section class="match-read-summary" aria-labelledby="recsResearch">
        <h2 class="recs-title recs-head" id="recsResearch">The Match Read</h2>
        ${this._matchReadResearch(f)}
      </section>`;
    this._paintRecommendations(f);
    if (container.dataset.recsBound) return;
    container.dataset.recsBound = '1';
    container.addEventListener('click', event => {
      const match = this.currentMatch;
      if (!match?.recommendations) return;
      const tab = event.target.closest('[data-recs-tab]');
      const fam = event.target.closest('[data-recs-fam]');
      const step = event.target.closest('[data-recs-step]');
      const add = event.target.closest('[data-recs-add]');
      const evidence = event.target.closest('[data-recs-evidence]');
      const info = event.target.closest('[data-recs-info]');
      if (info) {
        // The "i" opens and closes its line in place, with no repaint.
        const line = document.getElementById(info.dataset.recsInfo);
        if (line) line.hidden = !line.hidden;
        info.setAttribute('aria-expanded', String(!!line && !line.hidden));
      } else if (fam) {
        // D161: a family opens on the market last open in it, else its first.
        const view = this._recsView(match);
        view.fam = fam.dataset.recsFam;
        view.open = recsWideOpen(match.recommendations, match.home, match.away, { ...view, open: null })?.market?.market || null;
        this._paintRecommendations(match);
      } else if (tab) {
        const view = this._recsView(match);
        view.open = tab.dataset.recsTab;
        const opened = match.recommendations.options_list === 'wide.v1'
          ? recsWideOpen(match.recommendations, match.home, match.away, { ...view, fam: null }) : null;
        if (opened) {
          view.fam = opened.family.id;
          view.famOpen[opened.family.id] = view.open;
        }
        this._paintRecommendations(match);
      } else if (step && !step.disabled) this._recsStep(match, Number(step.dataset.recsStep));
      else if (add) this._recsAdd(match, add.dataset.recsAdd);
      else if (evidence) this._openEvidenceSheet(match, evidence.dataset.recsEvidence);
    });
    // A pick's past matches stay open when the lists are drawn again. `toggle` does not bubble.
    container.addEventListener('toggle', event => {
      const past = event.target.dataset?.recsPast;
      if (past !== undefined && this.currentMatch) this._recsView(this.currentMatch).past[past] = event.target.open;
    }, true);
    // On phones a sideways swipe over the line moves it, like the − / + buttons.
    let touch = null;
    container.addEventListener('touchstart', event => {
      touch = event.target.closest('[data-recs-swipe]') ? event.touches[0] : null;
      if (touch) touch = { x: touch.clientX, y: touch.clientY };
    }, { passive: true });
    container.addEventListener('touchend', event => {
      if (!touch || !this.currentMatch?.recommendations) return;
      const end = event.changedTouches[0];
      const dx = end.clientX - touch.x, dy = end.clientY - touch.y;
      touch = null;
      if (Math.abs(dx) > 48 && Math.abs(dx) > Math.abs(dy) * 1.5) this._recsStep(this.currentMatch, dx < 0 ? 1 : -1);
    }, { passive: true });
  },

  _recsView(f) {
    this._recsViews = this._recsViews || {};
    return (this._recsViews[f.id] = this._recsViews[f.id] || { open: null, line: {}, fam: null, famOpen: {}, past: {} });
  },

  _recsSlipKey(f, leg) {
    return `${f.home} vs ${f.away}|${leg.label}`;
  },

  // Redraws the lists and the explorer, keeping keyboard focus on the same control.
  _paintRecommendations(f) {
    const host = document.getElementById('recsBlock');
    if (!host || !f.recommendations) return;
    const active = document.activeElement;
    const focusKey = active && host.contains(active)
      ? ['recsFam', 'recsTab', 'recsStep', 'recsAdd'].find(key => active.dataset[key] !== undefined)
      : null;
    const focusValue = focusKey ? active.dataset[focusKey] : null;
    const view = { ...this._recsView(f), added: leg => slip.legs.some(l => l.key === this._recsSlipKey(f, leg)) };
    const swiped = host.querySelector('.recs-strip')?.scrollLeft || 0;
    host.innerHTML = renderRecommendations(f, { ...view, leagueName: code => this.LEAGUES.find(l => l.id === code)?.name || code })
      + renderMarketExplorer(f, view);
    if (swiped) host.querySelector('.recs-strip').scrollLeft = swiped; // the card just added stays in view
    if (!focusKey) return;
    const attr = focusKey.replace(/[A-Z]/g, c => `-${c.toLowerCase()}`);
    const target = [...host.querySelectorAll(`[data-${attr}]`)].find(el => el.dataset[focusKey] === focusValue && !el.disabled)
      || host.querySelector('[data-recs-step]:not([disabled])');
    if (target) target.focus();
  },

  _recsStep(f, delta) {
    const view = this._recsView(f);
    const markets = f.recommendations.markets || [];
    const market = f.recommendations.options_list === 'wide.v1'
      ? recsWideOpen(f.recommendations, f.home, f.away, view)?.market
      : markets.find(m => m.market === view.open) || markets[0];
    if (!market || RECS_TILE_MARKETS.has(market.market)) return;
    const last = recsStepperPairs(market).length - 1;
    if (last < 0) return; // double chance and the half results have no lines
    view.line[market.market] = Math.min(Math.max(recsLineIndex(market, view.line[market.market], recsMostLikelyOption(f.recommendations, market)) + delta, 0), last);
    this._paintRecommendations(f);
  },

  // The matches behind one evidence row, in a modal sheet; a tap outside it, Close or Escape shuts it.
  _openEvidenceSheet(f, ref) {
    const html = renderEvidenceSheet(f, ref, { leagueName: code => this.LEAGUES.find(l => l.id === code)?.name || code });
    if (!html) return;
    let sheet = document.getElementById('recsSheet');
    if (!sheet) {
      sheet = document.createElement('dialog');
      sheet.id = 'recsSheet';
      sheet.className = 'recs-sheet';
      sheet.setAttribute('aria-labelledby', 'recsSheetTitle');
      document.body.appendChild(sheet);
      sheet.addEventListener('click', event => {
        if (event.target === sheet || event.target.closest('[data-recs-sheet-close]')) sheet.close();
      });
    }
    sheet.innerHTML = `<div class="recs-sheet-body">${html}</div>`;
    sheet.showModal();
  },

  _recsAdd(f, ref) {
    const block = f.recommendations;
    const [kind, first, second] = String(ref).split(':');
    let leg = null;
    if (kind === 'ml') leg = block.most_likely?.[Number(first)];
    else if (kind === 'value' && block.value?.[Number(first)]) leg = recsValueLeg(block.value[Number(first)], block);
    else if (kind === 'opt') leg = (block.markets || []).find(m => m.market === first)?.options?.[Number(second)];
    if (!leg) return;
    slip.add(`${f.home} vs ${f.away}`, leg.label, leg.typical_price ?? null, recsMarketName(leg.market), {
      fixtureId: f.id,
      leg: { market: leg.market, side: leg.side, line: leg.line, chance: leg.chance, worth: leg.worth ?? null },
      grid: block.score_grid || null,
      match: { home: f.home, away: f.away, kickoff: f.kickoff || null, league: f.league || null },
    });
  },

  _buildMarketTabs(f) {
    const tabs = document.getElementById('marketTabs');
    tabs.innerHTML = '';
    const marketLabels = MARKET_LABELS;
    Object.keys(f.markets).forEach(mk => {
      const btn = document.createElement('button');
      btn.className = 'market-tab' + (mk === this.currentMarketTab ? ' active' : '');
      btn.textContent = marketLabels[mk] || mk;
      btn.setAttribute('aria-pressed', String(mk === this.currentMarketTab));
      btn.onclick = () => {
        this.currentMarketTab = mk;
        tabs.querySelectorAll('.market-tab').forEach(b => {
          b.classList.remove('active'); b.setAttribute('aria-pressed', 'false');
        });
        btn.classList.add('active');
        btn.setAttribute('aria-pressed', 'true');
        this._renderMarkets(f, mk);
      };
      tabs.appendChild(btn);
    });
    tabs.classList.toggle('hidden', !Object.keys(f.markets).length);
  },

  _renderMarkets(f, marketKey) {
    const lines = f.markets[marketKey] || [];
    const container = document.getElementById('matchMarkets');
    const marketLabels = MARKET_LABELS;
    if (!lines.length) {
      container.innerHTML = '<div class="empty-state"><p>This market is not available for the fixture.</p></div>';
      return;
    }
    container.innerHTML = `
      <div class="market-card">
        <div class="market-card-header">
          <span class="market-card-title">${esc(marketLabels[marketKey] || marketKey)}</span>
        </div>
        ${lines.map((line, index) => {
          const slipKey = `${f.home} vs ${f.away}|${line.pick}`;
          const inSlip = slip.legs.find(l => l.key === slipKey);
          const confidence = line.rec ? `<span class="conf-badge ${esc(line.conf)}">${esc(line.conf.toUpperCase())}</span>` : '<span class="market-no-bet">NO BET</span>';
          const edge = line.rec && line.edge !== null ? `<span class="value-badge ${line.edge > 6 ? 'strong' : 'good'}">+${esc(line.edge.toFixed(1))}%</span>` : '';
          const addButton = line.rec && Number.isFinite(line.odds)
            ? `<button class="market-add-btn${inSlip ? ' added' : ''}" data-market-add="${index}">${addButtonContent(Boolean(inSlip), true)}</button>`
            : '';
          return `<div class="market-line${line.rec ? ' recommended' : ''}">
            <div class="market-line-left">
              <span class="market-line-pick">${esc(line.pick)}</span>
              ${line.proj ? `<span class="market-line-proj">${esc(line.proj)}</span>` : ''}
              ${confidence}
              ${edge}
              ${line.reason ? `<span class="market-line-reason">${esc(line.reason)}</span>` : ''}
            </div>
            <div class="market-line-right">
              <span class="market-line-odds mono">${line.odds ? esc(String(line.odds)) : '—'}</span>
              ${addButton}
            </div>
          </div>`;
        }).join('')}
      </div>
    `;
    container.querySelectorAll('[data-market-add]').forEach(button => {
      const line = lines[Number(button.dataset.marketAdd)];
      button.addEventListener('click', () => this._toggleSlipFromMarket(f.id, line.pick, line.odds));
    });
  },

  _toggleSlipFromMarket(fxId, pick, odds) {
    const f = this.fixtures.find(x => String(x.id) === String(fxId)) || this.fixtureIndex[String(fxId)];
    if (!f || !Number.isFinite(odds)) return;
    if (!this._matchReadQuoteUsable(f, pick, odds)) {
      showToast('This selection needs a current verified price.', 'error');
      return;
    }
    const slipKey = `${f.home} vs ${f.away}|${pick}`;
    const added = slip.add(f.home + ' vs ' + f.away, pick, odds, 'Market', { fixtureId: f.id });
    document.querySelectorAll('[data-market-add]').forEach(btn => {
      if (added === false) { btn.innerHTML = addButtonContent(false, true); btn.classList.remove('added'); }
      else if (added === true) { btn.innerHTML = addButtonContent(true, true); btn.classList.add('added'); }
    });
  },

  _renderBestBets(state = {}) {
    const container = document.getElementById('bestBetsContainer');
    if (!container) return;
    if (state.loading) {
      container.innerHTML = window.spixLoader?.('prices', {label: 'Ranking the clearest matchday opportunities'})
        ?? '<div class="empty-state"><p>Ranking the clearest matchday opportunities…</p></div>';
      return;
    }
    if (state.error) {
      container.innerHTML = `<div class="error-state"><p>${esc(state.error)}</p><button class="retry-btn" onclick="appModule._loadMatchday()">Try again</button></div>`;
      return;
    }
    if (!this.bestBets.length) {
      const message = state.emptyMessage || 'No medium- or high-confidence recommendations for this selection.';
      const hint = state.emptyHint || 'No bet is a valid result when the current lines do not qualify.';
      container.innerHTML = `<div class="empty-state"><p>${esc(message)}</p><span class="empty-state-hint">${esc(hint)}</span></div>`;
      return;
    }
    const league = id => this.LEAGUES.find(l => l.id === id) || { name: id };
    const notice = state.notice
      ? `<p class="empty-state-hint" style="margin:0 0 16px">${esc(state.notice)}</p>`
      : '';
    container.innerHTML = notice + this.bestBets.map(f => {
      const slipKey = `${f.home} vs ${f.away}|${f.pick}`;
      const inSlip = slip.legs.find(l => l.key === slipKey);
      const updateLabel = f.isMatchRead && f.update?.is_updated && f.update?.label
        ? `<span class="match-read-update-label">${esc(f.update.label)}</span>`
        : '';
      const leagueInfo = league(f.league);
      const crest = leagueInfo.logo
        ? `<img src="${esc(leagueInfo.logo)}" alt="">`
        : `<span class="best-bet-crest-text" aria-hidden="true">${esc(String(leagueInfo.name || '').slice(0, 3))}</span>`;
      const market = marketLabel(f.market);
      return `<div class="fixture-row best-bet-row">
        <span class="best-bet-crest" title="${esc(leagueInfo.name)}">${crest}<span class="sr-only">${esc(leagueInfo.name)}</span></span>
        <div class="fixture-match">
          <button class="fixture-teams" type="button" data-best-bet-open aria-label="Open Match Read: ${esc(f.home)} versus ${esc(f.away)}">${esc(f.home)} <span class="fixture-vs">v</span> ${esc(f.away)}</button>
          <div class="fixture-meta-line"><span class="best-bet-pick">${market ? `<span class="best-bet-market">${esc(market)}:</span> ` : ''}<span class="best-bet-value">${esc(f.pick)}</span></span>${updateLabel}</div>
        </div>
        <span class="conf-badge ${esc(f.conf)}">${esc(f.conf.toUpperCase())}</span>
        <span class="fixture-odds-val mono">${Number.isFinite(f.odds) ? esc(String(f.odds)) : '—'}</span>
        <span class="fixture-edge mono edge-pos">${Number.isFinite(f.edge) ? `${f.edge >= 0 ? '+' : ''}${esc(f.edge.toFixed(1))}%` : '—'}</span>
        <button class="fixture-add-btn${inSlip ? ' added' : ''}" data-best-bet-add="${esc(f.id)}">${addButtonContent(Boolean(inSlip), false)}</button>
      </div>`;
    }).join('');
    // Rows open the read on click; the team-name button is the keyboard entry point.
    container.querySelectorAll('.fixture-row').forEach((row, index) => {
      const fixture = this.bestBets[index];
      row.addEventListener('click', () => this._showMatch(fixture.id));
    });
    container.querySelectorAll('[data-best-bet-add]').forEach(button => {
      button.addEventListener('click', event => {
        event.stopPropagation();
        this._toggleSlipFromFixture(button.dataset.bestBetAdd);
      });
    });
  }
};

const app = appModule;
// The match page's Add buttons follow the slip, whichever side changed it.
slip.onChange = () => {
  if (app.currentMatch?.recommendations) app._paintRecommendations(app.currentMatch);
};
document.addEventListener('research-navigate', event => {
  router.go('app', 'research', null, event.detail.route);
});
document.addEventListener('research-back', () => router.backToBoard());
window.matchMedia('(max-width: 1100px)').addEventListener('change', () => slip.researchBar());
// The Research Area's match view adds the read's option the way the match page's Explore options do (D107).
document.addEventListener('research-add-leg', event => {
  const { fixture, leg } = event.detail || {};
  if (!fixture || !leg) return;
  slip.add(`${fixture.home} vs ${fixture.away}`, leg.label, leg.typical_price ?? null, recsMarketName(leg.market), {
    fixtureId: String(fixture.event_id),
    leg: { market: leg.market, side: leg.side, line: leg.line, chance: leg.chance, worth: leg.worth ?? null },
    match: { home: fixture.home, away: fixture.away, kickoff: fixture.kickoff || null, league: fixture.league || null },
  });
});

// ``/app`` is the shareable/direct Matchday Board URL served by FastAPI.
// The same HTML shell powers the landing page, so select the board explicitly
// when someone arrives there directly instead of leaving them on the home
// screen with the league controls hidden.
const initialPath = window.location.pathname.replace(/\/+$/, '') || '/';
const initialAnchor = initialPath === '/app' ? '' : location.hash;
appModule._previewOn(); // D84: remember ?preview= before the first page change drops the query
router.go(initialPath === '/app' ? 'app' : 'landing',
  location.hash.startsWith('#research') ? 'research' : location.hash === '#best-bets' ? 'best-bets' : location.hash === '#assistant' ? 'assistant' : location.hash === '#tracked' ? 'tracked' : location.hash === '#fixtures' ? 'scores' : location.hash === '#parlays' ? 'parlays' : 'fixtures', null,
  location.hash.startsWith('#research/') ? location.hash.slice('#research/'.length) : 'players');

if (initialAnchor && document.getElementById(initialAnchor.slice(1))) {
  history.replaceState(router.state, '', '/' + location.search + initialAnchor);
  requestAnimationFrame(() => document.getElementById(initialAnchor.slice(1)).scrollIntoView({ behavior: 'instant' }));
}
