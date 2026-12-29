// The app's header (D151, owner 13 Dec): from 820 px a cobalt masthead over a section row in small capitals, fixed
// on scroll; below 820 px the pop-up menu, its open section marked as in the row. The home page keeps its own header.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
// SPIX_STATIC points the checks at another copy of the files (used to prove they fail on the old look).
const STATIC = process.env.SPIX_STATIC || path.join(__dirname, '../web_app/static');
const style = fs.readFileSync(path.join(STATIC, 'style.css'), 'utf8');
const html = fs.readFileSync(path.join(STATIC, 'index.html'), 'utf8');
const app = fs.readFileSync(path.join(STATIC, 'app.js'), 'utf8');
const flat = style.replace(/\/\*[^]*?\*\//g, '');
// The body of one @media block, by its exact query.
const media = query => {
  const at = flat.indexOf(`@media ${query} {`);
  assert.ok(at >= 0, `no @media ${query}`);
  let depth = 0;
  for (let i = flat.indexOf('{', at); i < flat.length; i++) {
    if (flat[i] === '{') depth++;
    if (flat[i] === '}' && --depth === 0) return flat.slice(at, i);
  }
  throw new Error(`unclosed @media ${query}`);
};

// The section row: every name still; Home is gone (the logo leads home); the slip says what it is.
for (const name of ['Fixtures', 'Matchday', 'Parlays', 'Research Area', 'Research Assistant', 'Best Bets', 'Tracking']) {
  assert.match(html, new RegExp(`class="nav-link app-nav hidden" data-view="[a-z-]+" onclick="app\\.switchTab\\('[a-z-]+'\\)"><span class="nav-name">${name}</span>`), name);
}
assert.doesNotMatch(html, /app-home/);
assert.match(html, /id="slipToggle"[^>]*>\s*<span class="slip-toggle-label">Bet slip<\/span>\s*<span class="slip-toggle-count" id="slipToggleCount">0<\/span>/);
assert.match(html, /\/static\/style\.css\?v=parlays-20261230a/);
assert.match(html, /\/static\/app\.js\?v=[a-z]+-\d{8}[a-z]/);
console.log('header markup: ok');

// From 820 px, the app only: the row adds its height to the fixed header; open section in ink over the cobalt bar;
// no filled box on hover or for the open section.
const wide = media('(min-width: 820px)');
assert.match(wide, /body\[data-page="app"\] \{ --topbar-h: 105px; \}/);
assert.match(wide, /grid-template-rows: 56px 48px;/);
assert.match(wide, /body\[data-page="app"\] \.topbar \.nav-link\.app-nav:hover \{ color: var\(--text3\); background: none; \}/);
assert.match(wide, /body\[data-page="app"\] \.topbar \.nav-link\.app-nav\.active \{ color: var\(--text\); background: none;/);
assert.match(wide, /\.nav-link\.app-nav\.active::after \{ background: var\(--accent\); \}/);
assert.match(wide, /\.slip-toggle\.has-legs \{ background: var\(--tb-btn-bg\);/);
assert.doesNotMatch(wide, /#[0-9a-fA-F]{3,8}\b|rgb/);
// A tab lights up under the pointer and never moves, whichever tabs come later (owner, 29 Dec, D170).
const hover = media('(min-width: 820px) and (hover: hover)');
assert.match(hover, /\.nav-link\.app-nav:hover \{ color: var\(--accent-l\); \}/);
assert.match(hover, /\.nav-link\.app-nav\.active:hover \{ color: var\(--text\); \}/);
for (const [, selector, body] of flat.matchAll(/([^{}]*(?:nav-link|nav-name)[^{}]*)\{([^{}]*)\}/g)) {
  assert.doesNotMatch(body, /(?<!text-)transform|translate|rotate|scale|animation/, `${selector.trim()} stays still`);
}
assert.doesNotMatch(html + flat, /nav-roll/);
console.log('header from 820 px: ok');

// Speed (D152, owner 14 Dec): the header's grounds are solid, so a blur behind it shows nothing and only costs repaints
// on hover and scroll. Only the ?logo=old header, whose ground is see-through, keeps one.
const values = name => [...flat.matchAll(new RegExp(`${name}: ([^;]+);`, 'g'))].map(m => m[1].trim());
for (const v of [...values('--tb-bg').filter(v => v !== 'var(--header-bg)'), ...values('--surface')]) {
  assert.match(v, /^#[0-9a-fA-F]{6}$/, `${v} is solid`);
}
assert.ok(values('--header-bg').every(v => /^rgba\(.*, 0\.\d+\)$/.test(v)), 'the old header is see-through');
const blurred = [...flat.matchAll(/([^{}]+)\{[^{}]*backdrop-filter: blur/g)]
  .flatMap(m => m[1].split(',').map(s => s.trim()))
  .filter(s => /\.topbar$/.test(s));
assert.deepEqual(blurred, ['html[data-logo="old"] .topbar']);
assert.match(media('(prefers-reduced-transparency: reduce), (prefers-contrast: more)'),
  /html\[data-logo="old"\] \.topbar \{[^}]*backdrop-filter: none;/);
console.log('header speed: ok');

// Below 820 px: the row and the slip button step aside for the menu, whose open section has no filled box.
const narrow = media('(max-width: 819px)');
assert.match(narrow, /body\[data-page="app"\] \.topbar \.nav,\s*body\[data-page="app"\] \.topbar-right \.slip-toggle \{ display: none; \}/);
assert.match(narrow, /\.menu-toggle \{\s*display: grid;/);
assert.match(narrow, /\.mobile-menu-link\.active > span::after \{[^}]*background: var\(--accent\);/);
assert.doesNotMatch(narrow, /\.mobile-menu-link(\.active)?(:hover)? \{[^}]*background/);
assert.doesNotMatch(media('(max-width: 640px)'), /mobile-menu|menu-toggle/);
assert.match(app, /phone: window\.matchMedia\('\(max-width: 819px\)'\)/);
assert.match(app, /getElementById\('slipToggle'\)\?\.classList\.toggle\('has-legs', n > 0\)/);
console.log('header below 820 px: ok');
