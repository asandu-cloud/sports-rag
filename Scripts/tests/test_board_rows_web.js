// Matchday's board fills rows left to right (D170, owner 29 Dec): one league no longer fills one column and leaves the
// rest of the page empty. boardRows says where every match goes; _placeBoard writes it on the page.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const source = fs.readFileSync(path.join(__dirname, '../web_app/static/app.js'), 'utf8');
const css = fs.readFileSync(path.join(__dirname, '../web_app/static/style.css'), 'utf8').replace(/\s+/g, ' ');
const start = source.indexOf('function boardColumns('), end = source.indexOf('// The Live tab: matches in play first,', start);
const { boardColumns, boardRows } = Function(source.slice(start, end) + 'return { boardColumns, boardRows };')();
const shape = (sizes, cols) => boardRows(sizes, cols).map(row => row.map(p => `${p.group}:${p.count}`).join(' '));

// 360px cards with a 24px gap: three on the full page, two on a tablet or beside the slip, one on a phone or unseen.
assert.deepEqual([1232, 1128, 1127, 744, 743, 358, 0].map(boardColumns), [3, 3, 2, 2, 1, 1, 1]);

// 17 Dec, the owner's screenshot: 18 matches of one league take six full rows.
assert.deepEqual(shape([18], 3), Array(6).fill('0:3'));
// 30 Dec: seven, then a league of one beside the last. 29 Dec: 3, 12 and 2.
assert.deepEqual(shape([7, 1], 3), ['0:3', '0:3', '0:1 1:1']);
assert.deepEqual(shape([3, 12, 2], 3), ['0:3', '1:3', '1:3', '1:3', '1:3', '2:2']);
// 1 Jan: a league longer than a row starts beside the single match and carries on below.
assert.deepEqual(shape([1, 12], 3), ['0:1 1:2', '1:3', '1:3', '1:3', '1:1']);
// A short league never splits; a later one that fits may come first.
assert.deepEqual(shape([2, 3, 1], 3), ['0:2 2:1', '1:3']); assert.deepEqual(shape([2, 2], 3), ['0:2', '1:2']);
assert.deepEqual(shape([], 3), []); assert.deepEqual(shape([0, 2], 3), ['1:2']);

// Whatever the day: every match once and in order, no overlap, no league's matches apart, short leagues whole.
for (let n = 0, seed = 7; n < 3000; n++) {
  const rand = max => (seed = (seed * 48271) % 2147483647) % max;
  const sizes = Array.from({ length: 1 + rand(13) }, () => 1 + rand(14)), cols = 2 + rand(4), rows = boardRows(sizes, cols), seen = sizes.map(() => 0);
  const order = [];
  rows.forEach(row => {
    let used = 0;
    row.forEach(part => {
      assert.equal(part.at, used); assert.equal(part.from, seen[part.group]); assert.ok(part.count > 0);
      used += part.count; seen[part.group] += part.count;
      if (order.at(-1) !== part.group) order.push(part.group);
      if (sizes[part.group] <= cols) assert.equal(part.count, sizes[part.group]);
    });
    assert.ok(used <= cols);
  });
  assert.deepEqual(seen, sizes); assert.equal(new Set(order).size, order.length);
}

// The page: explicit places only from two columns up; the headings' order in the page stays the reading order; a
// repeated name is for the eye alone. Nothing splits the board into columns any more.
assert.doesNotMatch(css, /#fixturesContainer[^{]*\{[^}]*column-width/); assert.doesNotMatch(css + source, /is-single-league/);
assert.match(css, /#fixturesContainer\.is-rows \.league-group \{ display: contents; \}/);
const place = source.slice(source.indexOf('  _placeBoard() {'), source.indexOf('  _createMatchReadFixtureCard('));
assert.match(place, /header\.setAttribute\('aria-hidden', 'true'\)/);
assert.match(place, /container\.classList\.toggle\('is-rows', width > 1\)/);
assert.match(place, /container\.classList\.toggle\('is-quiet', width > 1 && total < width\)/);

// A quiet day's card carries the other picks, hidden until the card is wide; any other card is as before.
assert.match(css, /\.recs-board-more \{ display: none; \} \.is-quiet \.recs-board-more \{ display: flex; \}/);
assert.match(source, /every \? block\.most_likely\.slice\(1, 3\) : \[\]/);
assert.match(source, /_createMatchReadFixtureCard\(f, own, i, live, fixtures\.length < 3\)/);
console.log('test_board_rows_web: ok');
