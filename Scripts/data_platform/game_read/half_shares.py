"""New-markets bench (D158, plan 2026-12-18-new-markets-bench task 2): each league's first-half goal shares and the
spread of team corners and cards, fitted once on football-data's seasons before the judged year and committed, as
``margins.json`` is.

- ``h1_share_home`` / ``h1_share_away``: the home (away) side's first-half goals over its full-time goals, 2019–2024
  (the seasons where football-data has its own market average, which the market-split model also leans on).
- ``corners_alpha`` / ``cards_alpha``: the negative binomial's extra spread (variance = mean + alpha × mean²) of one
  team's corners (cards on Spix's count: a yellow 1, a red 2) in one match, around that team's own mean at that venue
  in that season, 2017–2024 (football-data has corners and cards for every match from 2017). 0 means no spread beyond
  Poisson's.

    python -m Scripts.data_platform.game_read.half_shares   # refits and rewrites half_shares.json
"""
from __future__ import annotations

import json
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple

from .history import BENCH_DB, connect

FILE = Path(__file__).with_name("half_shares.json")
SHARES, DISPERSION = (2019, 2024), (2017, 2024)


def rows(path: Path = BENCH_DB) -> List[Dict[str, Any]]:
    columns = ("competition", "season", "home", "away", "fthg", "ftag", "hthg", "htag", "hc", "ac", "hy", "ay", "hr",
               "ar")
    with closing(connect(path)) as conn:
        found = conn.execute("SELECT competition, season, home_name, away_name, fthg, ftag, hthg, htag, hc, ac, hy, ay,"
                             " hr, ar FROM matches WHERE fthg IS NOT NULL AND ftag IS NOT NULL").fetchall()
    return [dict(zip(columns, r)) for r in found]


def _alpha(groups: Mapping[Any, List[int]]) -> float:
    """Method of moments around each group's own mean: sum((x - m)² - m) / sum(m²), never below 0."""
    excess, scale = 0.0, 0.0
    for values in groups.values():
        mean = sum(values) / len(values)
        excess += sum((x - mean) ** 2 - mean for x in values)
        scale += mean ** 2 * len(values)
    return max(0.0, excess / scale) if scale else 0.0


def _within(season: int, seasons: Tuple[int, int]) -> bool:
    return seasons[0] <= season <= seasons[1]


def fit(matches: Iterable[Mapping[str, Any]], *, seasons: Tuple[int, int] = SHARES,
        dispersion_seasons: Tuple[int, int] = DISPERSION) -> Dict[str, Dict[str, Any]]:
    goals: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])  # h1 home, ft home, h1 away, ft away, matches
    corners: Dict[str, Dict[tuple, List[int]]] = defaultdict(lambda: defaultdict(list))
    cards: Dict[str, Dict[tuple, List[int]]] = defaultdict(lambda: defaultdict(list))
    for m in matches:
        comp = m["competition"]
        if _within(m["season"], seasons) and m.get("hthg") is not None and m.get("htag") is not None:
            g = goals[comp]
            g[0] += m["hthg"]
            g[1] += m["fthg"]
            g[2] += m["htag"]
            g[3] += m["ftag"]
            g[4] += 1
        if not _within(m["season"], dispersion_seasons):
            continue
        for venue, team, c, y, r in (("H", m["home"], "hc", "hy", "hr"), ("A", m["away"], "ac", "ay", "ar")):
            key = (m["season"], team, venue)
            if m.get(c) is not None:
                corners[comp][key].append(m[c])
            if m.get(y) is not None and m.get(r) is not None:
                cards[comp][key].append(m[y] + 2 * m[r])
    out = {}
    for comp in sorted(set(goals) | set(corners)):
        g = goals.get(comp, [0, 0, 0, 0, 0])
        out[comp] = {"h1_share_home": round(g[0] / g[1], 4) if g[1] else None,
                     "h1_share_away": round(g[2] / g[3], 4) if g[3] else None, "matches": g[4],
                     "corners_alpha": round(_alpha(corners.get(comp, {})), 4),
                     "cards_alpha": round(_alpha(cards.get(comp, {})), 4)}
    return out


def load(path: Path = FILE) -> Dict[str, Any]:
    return json.loads(Path(path).read_text())


def main() -> int:
    found = {"seasons": {"shares": list(SHARES), "dispersion": list(DISPERSION)}, "competitions": fit(rows())}
    FILE.write_text(json.dumps(found, indent=1, sort_keys=True) + "\n")
    for comp, f in found["competitions"].items():
        print(f"{comp}: first-half share home {f['h1_share_home']}, away {f['h1_share_away']} ({f['matches']} matches);"
              f" corners alpha {f['corners_alpha']}, cards alpha {f['cards_alpha']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
