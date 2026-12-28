"""A player's next match for the Research Area's player page (tracker D167).

The club's next match as the team page shows it, Spix's picks for it as the match page shows them, what players in the
same position did in their starts against that opponent this season, and the referee's last 10 card totals. Read-only
and descriptive: the picks are the read's own, nothing is chosen or worked out afresh.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, List, Mapping, Optional

from ..research_stats import normalize_research_row
from .research_home import photo
from .research_match import card_total, referee_spellings
from .research_profiles import POSITION_LABELS, add_known, iso, most_common_position, starter
from .research_upcoming import Read, kickoff_utc, match_entry, refs_for

SCHEMA_VERSION = "research-player-next.v1"
MIN_MINUTES, REFEREE_MATCHES = 45, 10


def picks_of(read: Optional[Read]) -> List[Any]:
    """The card's Spix's picks, or none while the read is not out."""
    block = read[0].get("recommendations") if read else None
    return list(block.get("most_likely") or []) if isinstance(block, Mapping) else []


def start(row: Mapping[str, Any]) -> dict:
    row = normalize_research_row("player", row)
    return {"player_id": row["player_id"], "name": row["name"], "photo_url": photo(row["api_football_id"]),
            "team": row["team_name"], "date": iso(row["kickoff_utc"]), "minutes": row["minutes"],
            "shots": row["shots_total"], "shots_on_target": row["shots_on"], "goals": row["goals"],
            "assists": row["assists"], "fouls_committed": row["fouls_committed"], "fouls_drawn": row["fouls_drawn"],
            "tackles": row["tackles"], "cards": add_known(row["yellow_cards"], row["red_cards"])}


class ResearchNextService:
    def __init__(self, repo, *, load_read: Callable[[str], Optional[Read]], now: Callable[[], datetime],
                 outlook_hours: int):
        self.repo, self.load_read, self.now, self.outlook_hours = repo, load_read, now, outlook_hours

    def player(self, player_id: int) -> dict:
        now = self.now()
        with self.repo.session_factory() as session:
            if not self.repo.subject(session, "player", player_id):
                raise LookupError("Unknown player")
            club = self.repo.player_club(session, player_id)
            rows = self.repo.upcoming(session, now=now, limit=1, team_id=club["team_id"]) if club else []
            # A player last seen two seasons ago has no known club today, so his old club's match is not his.
            if not rows or club["year"] < rows[0]["season_year"] - 1:
                return {"schema_version": SCHEMA_VERSION, "match": None, "picks": [], "opponent": None,
                        "referee": None}
            row = rows[0]
            refs = refs_for(self.repo, session, [row["referee"]])
            opponent = self._opponent(session, player_id, club, row, now)
            referee = self._referee(session, row, refs.get(row["referee"]), now)
        read = self.load_read(str(row["api_football_id"]))
        return {"schema_version": SCHEMA_VERSION,
                "match": match_entry(row, refs, load_read=lambda _: read, now=now, outlook_hours=self.outlook_hours,
                                     team_id=club["team_id"]),
                "picks": picks_of(read), "opponent": opponent, "referee": referee}

    def _opponent(self, session, player_id, club, row, now) -> dict:
        side = "away" if row["home_team_id"] == club["team_id"] else "home"
        opponent_id, year = row[f"{side}_team_id"], row["season_year"]
        position = most_common_position(self.repo.player_positions(session, player_id, year=club["year"]))
        known = position != "unknown"
        starts = self.repo.starts_against(session, opponent_id, year=year, position=position, before=now,
                                          min_minutes=MIN_MINUTES) if known else []
        return {"id": opponent_id, "name": row[f"{side}_name"], "position": position if known else None,
                "position_label": POSITION_LABELS.get(position),
                "matches": self.repo.finished_count(session, opponent_id, year=year, before=now),
                "starts": [start(r) for r in starts if starter(r)[0]]}

    def _referee(self, session, row, ref, now) -> Optional[dict]:
        if ref is None:
            return None
        names = referee_spellings(self.repo, session, ref["referee_key"], raw=row["referee"], year=row["season_year"])
        played = self.repo.referee_recent(session, names, before=now, limit=REFEREE_MATCHES)
        last = [{"date": iso(r["kickoff_utc"]), "cards": card_total(r)} for r in played]
        return {**ref, "last": [m for m in last if m["cards"] is not None]}
