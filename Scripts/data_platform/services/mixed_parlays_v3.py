"""The parlays' third rules (tracker D182): version 2, but a card bet needs a referee clearly stricter than the league.

Version 2 set no lowest strictness, so a referee at the league's own average could be the reason for a bet that cleared
break-even on the lift every card bet gets. Over seven seasons a referee whose strictness is under 0.10 showed no more cards
than usual next time, 0.10 to 0.25 a little more, and from 0.25 clearly more.

Pure, like the other two. The numbers are ``parlays.v3``; changing one makes a new version.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from . import mixed_parlays_v2 as second
from .mixed_parlays import Bet, Fixture, Quote
from .mixed_parlays_v2 import KINDS, form, other_bet, parlays  # noqa: F401  version 2's, unchanged

VERSION = "parlays.v3"
LOWEST_STRICTNESS = 0.25  # about 0.35 cards a match above the league after 60 matches


def card_bet(fixture: Fixture, quotes: Sequence[Quote], form: Mapping[str, Any]) -> Optional[Bet]:
    if form["strictness"] is None or form["strictness"] <= LOWEST_STRICTNESS:
        return None
    return second.card_bet(fixture, quotes, form)
