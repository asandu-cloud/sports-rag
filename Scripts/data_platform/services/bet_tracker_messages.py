"""What the bet tracker says (tracker D143): the messages that follow from a bet's legs changing between two polls.

- **Decisions** (everyone, the default): a leg won or lost early, a match's full time with its legs, the bet finished,
  a correction when a decided leg reopens, and "can't follow" once.
- **Every update** adds progress (a count or the score moving) and a correction when a count goes down.
- **The live message**, one per bet, is edited in place without a sound.

Plain words, team names as Spix shows them, minutes as 61'. Never a price, odds, cash-out, a bookmaker link, another bet,
or sympathy and excitement that push the next bet (the plan's section 5). Cards say "on Spix's count", since a
bookmaker can count them differently: the total, each team's cards and the cards handicap (D158), the handicap with
both teams' counts (the store adds them to its legs).
"""
from __future__ import annotations

import hashlib
from datetime import datetime, time, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional
from zoneinfo import ZoneInfo

from .bet_tracker_rules import DECIDED, FINISHED, PAST_90

LONDON = ZoneInfo("Europe/London")
MARK = {"won": "✓", "half_won": "½", "lost": "✗", "half_lost": "½", "stake_back": "↺", "void": "↺",
        "live": "●", "waiting": "○", "unknown": "?"}
HEADING = {"won": "Leg won", "half_won": "Leg half won", "lost": "Leg lost", "half_lost": "Leg half lost",
           "stake_back": "Stake back", "void": "Leg void"}
KIND = {"won": "won", "half_won": "won", "lost": "lost", "half_lost": "lost", "stake_back": "void", "void": "void"}
TEAM_CARDS = {"home_cards": "home_team", "away_cards": "away_team"}  # D158: the team whose cards a leg counts
CARDS = ("cards", *TEAM_CARDS, "cards_spreads")


def _match(leg: Mapping[str, Any]) -> str:
    return f"{leg.get('home_team')} v {leg.get('away_team')}"


def _score(leg: Mapping[str, Any]) -> str:
    score = leg.get("score") or {}
    return f"{score.get('home')}–{score.get('away')}" if score.get("home") is not None else ""


def _minute(leg: Mapping[str, Any]) -> str:
    return f", {leg['minute']}'" if leg.get("minute") is not None and leg.get("match_status") not in FINISHED else ""


def _count_words(leg: Mapping[str, Any], *, of_needed: bool = True) -> str:
    """The leg's count in plain words: "3 of 4" for a live Over, "2 goals" otherwise, the score for a result."""
    market, count = leg.get("market"), leg.get("count")
    if market in TEAM_CARDS and count is not None:
        return f"{leg.get(TEAM_CARDS[market])} {count} card{'' if count == 1 else 's'}"
    if market == "cards_spreads":
        cards = _cards(leg)
        return f"{leg.get('home_team')} {cards[0]}, {leg.get('away_team')} {cards[1]} cards" if cards else ""
    if market in ("goals", "cards", "corners") and count is not None:
        if of_needed and leg.get("needed"):
            return f"{count} of {leg['needed']}"
        noun = {"goals": "goal", "cards": "card", "corners": "corner"}[market]
        return f"{count} {noun}{'' if count == 1 else 's'}"
    return _score(leg)


def _spix_count(leg: Mapping[str, Any]) -> str:
    return " on Spix's count" if leg.get("market") in CARDS else ""


def _key(*parts: Any) -> str:
    return ":".join(str(part) for part in parts)


def _progress(leg: Mapping[str, Any]) -> str:
    head = f"{leg['label']} · {_match(leg)}{_minute(leg)}"
    words = _count_words(leg)
    if leg.get("market") == "cards_spreads":
        return f"{head}\n{words}{_spix_count(leg)}."
    if leg.get("market") in ("goals", "cards", "corners", *TEAM_CARDS):
        if leg.get("needed"):
            left = leg["needed"] - (leg.get("count") or 0)
            return f"{head}\n{words}{_spix_count(leg)}. {left} more needed."
        return f"{head}\n{words}{_spix_count(leg)} so far."
    return f"{head}\nScore {words}."


def _cards(leg: Mapping[str, Any]) -> Optional[tuple]:
    """A cards handicap leg's (home, away) cards on Spix's count, or None before they are known."""
    pair = leg.get("cards")
    return tuple(pair) if pair and len(pair) == 2 and None not in pair else None


def _decision(leg: Mapping[str, Any], *, early: bool) -> str:
    state = leg["state"]
    head = f"{MARK[state]} {HEADING[state]} · {_match(leg)}{_minute(leg)}"
    words = _count_words(leg, of_needed=False)
    if not words and leg.get("market") == "cards_spreads":
        body = f"{leg['label']}."
    else:
        body = f"{leg['label']}: {words}{_spix_count(leg)}."
    if early and state in ("won", "lost"):
        body += f" This leg is {state} whatever happens next."
    if leg.get("note"):
        body += f" {leg['note']}"
    return f"{head}\n{body}"


def _record(legs: Iterable[Mapping[str, Any]]) -> str:
    legs = list(legs)
    won = sum(leg["state"] in ("won", "half_won") for leg in legs)
    lost = sum(leg["state"] in ("lost", "half_lost") for leg in legs)
    back = sum(leg["state"] in ("stake_back", "void") for leg in legs)
    to_play = len(legs) - won - lost - back
    parts = [f"{won} of {len(legs)} legs won"]
    if lost:
        parts.append(f"{lost} lost")
    if back:
        parts.append(f"{back} stake back")
    if to_play:
        parts.append(f"{to_play} to play")
    return ", ".join(parts)


def _full_time(bet: Mapping[str, Any], event_id: str) -> str:
    legs = [leg for leg in bet["legs"] if leg["event_id"] == event_id]
    first = legs[0]
    lines = [f"Full time · {_match(first)} {_score(first)}".rstrip()]
    for leg in legs:
        count = f" ({leg['count']})" if leg.get("market") in ("goals", "cards", "corners", *TEAM_CARDS) and leg.get("count") is not None else ""
        if leg.get("market") == "cards_spreads" and _cards(leg):
            count = " ({}–{})".format(*_cards(leg))
        lines.append(f"{MARK.get(leg['state'], '?')} {leg['label']}{count}")
    lines.append(f"{bet.get('name') or 'Your bet'}: {_record(bet['legs'])}.")
    return "\n".join(lines)


def compose(before: Mapping[str, Any], after: Mapping[str, Any], *, mode: str,
            finished: bool = False) -> List[Dict[str, Any]]:
    """The pings between two readings of one bet: ``[{kind, level, text, key}]``, ``level`` being ``decision`` or
    ``progress``. ``finished`` says this poll closed the bet."""
    old = {leg["id"]: leg for leg in before["legs"]}
    messages: List[Dict[str, Any]] = []
    full_time: List[str] = []

    def add(kind: str, level: str, text: str, key: str) -> None:
        if level == "decision" or mode == "every":
            messages.append({"kind": kind, "level": level, "text": text, "key": _key(after["id"], key)})

    for leg in after["legs"]:
        was = old.get(leg["id"]) or leg
        state, previous = leg["state"], was["state"]
        ended = leg.get("match_status") in FINISHED or leg.get("match_status") in PAST_90
        was_ended = was.get("match_status") in FINISHED or was.get("match_status") in PAST_90
        if ended and not was_ended and leg["event_id"] not in full_time:
            full_time.append(leg["event_id"])
        if previous in DECIDED and state not in DECIDED:
            add("correction", "decision",
                f"↩ Correction · {_match(leg)}\n{leg['label']} is open again: {_count_words(leg)}{_spix_count(leg)} "
                f"after a correction.", _key(leg["id"], "reopened", previous, leg.get("count")))
            continue
        if state in DECIDED and previous != state:
            if not ended:  # decided at full time: the full-time message carries it
                add(KIND[state], "decision", _decision(leg, early=True), _key(leg["id"], state, leg.get("count")))
            continue
        if state == "unknown" and previous != "unknown" and leg.get("note"):
            add("cant_follow", "decision", f"{leg['label']} · {_match(leg)}\n{leg['note']}",
                _key(leg["id"], "cant_follow"))
            continue
        if state == "live" and leg.get("market") == "cards_spreads":
            # either team's card is news; a count going down is a correction, the other team's card is not
            now_cards, was_cards = _cards(leg), _cards(was)
            if now_cards and was_cards and now_cards != was_cards:
                if any(n < w for n, w in zip(now_cards, was_cards)):
                    add("correction", "progress",
                        f"↩ Correction · {_match(leg)}\n{leg['label']} is back to {_count_words(leg)}"
                        f"{_spix_count(leg)}.", _key(leg["id"], "down", *now_cards))
                else:
                    add("progress", "progress", _progress(leg), _key(leg["id"], "cards", *now_cards))
            continue
        if state == "live" and leg.get("count") is not None and was.get("count") is not None:
            if leg["count"] < was["count"] and leg["market"] in ("goals", "cards", "corners", "btts", *TEAM_CARDS):
                add("correction", "progress",
                    f"↩ Correction · {_match(leg)}\n{leg['label']} is back to {_count_words(leg)}{_spix_count(leg)}.",
                    _key(leg["id"], "down", leg["count"]))
            elif leg["count"] > was["count"] or (leg["market"] in ("btts", "moneyline", "spreads")
                                                 and _score(leg) != _score(was)):
                add("progress", "progress", _progress(leg), _key(leg["id"], "count", leg["count"], _score(leg)))
    for event_id in full_time:
        add("full_time", "decision", _full_time(after, event_id), _key("ft", event_id))
    if finished:
        add("finished", "decision", f"Bet finished · {after.get('name') or 'Your bet'}\n{_record(after['legs'])}.",
            "finished")
    return messages


def combine(messages: List[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """One poll's pings for one bet as one message, so a member gets one notification, not three."""
    if not messages:
        return None
    if len(messages) == 1:
        return dict(messages[0])
    order = ("finished", "full_time", "won", "lost", "void", "correction", "cant_follow", "progress")
    kind = min((m["kind"] for m in messages), key=lambda k: order.index(k) if k in order else len(order))
    key = hashlib.sha256("|".join(m["key"] for m in messages).encode()).hexdigest()[:24]
    level = "decision" if any(m["level"] == "decision" for m in messages) else "progress"
    return {"kind": kind, "level": level, "text": "\n\n".join(m["text"] for m in messages), "key": key}


def _clock(value: Optional[str]) -> str:
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return ""
    return moment.astimezone(LONDON).strftime("%H:%M") if moment.tzinfo else ""


def live_text(bet: Mapping[str, Any], *, now: datetime) -> str:
    """The bet's one self-updating message: every leg on its own line."""
    lines = [f"{bet.get('name') or 'Your bet'} · live"]
    for leg in bet["legs"]:
        state = leg["state"]
        parts = [leg["label"], _match(leg)]
        if state == "waiting":
            parts.append(_clock(leg.get("kickoff")))
        elif state == "live":
            parts.append(_count_words(leg))
            if leg.get("minute") is not None:
                parts.append(f"{leg['minute']}'")
        elif leg.get("market") in ("btts", "moneyline", "spreads"):
            parts.append(_score(leg))
        elif leg.get("market") == "cards_spreads":
            parts.append(_count_words(leg))
        elif leg.get("count") is not None:
            parts.append(str(leg["count"]))
        if leg.get("note") and state in ("unknown", "waiting", "void"):
            parts.append(leg["note"])
        lines.append(f"{MARK.get(state, '?')} " + " · ".join(part for part in parts if part))
    lines.append(f"Updated {now.astimezone(LONDON).strftime('%H:%M')}")
    return "\n".join(lines)


def live_key(bet_id: int, text: str) -> str:
    """A live message's key: its text without the time line, so an unchanged bet is not edited again."""
    body = "\n".join(text.splitlines()[:-1])
    return _key(bet_id, "live", hashlib.sha256(body.encode()).hexdigest()[:24])


def quiet_now(settings: Mapping[str, Any], now: datetime) -> bool:
    """Pings wait while the member paused them or during their quiet hours (London time)."""
    paused = settings.get("paused_until")
    if paused:
        try:
            if now < datetime.fromisoformat(str(paused).replace("Z", "+00:00")):
                return True
        except ValueError:
            pass
    start, end = settings.get("quiet_from"), settings.get("quiet_to")
    if not start or not end:
        return False
    local = now.astimezone(LONDON).time()
    begin, finish = time.fromisoformat(start), time.fromisoformat(end)
    return begin <= local < finish if begin <= finish else local >= begin or local < finish


def summary_text(held: Iterable[Mapping[str, Any]]) -> str:
    """One message for the pings held during a pause or quiet hours."""
    kinds = [item["kind"] for item in held]
    won, lost, ended = kinds.count("won"), kinds.count("lost"), kinds.count("full_time")
    parts = [f"{won} leg{'' if won == 1 else 's'} won"] if won else []
    if lost:
        parts.append(f"{lost} lost")
    if ended:
        parts.append(f"{ended} match{'' if ended == 1 else 'es'} finished")
    news = ", ".join(parts) if parts else "a few updates"
    return f"While your updates were paused: {news}.\nSend /bets for the whole picture."
