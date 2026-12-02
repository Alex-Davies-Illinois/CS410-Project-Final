"""Aggregate Wyscout events by player into per-player stats.

Pipeline
--------
1. ``tally_match(match)``      per match: count each player's events (picklable dict)
2. ``merge_tally(accs, ...)``  sum those counts across matches
3. ``build_records(accs)``     final stats + metadata -> list of player dicts

Every stat is a plain count (or a rate computed from two counts that are also
stored). No descriptive text is generated here: ``profile`` is left as ``None``
for a separate model to fill in. Definitions are in ``data/README.md``.

Record schema (``None`` when unavailable)::

    player_id, name, position, age_at_season_start, league, profile (always None here), stats
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional

from kloppy.domain import EventType, PassQualifier, PassType, SetPieceQualifier, SetPieceType

from .data_loader import LoadedMatch, age_at_season_start, clean_name

FORWARD_PASS_MIN_DX = 0.10

DUEL_KINDS = {
    "Air duel": "aerial_duels",
    "Ground defending duel": "ground_defending_duels",
    "Ground attacking duel": "ground_attacking_duels",
    "Ground loose ball duel": "loose_ball_duels",
}

PASS_OUTCOMES_KNOWN = {"COMPLETE", "INCOMPLETE", "OUT", "OFFSIDE"}

def _tally_event(c: Counter, event) -> None:
    et = event.event_type
    result = event.result.name if getattr(event, "result", None) is not None else None
    c["events_total"] += 1

    if et == EventType.PASS:
        if SetPieceType.THROW_IN in (event.get_qualifier_values(SetPieceQualifier) or []):
            return
        if result not in PASS_OUTCOMES_KNOWN:  # outcome not recorded
            return
        completed = result == "COMPLETE"
        c["passes_attempted"] += 1
        c["passes_completed"] += completed

        start, end = event.coordinates, event.receiver_coordinates
        if start is not None and end is not None and end.x - start.x >= FORWARD_PASS_MIN_DX:
            c["forward_passes_attempted"] += 1
            c["forward_passes_completed"] += completed

        types = event.get_qualifier_values(PassQualifier) or []
        if PassType.CROSS in types:
            c["crosses_attempted"] += 1
            c["crosses_completed"] += completed
        if PassType.LAUNCH in types:
            c["long_balls_attempted"] += 1
            c["long_balls_completed"] += completed
        if PassType.SMART_PASS in types or PassType.THROUGH_BALL in types:
            c["smart_passes_attempted"] += 1
            c["smart_passes_completed"] += completed

    elif et == EventType.SHOT:
        c["shots"] += 1
        c["shots_on_target"] += result in ("GOAL", "SAVED")
        c["goals"] += result == "GOAL"

    elif et == EventType.DUEL:
        raw = getattr(event, "raw_event", None)
        kind = DUEL_KINDS.get(raw.get("subEventName")) if isinstance(raw, dict) else None
        if kind:
            c[f"{kind}_attempted"] += 1
            c[f"{kind}_won"] += result == "WON"  # LOST and NEUTRAL are not wins

    elif et == EventType.INTERCEPTION:
        c["interceptions"] += 1
    elif et == EventType.RECOVERY:
        c["recoveries"] += 1
    elif et == EventType.CLEARANCE:
        c["clearances"] += 1
    elif et == EventType.FOUL_COMMITTED:
        c["fouls_committed"] += 1
    elif et == EventType.CARD:
        card = getattr(event, "card_type", None)
        name = card.name if card is not None else ""
        if name == "FIRST_YELLOW":
            c["yellow_cards"] += 1
        elif name in ("SECOND_YELLOW", "RED"):
            c["red_cards"] += 1
    elif et == EventType.GOALKEEPER:
        c["goalkeeper_actions"] += 1


def tally_match(match: LoadedMatch) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for event in match.dataset.events:
        player = event.player
        if player is None:
            continue
        pid = str(player.player_id)
        entry = out.get(pid)
        if entry is None:
            entry = out[pid] = {
                "name": clean_name(player.full_name),
                "counts": Counter(matches_with_events=1),
                "meta": match.player_meta.get(pid, {}),
            }
        _tally_event(entry["counts"], event)
    return out


@dataclass
class PlayerAccumulator:
    name: Optional[str]
    birth_date: Optional[str]
    position: Optional[str]
    counts: Counter
    leagues: Counter


def merge_tally(accs: Dict[str, PlayerAccumulator], tally: Dict[str, dict], league: Optional[str]) -> None:
    for pid, t in tally.items():
        acc = accs.get(pid)
        if acc is None:
            acc = accs[pid] = PlayerAccumulator(None, None, None, Counter(), Counter())
        acc.name = acc.name or t["name"]
        acc.birth_date = acc.birth_date or t["meta"].get("birth_date")
        acc.position = acc.position or t["meta"].get("position")
        acc.counts.update(t["counts"])
        if league:
            acc.leagues[league] += 1

COUNT_KEYS = [
    "matches_with_events", "events_total",
    "passes_attempted", "passes_completed",
    "forward_passes_attempted", "forward_passes_completed",
    "long_balls_attempted", "long_balls_completed",
    "crosses_attempted", "crosses_completed",
    "smart_passes_attempted", "smart_passes_completed",
    "shots", "shots_on_target", "goals",
    "aerial_duels_attempted", "aerial_duels_won",
    "ground_defending_duels_attempted", "ground_defending_duels_won",
    "ground_attacking_duels_attempted", "ground_attacking_duels_won",
    "loose_ball_duels_attempted", "loose_ball_duels_won",
    "interceptions", "recoveries", "clearances",
    "fouls_committed", "yellow_cards", "red_cards", "goalkeeper_actions",
]


def _rate(num: int, den: int) -> Optional[float]:
    return round(num / den, 3) if den else None


def build_stats(counts: Counter) -> dict:
    """Counts (always present, 0 if unseen) plus rates (``None`` if no attempts)."""
    s = {k: int(counts.get(k, 0)) for k in COUNT_KEYS}
    s["pass_completion"] = _rate(s["passes_completed"], s["passes_attempted"])
    s["forward_pass_share"] = _rate(s["forward_passes_attempted"], s["passes_attempted"])
    s["shot_on_target_rate"] = _rate(s["shots_on_target"], s["shots"])
    s["aerial_duel_win_rate"] = _rate(s["aerial_duels_won"], s["aerial_duels_attempted"])
    s["ground_defending_duel_win_rate"] = _rate(
        s["ground_defending_duels_won"], s["ground_defending_duels_attempted"]
    )
    s["ground_attacking_duel_win_rate"] = _rate(
        s["ground_attacking_duels_won"], s["ground_attacking_duels_attempted"]
    )
    return s

def build_records(accs: Dict[str, PlayerAccumulator]) -> List[dict]:
    records = []
    for pid, acc in accs.items():
        records.append({
            "player_id": pid,
            "name": acc.name,
            "position": acc.position,
            "age_at_season_start": age_at_season_start(acc.birth_date),
            "league": acc.leagues.most_common(1)[0][0] if acc.leagues else None,
            "profile": None,
            "stats": build_stats(acc.counts),
        })
    records.sort(key=lambda r: ((r["league"] or ""), (r["name"] or ""), r["player_id"]))
    return records