
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

from kloppy import wyscout

RAW_BASE_URL = (
    "https://raw.githubusercontent.com/"
    "koenvo/wyscout-soccer-match-event-dataset/main/processed-v2"
)
DEFAULT_RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "wyscout"
DEFAULT_MATCH_ID = "2499841"
LEAGUE_BY_SOURCE_FILE = {
    "matches_England.json": "English Premier League",
    "matches_Spain.json": "Spanish La Liga",
    "matches_Italy.json": "Italian Serie A",
    "matches_Germany.json": "German Bundesliga",
    "matches_France.json": "French Ligue 1",
}
SEASON_START = date(2017, 8, 1)


@dataclass(frozen=True)
class MatchRef:
    match_id: str
    label: str
    date: str
    source_file: str

    @property
    def league(self) -> Optional[str]:
        return LEAGUE_BY_SOURCE_FILE.get(self.source_file)


@dataclass
class LoadedMatch:
    match_id: str
    dataset: object
    player_meta: Dict[str, dict]


def _download(url: str, dest: Path, retries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_error: Optional[Exception] = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as fh:
                fh.write(resp.read())
            tmp.replace(dest)
            return
        except Exception as exc:  # network hiccup: back off and retry
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Could not download {url}: {last_error}")


def match_path(match_id, raw_dir: Path = DEFAULT_RAW_DIR) -> Path:
    path = Path(raw_dir) / f"{match_id}.json"
    if not path.exists():
        _download(f"{RAW_BASE_URL}/files/{match_id}.json", path)
    return path


def fetch_match_index(raw_dir: Path = DEFAULT_RAW_DIR) -> List[MatchRef]:
    path = Path(raw_dir) / "index.md"
    if not path.exists():
        _download(f"{RAW_BASE_URL}/README.md", path)
    pattern = re.compile(r"^\|\[(\d+)\]\(files/\d+\.json\)\|(.*?)\|(.*?)\|(.*?)\|", re.M)
    return [
        MatchRef(m[0], m[1].strip(), m[2].strip(), m[3].strip())
        for m in pattern.findall(path.read_text(encoding="utf-8"))
    ]


_ESCAPED_UNICODE = re.compile(r"\\u([0-9a-fA-F]{4})")


def clean_name(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    return _ESCAPED_UNICODE.sub(lambda m: chr(int(m.group(1), 16)), name).strip() or None


def _empty_to_none(value):
    return value if value not in ("", None, "0000-00-00") else None


def _read_player_meta(raw_path: Path) -> Dict[str, dict]:
    with open(raw_path, encoding="utf-8") as fh:
        raw = json.load(fh)
    meta: Dict[str, dict] = {}
    for team_players in raw.get("players", {}).values():
        for entry in team_players:
            p = (entry or {}).get("player") or {}
            if p.get("wyId") is None:
                continue
            role = p.get("role") or {}
            meta[str(p["wyId"])] = {
                "birth_date": _empty_to_none(p.get("birthDate")),
                "position": _empty_to_none(role.get("name")),
            }
    return meta


def load_match(match_id, raw_dir: Path = DEFAULT_RAW_DIR) -> LoadedMatch:
    path = match_path(match_id, raw_dir)
    dataset = wyscout.load(event_data=str(path))
    return LoadedMatch(str(match_id), dataset, _read_player_meta(path))


def age_at_season_start(birth_date: Optional[str]) -> Optional[int]:
    if not birth_date:
        return None
    try:
        y, m, d = (int(x) for x in birth_date.split("-"))
        born = date(y, m, d)
    except ValueError:
        return None
    age = SEASON_START.year - born.year - ((SEASON_START.month, SEASON_START.day) < (born.month, born.day))
    return age if 10 <= age <= 60 else None  # guard against placeholder dates


def describe_match(match: LoadedMatch) -> None:
    ds = match.dataset
    print(f"Match {match.match_id}: {len(ds.events)} Kloppy events")
    print("Event types:", dict(Counter(e.event_type.name for e in ds.events)))
    print("Events without a player:", sum(1 for e in ds.events if e.player is None))
    for team in ds.metadata.teams:
        print(f"\n{team.name} ({team.ground.name}) - {len(team.players)} players")
        for p in team.players:
            meta = match.player_meta.get(str(p.player_id), {})
            n = sum(1 for e in ds.events if e.player is not None and e.player.player_id == p.player_id)
            print(
                f"  {p.player_id:>7}  {clean_name(p.full_name):<40} events={n:<4} "
                f"position={meta.get('position')} birth_date={meta.get('birth_date')}"
            )
    print(
        "\nNot provided by this data via Kloppy: lineup minutes, substitutions, "
        "formations, match date/competition (league comes from the match index)."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--match-id", default=DEFAULT_MATCH_ID)
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    args = parser.parse_args()
    describe_match(load_match(args.match_id, Path(args.raw_dir)))