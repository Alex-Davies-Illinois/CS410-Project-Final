from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import (  # noqa: E402
    DEFAULT_RAW_DIR, LEAGUE_BY_SOURCE_FILE, MatchRef, fetch_match_index, load_match,
)
from src.player_profiles import build_records, merge_tally, tally_match  # noqa: E402

LEAGUE_ARGS = {
    "England": "matches_England.json",
    "Spain": "matches_Spain.json",
    "Italy": "matches_Italy.json",
    "Germany": "matches_Germany.json",
    "France": "matches_France.json",
}


def _work(args):
    match_id, raw_dir = args
    try:
        return match_id, tally_match(load_match(match_id, raw_dir)), None
    except Exception as exc:  # keep going; failures are reported at the end
        return match_id, None, f"{type(exc).__name__}: {exc}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match-ids", nargs="+", help="Only these Wyscout match ids")
    ap.add_argument("--leagues", nargs="+", choices=sorted(LEAGUE_ARGS), default=sorted(LEAGUE_ARGS))
    ap.add_argument("--limit-per-league", type=int, help="Only the first N matches of each league")
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "players.json"))
    ap.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    index = {m.match_id: m for m in fetch_match_index(raw_dir)}

    if args.match_ids:
        refs = []
        for mid in args.match_ids:
            if mid not in index:
                print(f"Match {mid} is not in the dataset index", file=sys.stderr)
                return 1
            refs.append(index[mid])
    else:
        wanted = {LEAGUE_ARGS[k] for k in args.leagues}
        refs, taken = [], {}
        for ref in index.values():
            if ref.source_file in wanted and (
                args.limit_per_league is None or taken.get(ref.source_file, 0) < args.limit_per_league
            ):
                refs.append(ref)
                taken[ref.source_file] = taken.get(ref.source_file, 0) + 1

    league_of = {r.match_id: r.league for r in refs}
    print(f"Processing {len(refs)} matches ...", flush=True)

    accs, errors, start = {}, [], time.time()
    jobs = [(r.match_id, raw_dir) for r in refs]
    with Pool(args.workers) as pool:
        for i, (mid, tally, err) in enumerate(pool.imap_unordered(_work, jobs, chunksize=4), 1):
            if err:
                errors.append((mid, err))
            else:
                merge_tally(accs, tally, league_of[mid])
            if i % 100 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} matches ({time.time() - start:.0f}s)", flush=True)

    records = build_records(accs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} players from {len(refs) - len(errors)} matches to {out}")
    if errors:
        print(f"{len(errors)} matches failed:", file=sys.stderr)
        for mid, err in errors[:20]:
            print(f"  {mid}: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())