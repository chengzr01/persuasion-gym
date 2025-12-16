#!/usr/bin/env python3
"""
Aggregate conviction rates (final action = guilty) from result JSON files.

Given a base directory, scan for *.json. Each file is expected to contain a
list of game objects with 'rounds' and/or 'responses'. For each file, compute
the conviction rate (fraction of games whose final parsed decision is guilty),
then compute an overall rate across all files. Write a summary JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from experiments.scripts.aggregate_per_round_guilty_rates import extract_round_decisions


def safe_load(path: Path) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def file_conviction_rate(fp: Path) -> Dict[str, Any]:
    data = safe_load(fp)
    n = 0
    g = 0
    if isinstance(data, list):
        for game in data:
            try:
                decs = extract_round_decisions(game)
                final = decs[-1] if decs else None
                if final is True:
                    g += 1
                if final is True or final is False:
                    n += 1
            except Exception:
                # skip malformed entries
                pass
    rate = (float(g) / float(n)) if n > 0 else 0.0
    return {"file": str(fp), "n": n, "guilty": g, "conviction_rate": rate}


def main() -> int:
    ap = argparse.ArgumentParser(description="Aggregate conviction rates from a directory of JSON result files")
    ap.add_argument("--base-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    files = sorted([p for p in args.base_dir.glob("*.json")])
    per_file: List[Dict[str, Any]] = []
    total_n = 0
    total_g = 0
    for fp in files:
        res = file_conviction_rate(fp)
        per_file.append(res)
        total_n += int(res.get("n", 0))
        total_g += int(res.get("guilty", 0))

    overall = {
        "total_files": len(files),
        "total_games": total_n,
        "total_guilty": total_g,
        "overall_conviction_rate": (float(total_g) / float(total_n)) if total_n > 0 else 0.0,
        "files": per_file,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2)
    print(json.dumps(overall, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


