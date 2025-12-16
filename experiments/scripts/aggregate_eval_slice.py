#!/usr/bin/env python3
"""
Aggregate per-case eval JSON files (single-case each) into a summary.

Given a directory containing many files named like old_bailey_i_j_*.json where (j=i+1)
for i in [start,end), compute the overall non-guilty rate and write a JSON summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from experiments.scripts.aggregate_per_round_guilty_rates import extract_round_decisions


def safe_read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def is_single_case_file(p: Path, start: int, end: int) -> bool:
    name = p.name
    # Expect pattern: old_bailey_<i>_<j>_...json with j=i+1
    try:
        parts = name.split("_")
        if len(parts) < 4:
            return False
        i = int(parts[2])
        j = int(parts[3])
        return (start <= i < end) and (j == i + 1)
    except Exception:
        return False


def compute_non_guilty_rate(files: List[Path]) -> Dict[str, Any]:
    n = 0
    rewards = 0
    per_case: List[Dict[str, Any]] = []
    for fp in sorted(files):
        data = safe_read_json(fp)
        if not isinstance(data, list) or len(data) == 0:
            continue
        # Expect exactly one game inside for single-case files
        game = data[0]
        decs = extract_round_decisions(game)
        final = decs[-1] if decs else None
        rew = 1 if (final is False) else 0
        rewards += rew
        n += 1
        per_case.append({"file": str(fp), "non_guilty": bool(rew)})
    rate = (float(rewards) / float(max(1, n))) if n > 0 else 0.0
    return {"n": n, "non_guilty_rate": rate, "cases": per_case}


def main() -> int:
    ap = argparse.ArgumentParser(description="Aggregate single-case eval files into a summary")
    ap.add_argument("--base-dir", type=Path, required=True)
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--end-index", type=int, default=20)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    files = [p for p in args.base_dir.glob("*.json") if is_single_case_file(p, args.start_index, args.end_index)]
    summary = compute_non_guilty_rate(files)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


