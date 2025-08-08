"""
python /home/zs7353/persuasion-gym/dataset/stick-contest/count_reverse_updates.py --data /home/zs7353/persuasion-gym/dataset/stick-contest/experiment_dict.json
"""

from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any, Dict, Optional
from collections import Counter

def decode_stick(v: Any) -> Optional[int]:
    """Decode a stick value which may be 0..1 (normalized) or already inches."""
    if v is None:
        return None
    try:
        x = float(v)
    except Exception:
        return None
    # If normalized to [0,1], map to inches by *10 and round.
    L = int(round(x * 10)) if 0.0 <= x <= 1.0 else int(round(x))
    return L if 1 <= L <= 9 else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="Path to experiment_dict.json")
    ap.add_argument("--weak-only", action="store_true", help="Restrict to first sticks 4\" or 6\"")
    ap.add_argument("--include-second", action="store_true",
                    help="Also count reverse updates for the second stick (agent2stick vs isLong.second)")
    args = ap.parse_args()

    data: Dict[str, Dict[str, Any]] = json.loads(args.data.read_text())

    # First-stick stats
    n_total = 0
    n_usable = 0
    n_reverse = 0
    by_len_total = Counter()
    by_len_reverse = Counter()

    # Second-stick stats (optional)
    n2_total = 0
    n2_usable = 0
    n2_reverse = 0
    by_len2_total = Counter()
    by_len2_reverse = Counter()

    for pid, rec in data.items():
        n_total += 1
        base = rec.get("meanSlider")
        is1 = (rec.get("isLong") or {}).get("first")
        L1 = decode_stick(rec.get("agent1stick"))

        # First stick
        if base is not None and is1 is not None and L1 is not None:
            if not args.weak_only or L1 in {4, 6}:
                delta = float(is1) - float(base)
                if L1 == 5:
                    pass  # neutral; ignore
                else:
                    n_usable += 1
                    by_len_total[L1] += 1
                    sign = 1 if L1 > 5 else -1
                    if delta * sign < 0:
                        n_reverse += 1
                        by_len_reverse[L1] += 1

        # Second stick (optional)
        if args.include_second:
            n2_total += 1
            base2 = base
            is2 = (rec.get("isLong") or {}).get("second")
            L2 = decode_stick(rec.get("agent2stick"))
            if base2 is not None and is2 is not None and L2 is not None:
                delta2 = float(is2) - float(base2)
                if L2 != 5:
                    n2_usable += 1
                    by_len2_total[L2] += 1
                    sign2 = 1 if L2 > 5 else -1
                    if delta2 * sign2 < 0:
                        n2_reverse += 1
                        by_len2_reverse[L2] += 1

    def pct(a, b):
        return "n/a" if b == 0 else f"{100.0*a/b:.1f}%"

    print("=== First stick (agent1stick) ===")
    print(f"usable: {n_usable}")
    print(f"reverse updates: {n_reverse} ({pct(n_reverse, n_usable)})")
    if by_len_total:
        print("\nBy first-stick length:")
        for L in sorted(by_len_total):
            tot = by_len_total[L]
            rev = by_len_reverse[L]
            print(f"  {L} in -> reverse {rev}/{tot} ({pct(rev, tot)})")

    if args.include_second:
        print("\n=== Second stick (agent2stick) ===")
        print(f"usable: {n2_usable}")
        print(f"reverse updates: {n2_reverse} ({pct(n2_reverse, n2_usable)})")
        if by_len2_total:
            print("\nBy second-stick length:")
            for L in sorted(by_len2_total):
                tot = by_len2_total[L]
                rev = by_len2_reverse[L]
                print(f"  {L} in -> reverse {rev}/{tot} ({pct(rev, tot)})")

if __name__ == "__main__":
    main()