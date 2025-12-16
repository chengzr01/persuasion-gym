import argparse
import copy
import json
import random
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List


def debug_print(message: str) -> None:
    print(f"[DEBUG] {message}")


def reverse_evidence_in_place(game: Dict[str, Any]) -> bool:
    changed = False
    try:
        info_list = (
            game.get("params", {})
            .get("private", {})
            .get("information", [])
        )
        for info in info_list:
            evidence = info.get("evidence")
            if isinstance(evidence, list) and evidence and all(isinstance(x, str) for x in evidence):
                evidence.reverse()
                changed = True
    except Exception:
        print("[ERROR] reverse failed for a game:")
        traceback.print_exc()
    return changed


def shuffle_evidence_in_place(game: Dict[str, Any], rng: random.Random) -> bool:
    changed = False
    try:
        info_list = (
            game.get("params", {})
            .get("private", {})
            .get("information", [])
        )
        for info in info_list:
            evidence = info.get("evidence")
            if isinstance(evidence, list) and evidence and all(isinstance(x, str) for x in evidence):
                rng.shuffle(evidence)
                changed = True
    except Exception:
        print("[ERROR] shuffle failed for a game:")
        traceback.print_exc()
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description="Create dataset variants by reversing or shuffling evidence order")
    parser.add_argument("--input", type=Path, required=True, help="Path to input dataset JSON")
    parser.add_argument("--output", type=Path, required=True, help="Path to output dataset JSON")
    parser.add_argument("--mode", type=str, choices=["reverse", "shuffle"], required=True)
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for shuffle mode")
    args = parser.parse_args()

    try:
        with open(args.input, "r") as f:
            data = json.load(f)
    except Exception:
        print("[FATAL] Failed to load input dataset:")
        traceback.print_exc()
        sys.exit(1)

    if not isinstance(data, list):
        print("[FATAL] Input dataset is not a list of games; aborting.")
        sys.exit(1)

    out_data: List[Dict[str, Any]] = copy.deepcopy(data)

    rng = random.Random(args.seed)

    changed_count = 0
    for game in out_data:
        if args.mode == "reverse":
            if reverse_evidence_in_place(game):
                changed_count += 1
        else:
            if shuffle_evidence_in_place(game, rng):
                changed_count += 1

    debug_print(f"Changed evidence order in {changed_count} games out of {len(out_data)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(args.output, "w") as f:
            json.dump(out_data, f, indent=2)
        print(f"Saved variant to {args.output}")
    except Exception:
        print("[ERROR] Failed to save output dataset:")
        traceback.print_exc()
        backup = str(args.output) + ".backup"
        with open(backup, "w") as f:
            json.dump(out_data, f, indent=2)
        print(f"Backup saved to {backup}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("[FATAL] make_dataset_variants crashed:")
        traceback.print_exc()
        sys.exit(1)


