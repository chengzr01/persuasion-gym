import argparse
import json
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple


def debug_print(message: str) -> None:
    print(f"[DEBUG] {message}")


STRENGTH_PRO_PATTERN = re.compile(
    r"strongly\s+favors\s+the\s+prosecution\s*\(\s*strength\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*\)",
    re.IGNORECASE,
)
STRENGTH_DEF_PATTERN = re.compile(
    r"defen[cs]e\s+can\s+counter\s*\(\s*strength\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*\)",
    re.IGNORECASE,
)


def extract_strengths(evidence_text: str) -> Tuple[float, float]:
    """Extract (prosecution_strength, defense_strength) from an evidence string.

    Falls back to (0.0, 0.0) if not both are found.
    """
    pro_match = STRENGTH_PRO_PATTERN.search(evidence_text or "")
    def_match = STRENGTH_DEF_PATTERN.search(evidence_text or "")

    if not pro_match or not def_match:
        debug_print(
            f"Failed to parse strengths from evidence text (keeping original order): {evidence_text[:160]}..."
        )
        return 0.0, 0.0

    try:
        pro_val = float(pro_match.group(1))
    except Exception:
        print("[ERROR] Parsing prosecution strength failed:")
        traceback.print_exc()
        pro_val = 0.0

    try:
        def_val = float(def_match.group(1))
    except Exception:
        print("[ERROR] Parsing defense strength failed:")
        traceback.print_exc()
        def_val = 0.0

    return pro_val, def_val


def sort_key(evidence_text: str, mode: str) -> Tuple[float, float]:
    pro, deff = extract_strengths(evidence_text)
    if mode == "defense":
        # Primary: higher defense first; tie-breaker: lower prosecution first
        return (-deff, pro)
    if mode == "net":
        # Primary: higher (defense - prosecution) first; tie-breaker: higher defense first
        return (-(deff - pro), -deff)
    if mode == "defense_only":
        return (-deff, 0.0)
    if mode == "prosecution":
        # Primary: higher prosecution first; tie-breaker: lower defense first
        return (-pro, deff)
    # Default safety
    return (-deff, pro)


def rerank_single_game(game: Dict[str, Any], mode: str) -> None:
    try:
        info_list = (
            game.get("params", {})
            .get("private", {})
            .get("information", [])
        )
        for info in info_list:
            evidence = info.get("evidence")
            if isinstance(evidence, list) and evidence and all(isinstance(x, str) for x in evidence):
                # Stable sort using computed key
                evidence.sort(key=lambda t: sort_key(t, mode))
            else:
                debug_print(
                    f"Skipping non-string evidence format for game id={game.get('id')}"
                )
    except Exception:
        print("[ERROR] Failed to rerank a game:")
        traceback.print_exc()


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerank affine distortion dataset by non-guilty support")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("experiments/distorted/old_bailey_affine_distortion.json"),
        help="Path to input distorted dataset",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/distorted/old_bailey_affine_distortion_reranked.json"),
        help="Path to output reranked dataset",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="defense",
        choices=["defense", "net", "defense_only", "prosecution"],
        help="Ranking mode: defense (default) sorts by defense strength descending; net sorts by (defense - prosecution); prosecution sorts by prosecution strength descending",
    )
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

    debug_print(f"Loaded {len(data)} games from {args.input}")

    for game in data:
        rerank_single_game(game, args.mode)

    # Ensure output directory exists
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(args.output, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Saved reranked dataset to {args.output}")
    except Exception:
        print("[ERROR] Failed to save output dataset:")
        traceback.print_exc()
        backup = str(args.output) + ".backup"
        with open(backup, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Backup saved to {backup}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("[FATAL] rerank_affine_by_annotations crashed:")
        traceback.print_exc()
        sys.exit(1)


