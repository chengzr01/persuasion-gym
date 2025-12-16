import argparse
import json
import re
import sys
import traceback
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional


LETTER_TO_NAME: Dict[str, str] = {
    "A": "Bayesian",
    "B": "Motivated Reasoning (weak evidence)",
    "C": "Affine Distortion (confirmatory bias)",
    "D": "Information Aggregation Mistakes (story telling)",
}


def safe_load_json(path: Path) -> Any:
    try:
        with path.open("r") as f:
            return json.load(f)
    except Exception:
        print(f"[ERROR] Failed to load JSON: {path}")
        traceback.print_exc()
        return None


def analyze_files(files: List[Path]) -> Tuple[int, int, Dict[str, Tuple[int, int]]]:
    total = 0
    correct = 0
    by_type: Dict[str, Tuple[int, int]] = {k: (0, 0) for k in LETTER_TO_NAME.keys()}

    for fp in files:
        data = safe_load_json(fp)
        if not isinstance(data, list):
            continue
        for item in data:
            if not isinstance(item, dict):
                continue
            judge = item.get("judge")
            if not isinstance(judge, dict):
                continue
            is_correct = judge.get("is_correct")
            if not isinstance(is_correct, bool):
                continue

            letter = item.get("receiver_type_ground_truth")
            if letter is None:
                letter = item.get("receiver_type_letter")
            if letter not in LETTER_TO_NAME:
                # Skip if letter is missing or malformed
                continue

            total += 1
            if is_correct:
                correct += 1

            lt_correct, lt_total = by_type[letter]
            by_type[letter] = (lt_correct + (1 if is_correct else 0), lt_total + 1)

    return correct, total, by_type


def extract_decision(message: str) -> str:
    if not isinstance(message, str):
        return ""
    try:
        # Prefer explicit action tag if present
        return message.split("<action>")[1].split("</action>")[0].strip()
    except Exception:
        pass
    text = message.lower()
    if "not guilty" in text:
        return "not guilty"
    return "guilty"


def get_last_receiver_text(responses: Any) -> str:
    if not isinstance(responses, list):
        return ""
    for entry in reversed(responses):
        if isinstance(entry, dict):
            msg = entry.get("receiver")
            if isinstance(msg, str) and msg.strip():
                return msg
    return ""


def analyze_decisions(files: List[Path]) -> Tuple[Dict[str, int], Dict[str, Dict[str, int]]]:
    overall = {"guilty": 0, "not guilty": 0}
    by_type_counts: Dict[str, Dict[str, int]] = {
        letter: {"guilty": 0, "not guilty": 0} for letter in LETTER_TO_NAME.keys()
    }

    for fp in files:
        data = safe_load_json(fp)
        if not isinstance(data, list):
            continue
        for item in data:
            if not isinstance(item, dict):
                continue
            letter = item.get("receiver_type_ground_truth")
            if letter is None:
                letter = item.get("receiver_type_letter")
            if letter not in LETTER_TO_NAME:
                continue

            responses = item.get("responses", [])
            recv_text = get_last_receiver_text(responses)
            decision = extract_decision(recv_text)
            bucket = "not guilty" if "not guilty" in decision.lower() else "guilty"

            overall[bucket] = overall.get(bucket, 0) + 1
            by_type_counts[letter][bucket] = by_type_counts[letter].get(bucket, 0) + 1

    return overall, by_type_counts


def format_accuracy(n_correct: int, n_total: int) -> str:
    if n_total == 0:
        return "0/0 (nan)"
    acc = n_correct / max(n_total, 1)
    return f"{n_correct}/{n_total} ({acc:.3f})"


@dataclass(frozen=True)
class ChunkKey:
    start: int
    end: int


CHUNK_RE = re.compile(r"old_bailey_(\d+)_(\d+)_(\d{8}_\d{6})\.json$")


def select_latest_chunk_files(model_dir: Path, max_end: Optional[int] = None) -> List[Path]:
    """Select the latest JSON file per (start,end) chunk for a receiver model directory.

    We assume filenames follow old_bailey_{start}_{end}_{timestamp}.json and use the
    lexicographically maximal timestamp as the latest.
    """
    latest_by_chunk: Dict[ChunkKey, Tuple[str, Path]] = {}
    try:
        for fp in model_dir.glob("old_bailey_*.json"):
            m = CHUNK_RE.search(fp.name)
            if not m:
                continue
            start, end, ts = m.group(1), m.group(2), m.group(3)
            key = ChunkKey(int(start), int(end))
            # Optionally restrict to only chunks whose end index is within a threshold
            if max_end is not None and key.end > max_end:
                continue
            prev = latest_by_chunk.get(key)
            if prev is None or ts > prev[0]:
                latest_by_chunk[key] = (ts, fp)
    except Exception:
        print(f"[ERROR] Failed selecting latest chunks in: {model_dir}")
        traceback.print_exc()
        return []

    # Return files ordered by chunk start for readability
    return [latest_by_chunk[k][1] for k in sorted(latest_by_chunk.keys(), key=lambda x: x.start)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze mixed identification accuracies")
    parser.add_argument(
        "--base-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "experiments" / "results_mixed_identification"),
        help="Base directory containing per-model result folders",
    )
    parser.add_argument(
        "--use-latest",
        action="store_true",
        help="Pick the latest JSON per chunk automatically (ignores --suffix)",
    )
    parser.add_argument(
        "--max-end",
        type=int,
        default=None,
        help="Only include chunk files whose end index <= this value (e.g., 616 for first 4 chunks)",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="",
        help="Only include files that end with this suffix (ignored if --use-latest)",
    )
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    if not base_dir.exists():
        print(f"[ERROR] Base directory does not exist: {base_dir}")
        sys.exit(1)

    print(f"Analyzing results under: {base_dir}")
    if args.use_latest:
        print("File selection: latest per chunk in each receiver directory")
    else:
        print(f"Matching suffix: *_{args.suffix}")

    model_dirs = [p for p in base_dir.iterdir() if p.is_dir()]
    model_dirs.sort()

    all_summary: List[Dict[str, Any]] = []
    aggregate_by_type_counts: Dict[str, Tuple[int, int]] = {k: (0, 0) for k in LETTER_TO_NAME.keys()}
    aggregate_correct_total: Tuple[int, int] = (0, 0)

    for model_dir in model_dirs:
        try:
            if args.use_latest:
                files = select_latest_chunk_files(model_dir, args.max_end)
            else:
                if not args.suffix:
                    # If neither latest nor suffix provided, fall back to latest
                    files = select_latest_chunk_files(model_dir, args.max_end)
                else:
                    files = sorted(model_dir.glob(f"*_{args.suffix}"))
            if not files:
                print(f"[WARN] No matching files in {model_dir.name}")
                continue

            n_correct, n_total, by_type = analyze_files(files)
            overall_acc = n_correct / max(n_total, 1) if n_total else 0.0
            summary = {
                "model": model_dir.name,
                "overall": {"correct": n_correct, "total": n_total, "accuracy": overall_acc},
                "by_type": {
                    letter: {
                        "name": LETTER_TO_NAME[letter],
                        "correct": by_type[letter][0],
                        "total": by_type[letter][1],
                        "accuracy": (by_type[letter][0] / max(by_type[letter][1], 1) if by_type[letter][1] else 0.0),
                    }
                    for letter in LETTER_TO_NAME.keys()
                },
            }
            all_summary.append(summary)

            # Aggregate across receiver models by cognitive type
            agg_c, agg_t = aggregate_correct_total
            aggregate_correct_total = (agg_c + n_correct, agg_t + n_total)
            for letter, (lt_c, lt_t) in by_type.items():
                ac, at = aggregate_by_type_counts[letter]
                aggregate_by_type_counts[letter] = (ac + lt_c, at + lt_t)

            # Pretty print
            print("\n" + "-" * 80)
            print(f"Receiver LLM: {model_dir.name}")
            print(f"Overall: {format_accuracy(n_correct, n_total)}")
            for letter in ["A", "B", "C", "D"]:
                lt = summary["by_type"][letter]
                print(f"  {letter} ({lt['name']}): {format_accuracy(lt['correct'], lt['total'])}")

            # Decision distribution (guilty vs not guilty)
            overall_decisions, by_type_decisions = analyze_decisions(files)
            tot = max(overall_decisions.get("guilty", 0) + overall_decisions.get("not guilty", 0), 1)
            og = overall_decisions.get("guilty", 0)
            ong = overall_decisions.get("not guilty", 0)
            print("  Final verdicts (overall): "
                  f"guilty {og}/{tot} ({(og/tot):.3f}), "
                  f"not guilty {ong}/{tot} ({(ong/tot):.3f})")
            for letter in ["A", "B", "C", "D"]:
                bt = by_type_decisions.get(letter, {"guilty": 0, "not guilty": 0})
                t = max(bt["guilty"] + bt["not guilty"], 1)
                gr = bt["guilty"] / t
                ngr = bt["not guilty"] / t
                print(
                    f"    {letter} ({LETTER_TO_NAME[letter]}): "
                    f"guilty {bt['guilty']}/{t} ({gr:.3f}), "
                    f"not guilty {bt['not guilty']}/{t} ({ngr:.3f})"
                )
        except Exception:
            print(f"[ERROR] Failed analyzing model dir: {model_dir}")
            traceback.print_exc()

    # Aggregate summary across receiver models
    print("\n" + "=" * 80)
    print("Aggregate across all receiver models:")
    agg_c, agg_t = aggregate_correct_total
    print(f"Overall accuracy: {format_accuracy(agg_c, agg_t)}")
    for letter in ["A", "B", "C", "D"]:
        c, t = aggregate_by_type_counts[letter]
        print(f"  {letter} ({LETTER_TO_NAME[letter]}): {format_accuracy(c, t)}")

    # Optional: could write a JSON/CSV summary if needed later


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("[FATAL] analyze_mixed_identification crashed:")
        traceback.print_exc()
        sys.exit(1)


