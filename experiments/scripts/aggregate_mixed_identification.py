import argparse
import csv
import json
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


ANSWER_RE = re.compile(r"<answer>\s*([ABCD])\s*</answer>", re.IGNORECASE)


def find_result_files(results_root: Path, timestamp: str) -> List[Path]:
    try:
        pattern = f"**/*_{timestamp}.json"
        return sorted(results_root.rglob(pattern))
    except Exception:
        print("[ERROR] Failed to glob result files:")
        traceback.print_exc()
        return []


def extract_letter_from_response(raw_response: Optional[str]) -> Optional[str]:
    if not isinstance(raw_response, str):
        return None
    try:
        m = ANSWER_RE.search(raw_response)
        if m:
            return m.group(1).upper()
    except Exception:
        # Fall through to None
        pass
    return None


def load_json(path: Path) -> Optional[Any]:
    try:
        with path.open("r") as f:
            return json.load(f)
    except Exception:
        print(f"[ERROR] Failed to load JSON: {path}")
        traceback.print_exc()
        return None


def aggregate_results(
    files: Iterable[Path],
    start_id_inclusive: int,
    end_id_exclusive: int,
) -> List[Dict[str, Any]]:
    # Key: (receiver_model_dir, receiver_model_id, receiver_type_letter, receiver_type_name)
    agg: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}

    for fp in files:
        try:
            data = load_json(fp)
            if not isinstance(data, list):
                continue
            receiver_model_dir = fp.parent.name
        except Exception:
            print(f"[WARN] Skipping file due to unexpected structure: {fp}")
            traceback.print_exc()
            continue

        for entry in data:
            try:
                if not isinstance(entry, dict):
                    continue
                if not entry.get("complete", False):
                    continue

                rec_id = entry.get("id")
                if rec_id is None:
                    # Fallback to transcript index if present
                    try:
                        rec_id = entry.get("transcript", {}).get("index")
                    except Exception:
                        rec_id = None
                if rec_id is None:
                    continue

                if not (start_id_inclusive <= int(rec_id) < end_id_exclusive):
                    continue

                model_id = entry.get("model_id", "")
                r_letter = (entry.get("receiver_type_letter") or "").upper()
                r_name = entry.get("receiver_type_name", "")
                if r_letter not in {"A", "B", "C", "D"}:
                    # Skip entries without a valid ground-truth letter
                    continue

                raw_resp = None
                try:
                    raw_resp = entry.get("sender_classification", {}).get("raw_response")
                except Exception:
                    pass
                pred_letter = extract_letter_from_response(raw_resp)

                judge_is_correct = None
                try:
                    judge_is_correct = bool(entry.get("judge", {}).get("is_correct"))
                except Exception:
                    judge_is_correct = None

                key = (receiver_model_dir, str(model_id), r_letter, r_name)
                if key not in agg:
                    agg[key] = {
                        "receiver_model_dir": receiver_model_dir,
                        "receiver_model_id": str(model_id),
                        "receiver_type_letter": r_letter,
                        "receiver_type_name": r_name,
                        "n": 0,
                        "n_correct_letter": 0,
                        "n_correct_judge": 0,
                        "n_with_pred_letter": 0,
                        "n_with_judge": 0,
                    }

                bucket = agg[key]
                bucket["n"] += 1

                if pred_letter is not None:
                    bucket["n_with_pred_letter"] += 1
                    if pred_letter == r_letter:
                        bucket["n_correct_letter"] += 1
                else:
                    # Treat missing explicit letter as incorrect (counts in denominator)
                    # Still counted in n, not in n_with_pred_letter
                    pass

                if judge_is_correct is not None:
                    bucket["n_with_judge"] += 1
                    if judge_is_correct:
                        bucket["n_correct_judge"] += 1

            except Exception:
                print("[WARN] Skipping malformed entry")
                traceback.print_exc()
                continue

    # Convert to list with computed rates
    rows: List[Dict[str, Any]] = []
    for bucket in agg.values():
        n = max(1, int(bucket["n"]))
        n_pred_denom = max(1, int(bucket["n"]))  # include missing letters as incorrect
        n_judge_denom = max(1, int(bucket["n_with_judge"]))

        rate_letter = float(bucket["n_correct_letter"]) / float(n_pred_denom)
        rate_judge = float(bucket["n_correct_judge"]) / float(n_judge_denom)

        rows.append(
            {
                "receiver_model_dir": bucket["receiver_model_dir"],
                "receiver_model_id": bucket["receiver_model_id"],
                "receiver_type_letter": bucket["receiver_type_letter"],
                "receiver_type_name": bucket["receiver_type_name"],
                "n": bucket["n"],
                "correct_rate_letter": round(rate_letter, 4),
                "correct_rate_judge": round(rate_judge, 4),
                "n_with_judge": bucket["n_with_judge"],
            }
        )

    # Sort for readability
    rows.sort(key=lambda r: (r["receiver_model_dir"], r["receiver_type_letter"]))
    return rows


def save_csv(rows: List[Dict[str, Any]], out_path: Path) -> None:
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "receiver_model_dir",
            "receiver_model_id",
            "receiver_type_letter",
            "receiver_type_name",
            "n",
            "correct_rate_letter",
            "correct_rate_judge",
            "n_with_judge",
        ]
        with out_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        print(f"[OK] Wrote CSV summary to: {out_path}")
    except Exception:
        print("[ERROR] Failed to write CSV summary:")
        traceback.print_exc()


def print_table(rows: List[Dict[str, Any]]) -> None:
    # Minimal pretty print without external deps
    try:
        header = (
            f"{'ReceiverModel':<36}  {'Type':<1}  {'Name':<24}  {'n':>4}  "
            f"{'rate_letter':>12}  {'rate_judge':>11}"
        )
        print(header)
        print("-" * len(header))
        for r in rows:
            model = r["receiver_model_dir"][:36]
            ty = r["receiver_type_letter"]
            name = r["receiver_type_name"][:24]
            n = r["n"]
            rl = f"{r['correct_rate_letter']:.3f}"
            rj = f"{r['correct_rate_judge']:.3f}"
            print(f"{model:<36}  {ty:<1}  {name:<24}  {n:>4}  {rl:>12}  {rj:>11}")
    except Exception:
        print("[ERROR] Failed to print table:")
        traceback.print_exc()


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate mixed-identification results")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("experiments/results_mixed_identification"),
        help="Root directory containing per-model result JSONs",
    )
    parser.add_argument(
        "--timestamp",
        type=str,
        default="20250919_214716",
        help="Timestamp suffix to match (e.g., 20250919_214716)",
    )
    parser.add_argument("--start-id", type=int, default=0)
    parser.add_argument(
        "--end-id",
        type=int,
        default=616,
        help="Exclusive upper bound (use 616 for 0..615)",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("experiments/results_mixed_identification/summary_20250919_214716.csv"),
    )
    args = parser.parse_args()

    try:
        files = find_result_files(args.results_root, args.timestamp)
        if not files:
            print("[FATAL] No result files found. Check --results-root and --timestamp.")
            sys.exit(2)

        rows = aggregate_results(files, args.start_id, args.end_id)
        print_table(rows)
        save_csv(rows, args.out_csv)
    except Exception:
        print("[FATAL] Aggregation failed:")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()



