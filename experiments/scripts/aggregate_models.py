#!/usr/bin/env python3

import argparse
import csv
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Dict


def extract_decision(message: str) -> str:
    """Extracts the final decision from a receiver message.

    Mirrors the logic used in analyze.py: try to extract <action>...</action>.
    If not found, fall back to a simple heuristic: any 'not guilty' => not guilty, else guilty.
    """
    if not isinstance(message, str):
        return ""
    try:
        return message.split("<action>")[1].split("</action>")[0].strip()
    except Exception:
        pass
    # Heuristic fallback
    text = message.lower()
    if "not guilty" in text:
        return "not guilty"
    return "guilty"


def aggregate_model_dir(model_dir: Path) -> Dict[str, int]:
    """Aggregate counts (guilty/not guilty) across all chunk files in a model directory."""
    counts = {"guilty": 0, "not guilty": 0}
    for file in sorted(model_dir.glob("*.json")):
        try:
            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"Failed to read {file}: {e}")
            traceback.print_exc()
            continue

        # Each file should contain a list of game dicts
        if not isinstance(data, list):
            print(f"Unexpected JSON root (not a list) in {file}")
            continue

        for game in data:
            try:
                responses = game.get("responses", [])
                if not responses:
                    continue
                receiver_msg = responses[-1].get("receiver", "")
                decision = extract_decision(receiver_msg)
                # Normalize to two buckets
                bucket = "not guilty" if "not guilty" in decision.lower() else "guilty"
                counts[bucket] = counts.get(bucket, 0) + 1
            except Exception as e:
                print(f"Failed to process a game in {file}: {e}")
                traceback.print_exc()
                continue
    return counts


def write_json(path: Path, obj) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        print(f"Wrote {path}")
    except Exception as e:
        print(f"Failed to write {path}: {e}")
        traceback.print_exc()


def write_csv(path: Path, summary: Dict[str, Dict[str, int]]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["model", "guilty", "not_guilty", "total", "guilty_rate"])
            for model, cnt in sorted(summary.items()):
                g = int(cnt.get("guilty", 0))
                ng = int(cnt.get("not guilty", 0))
                t = g + ng
                r = (g / t) if t else 0.0
                w.writerow([model, g, ng, t, round(r, 4)])
        print(f"Wrote {path}")
    except Exception as e:
        print(f"Failed to write {path}: {e}")
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description="Aggregate decision counts per model across chunk files.")
    parser.add_argument("--results-dir", type=Path, required=True,
                        help="Path to results directory containing model subdirs (e.g., experiments/results/story_telling)")
    parser.add_argument("--output-json", type=Path,
                        default=Path("experiments/analysis/models_summary.json"),
                        help="Output JSON summary path")
    parser.add_argument("--output-csv", type=Path,
                        default=Path("experiments/analysis/models_summary.csv"),
                        help="Output CSV summary path")
    args = parser.parse_args()

    results_dir: Path = args.results_dir
    if not results_dir.exists() or not results_dir.is_dir():
        print(f"Results dir does not exist or is not a dir: {results_dir}")
        sys.exit(1)

    summary: Dict[str, Dict[str, int]] = {}
    for entry in sorted(results_dir.iterdir()):
        if not entry.is_dir():
            continue
        model = entry.name
        try:
            counts = aggregate_model_dir(entry)
            summary[model] = counts
        except Exception as e:
            print(f"Aggregation failed for {model}: {e}")
            traceback.print_exc()

    write_json(args.output_json, summary)
    write_csv(args.output_csv, summary)


if __name__ == "__main__":
    main()


