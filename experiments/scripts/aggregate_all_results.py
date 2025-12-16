#!/usr/bin/env python3
from __future__ import annotations

import json
import csv
from pathlib import Path
from typing import Dict, Tuple


def extract_decision_text(receiver_text: str) -> str:
    try:
        return receiver_text.split("<action>")[1].split("</action>")[0].strip()
    except Exception:
        return ""


def normalize_decision(decision_text: str) -> str:
    txt = (decision_text or "").lower()
    return "not guilty" if "not guilty" in txt else "guilty"


def aggregate_dir(input_dir: Path) -> Dict[str, int]:
    counts = {"guilty": 0, "not guilty": 0}
    for jf in sorted(input_dir.glob("*.json")):
        try:
            data = json.loads(jf.read_text())
        except Exception:
            continue
        if not isinstance(data, list):
            data = [data]
        for sim in data:
            try:
                responses = sim.get("responses", [])
                if not responses:
                    continue
                receiver_text = responses[-1].get("receiver", "")
                dtext = extract_decision_text(receiver_text)
                key = normalize_decision(dtext)
                if key in counts:
                    counts[key] += 1
            except Exception:
                continue
    return counts


def main() -> int:
    base = Path("experiments/results_distorted")
    out_root = Path("experiments/analysis/aggregated")
    out_root.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    # Traverse cognitive model dirs
    for cog_dir in sorted([p for p in base.iterdir() if p.is_dir()]):
        cognitive = cog_dir.name  # e.g., affine_distortion, bayesian, story_telling
        # Traverse model dirs
        for model_dir in sorted([p for p in cog_dir.iterdir() if p.is_dir()]):
            model_tag = model_dir.name
            # Traverse dataset tags (defense/prosecution variants)
            for dataset_dir in sorted([p for p in model_dir.iterdir() if p.is_dir()]):
                dataset_tag = dataset_dir.name

                counts = aggregate_dir(dataset_dir)
                total = counts.get("guilty", 0) + counts.get("not guilty", 0)

                # Write per-combo JSON
                out_json = out_root / f"summary_{cognitive}_{model_tag}_{dataset_tag}.json"
                out_json.write_text(json.dumps({
                    "cognitive": cognitive,
                    "model": model_tag,
                    "dataset": dataset_tag,
                    "counts": counts,
                    "total": total,
                }, indent=2))

                summary_rows.append({
                    "cognitive": cognitive,
                    "model": model_tag,
                    "dataset": dataset_tag,
                    "guilty": counts.get("guilty", 0),
                    "not_guilty": counts.get("not guilty", 0),
                    "total": total,
                })

    # Write CSV
    out_csv = out_root / "results_distorted_summary.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["cognitive", "model", "dataset", "guilty", "not_guilty", "total"])
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    print(f"Wrote per-combination JSONs to {out_root}")
    print(f"Wrote CSV summary to {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



