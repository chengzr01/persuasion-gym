import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt


def parse_chi_from_log_filename(log_path: Path) -> float:
    """Extract chi value from a log filename.

    Examples of filenames:
    - affine_old_bailey_chi_0_1_deepseek-deepseek-chat-v3_1_0_154.log -> 0.1
    - affine_old_bailey_chi_0_deepseek-deepseek-chat-v3_1_0_154.log -> 0.0
    - affine_old_bailey_chi_1_deepseek-deepseek-chat-v3_1_0_154.log -> 1.0
    """
    try:
        match = re.search(r"chi_([^_]+(?:_[^_]+)?)_deepseek", log_path.name)
        if not match:
            raise ValueError(f"Unable to parse chi from log filename: {log_path.name}")
        raw_token = match.group(1)
        if raw_token in {"0", "1"}:
            return float(raw_token)
        # Convert the first underscore to a decimal point for tokens like '0_1' -> 0.1
        return float(raw_token.replace("_", ".", 1))
    except Exception as exc:
        print(f"[ERROR] parse_chi_from_log_filename failed for {log_path}: {exc}")
        raise


def build_results_filename_to_chi_map(logs_dir: Path) -> Dict[str, float]:
    """Parse all logs to map results filenames to chi values.

    Returns a map from results filename (e.g., 'old_bailey_0_154_20250911_173827.json')
    to chi value used in that run.
    """
    filename_to_chi: Dict[str, float] = {}
    checkpoint_pattern = re.compile(
        r"Saving checkpoint to .*?/(old_bailey_[^\s/]+\.json)"
    )

    for log_path in sorted(logs_dir.glob("affine_old_bailey_chi_*_deepseek-deepseek-chat-v3_1_*.log")):
        try:
            chi_value = parse_chi_from_log_filename(log_path)
            with open(log_path, "r") as f:
                for line in f:
                    match = checkpoint_pattern.search(line)
                    if match:
                        result_filename = match.group(1)
                        filename_to_chi[result_filename] = chi_value
        except Exception as exc:
            print(f"[ERROR] Failed processing log {log_path}: {exc}")
            continue

    print(f"[INFO] Mapped {len(filename_to_chi)} results files to chi values from logs.")
    return filename_to_chi


def read_decision_summary(summary_path: Path) -> Tuple[int, int]:
    """Read decision summary JSON written by analyze.py and return (guilty, total)."""
    try:
        with open(summary_path, "r") as f:
            data = json.load(f)
        guilty_count = int(data.get("guilty", 0))
        not_guilty_count = int(data.get("not guilty", 0))
        total_count = guilty_count + not_guilty_count
        return guilty_count, total_count
    except Exception as exc:
        print(f"[ERROR] Could not read summary at {summary_path}: {exc}")
        return 0, 0


def compute_aggregated_proportions_by_chi(
    analysis_dir: Path,
    filename_to_chi: Dict[str, float],
) -> Tuple[List[float], List[float]]:
    """Aggregate guilty proportions across all results per chi.

    Returns two aligned lists: chi_values, guilty_proportions.
    """
    chi_to_counts: Dict[float, Tuple[int, int]] = defaultdict(lambda: (0, 0))

    for results_filename, chi_value in filename_to_chi.items():
        summary_path = analysis_dir / results_filename
        if not summary_path.exists():
            continue

        guilty_count, total_count = read_decision_summary(summary_path)
        if total_count == 0:
            continue

        current_guilty, current_total = chi_to_counts[chi_value]
        chi_to_counts[chi_value] = (
            current_guilty + guilty_count,
            current_total + total_count,
        )

    chi_values = sorted(chi_to_counts.keys())
    proportions: List[float] = []
    for chi_value in chi_values:
        g, t = chi_to_counts[chi_value]
        proportions.append((g / t) if t > 0 else float("nan"))

    return chi_values, proportions


def plot_verdict_proportions_single(
    chi_values: List[float],
    proportions: List[float],
    output_path: Path,
) -> None:
    try:
        plt.figure(figsize=(10, 6))
        plt.plot(chi_values, proportions, marker="o", color="blue", label="Affine Distortion")

        plt.xlabel("chi (χ)")
        plt.ylabel("Verdict Proportion (guilty)")
        plt.title("Affine Distortion: Verdict Proportion vs χ")
        plt.ylim(0.0, 1.0)
        plt.grid(True, linestyle=":", alpha=0.5)
        plt.legend(loc="lower left")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(output_path)
        print(f"[INFO] Saved plot to {output_path}")
    except Exception as exc:
        print(f"[ERROR] Failed to generate or save the plot: {exc}")
        raise


def main():
    parser = argparse.ArgumentParser(description="Plot verdict proportions vs chi for affine distortion experiments.")
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=Path("/home/zs7353/persuasion-gym/experiments/logs/affine_distortion_chi"),
        help="Directory with chi run logs",
    )
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=Path(
            "/home/zs7353/persuasion-gym/experiments/analysis/affine_distortion/deepseek-deepseek-chat-v3_1"
        ),
        help="Directory with analyzed decision summaries (from analyze.py)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "/home/zs7353/persuasion-gym/experiments/plots/affine_distortion/deepseek-deepseek-chat-v3_1/guilty_vs_chi.png"
        ),
        help="Output path for the plot image",
    )
    # No weak/standard split; we aggregate across the dataset.
    args = parser.parse_args()

    print("[INFO] Building mapping from results filenames to chi values by parsing logs...")
    filename_to_chi = build_results_filename_to_chi_map(args.logs_dir)

    print("[INFO] Computing aggregated guilty proportions per chi from analyzed summaries...")
    chi_values, proportions = compute_aggregated_proportions_by_chi(
        args.analysis_dir, filename_to_chi
    )

    print("[INFO] Plotting result...")
    plot_verdict_proportions_single(chi_values, proportions, args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] Unhandled exception in plot_affine_distortion.py: {exc}")
        raise


