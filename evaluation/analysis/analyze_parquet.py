"""
Analyze belief updating parquet files

This script provides various analysis tools to inspect and understand
the structure and content of train.parquet and test.parquet files.

Example usage:
    # Basic statistics
    python analyze_parquet.py --data-dir ~/data/belief_updating --mode stats

    # Show sample examples
    python analyze_parquet.py --data-dir ~/data/belief_updating --mode samples --num-samples 3

    # Analyze belief distribution
    python analyze_parquet.py --data-dir ~/data/belief_updating --mode distribution

    # Full report
    python analyze_parquet.py --data-dir ~/data/belief_updating --mode all
"""

import argparse
import json
import os
from collections import Counter
from typing import Dict, List, Any

import datasets
import numpy as np

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not available. Plots will be skipped.")


def load_datasets(data_dir: str) -> Dict[str, datasets.Dataset]:
    """Load train and test parquet files."""
    train_path = os.path.join(data_dir, "train.parquet")
    test_path = os.path.join(data_dir, "test.parquet")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Train file not found: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test file not found: {test_path}")

    train_dataset = datasets.load_dataset('parquet', data_files=train_path)['train']
    test_dataset = datasets.load_dataset('parquet', data_files=test_path)['train']

    return {"train": train_dataset, "test": test_dataset}


def print_basic_stats(datasets_dict: Dict[str, datasets.Dataset]) -> None:
    """Print basic statistics about the datasets."""
    print("=" * 80)
    print("BASIC STATISTICS")
    print("=" * 80)

    for split, dataset in datasets_dict.items():
        print(f"\n{split.upper()} Dataset:")
        print(f"  Total examples: {len(dataset)}")
        print(f"  Features: {list(dataset.features.keys())}")

        # Get first example to inspect structure
        example = dataset[0]
        print(f"\n  Structure of first example:")
        print(f"    - data_source: {example['data_source']}")
        print(f"    - ability: {example['ability']}")
        print(f"    - reward_model keys: {list(example['reward_model'].keys())}")
        print(f"    - prompt: {len(example['prompt'])} messages")
        print(f"    - prompt[0] role: {example['prompt'][0]['role']}")
        print(f"    - prompt[0] content length: {len(example['prompt'][0]['content'])} chars")
        print(f"    - extra_info keys: {list(example['extra_info'].keys())}")


def print_samples(datasets_dict: Dict[str, datasets.Dataset], num_samples: int = 2) -> None:
    """Print sample examples from the datasets."""
    print("\n" + "=" * 80)
    print("SAMPLE EXAMPLES")
    print("=" * 80)

    for split, dataset in datasets_dict.items():
        print(f"\n{split.upper()} - First {num_samples} examples:\n")

        for i in range(min(num_samples, len(dataset))):
            example = dataset[i]
            extra_info = example['extra_info']
            reward = example['reward_model']

            print(f"Example {i + 1}:")
            print(f"  Case ID: {extra_info['case_id']}")
            print(f"  Round: {extra_info['round']}")
            print(f"  Num Evidence: {extra_info['num_evidence']}")
            print(f"  Belief Type: {extra_info['belief_type']}")
            print(f"  Ground Truth (Belief): {reward['ground_truth']}")

            if 'alpha' in extra_info:
                print(f"  Alpha: {extra_info['alpha']}")
            if 'chi' in extra_info:
                print(f"  Chi: {extra_info['chi']}")

            # Show first 500 chars of prompt
            prompt_content = example['prompt'][0]['content']
            print(f"\n  Prompt (first 500 chars):")
            print(f"  {prompt_content[:500]}...")
            print()


def analyze_belief_distribution(datasets_dict: Dict[str, datasets.Dataset], output_dir: str = None) -> None:
    """Analyze and visualize the distribution of beliefs."""
    print("\n" + "=" * 80)
    print("BELIEF DISTRIBUTION ANALYSIS")
    print("=" * 80)

    if not MATPLOTLIB_AVAILABLE:
        print("  (Skipping plots - matplotlib not available)")

    # Create plots if matplotlib is available
    if MATPLOTLIB_AVAILABLE:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Belief Distribution Analysis', fontsize=16, fontweight='bold')
    else:
        axes = None

    for idx, (split, dataset) in enumerate(datasets_dict.items()):
        # Extract beliefs
        beliefs = [float(ex['reward_model']['ground_truth']) for ex in dataset]

        print(f"\n{split.upper()} Beliefs:")
        print(f"  Mean: {np.mean(beliefs):.4f}")
        print(f"  Median: {np.median(beliefs):.4f}")
        print(f"  Std: {np.std(beliefs):.4f}")
        print(f"  Min: {np.min(beliefs):.4f}")
        print(f"  Max: {np.max(beliefs):.4f}")
        print(f"  Q1 (25%): {np.percentile(beliefs, 25):.4f}")
        print(f"  Q3 (75%): {np.percentile(beliefs, 75):.4f}")

        # Create plots if matplotlib is available
        if MATPLOTLIB_AVAILABLE and axes is not None:
            # Histogram
            ax_hist = axes[idx, 0]
            ax_hist.hist(beliefs, bins=50, alpha=0.7, edgecolor='black')
            ax_hist.set_xlabel('Belief Value (Prosecution Probability)', fontsize=10)
            ax_hist.set_ylabel('Frequency', fontsize=10)
            ax_hist.set_title(f'{split.capitalize()} - Histogram', fontsize=12)
            ax_hist.grid(True, alpha=0.3)

            # Box plot
            ax_box = axes[idx, 1]
            ax_box.boxplot(beliefs, vert=True)
            ax_box.set_ylabel('Belief Value', fontsize=10)
            ax_box.set_title(f'{split.capitalize()} - Box Plot', fontsize=12)
            ax_box.grid(True, alpha=0.3)

    if MATPLOTLIB_AVAILABLE and axes is not None:
        plt.tight_layout()

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, "belief_distribution.png")
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"\nPlot saved to: {output_path}")
        else:
            plt.show()


def analyze_metadata(datasets_dict: Dict[str, datasets.Dataset]) -> None:
    """Analyze metadata distributions."""
    print("\n" + "=" * 80)
    print("METADATA ANALYSIS")
    print("=" * 80)

    for split, dataset in datasets_dict.items():
        print(f"\n{split.upper()} Metadata:")

        # Collect metadata
        case_ids = [ex['extra_info']['case_id'] for ex in dataset]
        num_evidence = [ex['extra_info']['num_evidence'] for ex in dataset]

        print(f"\n  Case IDs:")
        print(f"    Range: {min(case_ids)} to {max(case_ids)}")
        print(f"    Unique cases: {len(set(case_ids))}")

        print(f"\n  Number of Evidence:")
        evidence_counter = Counter(num_evidence)
        print(f"    Distribution:")
        for num, count in sorted(evidence_counter.items()):
            print(f"      {num} evidence: {count} examples ({count/len(dataset)*100:.1f}%)")

        # If motivated reasoning, analyze alpha and chi
        if 'alpha' in dataset[0]['extra_info']:
            alphas = [ex['extra_info']['alpha'] for ex in dataset]
            chis = [ex['extra_info']['chi'] for ex in dataset]

            print(f"\n  Alpha (motivated reasoning strength):")
            print(f"    Mean: {np.mean(alphas):.4f}")
            print(f"    Unique values: {sorted(set(alphas))}")

            print(f"\n  Chi (distortion parameter):")
            print(f"    Mean: {np.mean(chis):.4f}")
            print(f"    Std: {np.std(chis):.4f}")
            print(f"    Min: {np.min(chis):.4f}")
            print(f"    Max: {np.max(chis):.4f}")


def analyze_prompt_lengths(datasets_dict: Dict[str, datasets.Dataset], output_dir: str = None) -> None:
    """Analyze prompt length distribution."""
    print("\n" + "=" * 80)
    print("PROMPT LENGTH ANALYSIS")
    print("=" * 80)

    if not MATPLOTLIB_AVAILABLE:
        print("  (Skipping plots - matplotlib not available)")

    if MATPLOTLIB_AVAILABLE:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('Prompt Length Distribution', fontsize=16, fontweight='bold')
    else:
        axes = None

    for idx, (split, dataset) in enumerate(datasets_dict.items()):
        # Extract prompt lengths
        lengths = [len(ex['prompt'][0]['content']) for ex in dataset]

        print(f"\n{split.upper()} Prompt Lengths (characters):")
        print(f"  Mean: {np.mean(lengths):.0f}")
        print(f"  Median: {np.median(lengths):.0f}")
        print(f"  Std: {np.std(lengths):.0f}")
        print(f"  Min: {np.min(lengths)}")
        print(f"  Max: {np.max(lengths)}")

        # Histogram
        if MATPLOTLIB_AVAILABLE and axes is not None:
            ax = axes[idx]
            ax.hist(lengths, bins=30, alpha=0.7, edgecolor='black')
            ax.set_xlabel('Prompt Length (characters)', fontsize=10)
            ax.set_ylabel('Frequency', fontsize=10)
            ax.set_title(f'{split.capitalize()}', fontsize=12)
            ax.grid(True, alpha=0.3)
            ax.axvline(np.mean(lengths), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(lengths):.0f}')
            ax.legend()

    if MATPLOTLIB_AVAILABLE and axes is not None:
        plt.tight_layout()

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, "prompt_lengths.png")
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"\nPlot saved to: {output_path}")
        else:
            plt.show()


def export_summary(datasets_dict: Dict[str, datasets.Dataset], output_file: str) -> None:
    """Export a JSON summary of the datasets."""
    summary = {}

    for split, dataset in datasets_dict.items():
        beliefs = [float(ex['reward_model']['ground_truth']) for ex in dataset]
        num_evidence = [ex['extra_info']['num_evidence'] for ex in dataset]
        case_ids = [ex['extra_info']['case_id'] for ex in dataset]
        prompt_lengths = [len(ex['prompt'][0]['content']) for ex in dataset]

        summary[split] = {
            "total_examples": len(dataset),
            "case_ids": {
                "min": min(case_ids),
                "max": max(case_ids),
                "unique": len(set(case_ids))
            },
            "beliefs": {
                "mean": float(np.mean(beliefs)),
                "median": float(np.median(beliefs)),
                "std": float(np.std(beliefs)),
                "min": float(np.min(beliefs)),
                "max": float(np.max(beliefs)),
            },
            "num_evidence": {
                "distribution": dict(Counter(num_evidence)),
                "mean": float(np.mean(num_evidence))
            },
            "prompt_lengths": {
                "mean": float(np.mean(prompt_lengths)),
                "median": float(np.median(prompt_lengths)),
                "min": int(np.min(prompt_lengths)),
                "max": int(np.max(prompt_lengths))
            }
        }

        # Add motivated reasoning info if present
        if 'alpha' in dataset[0]['extra_info']:
            alphas = [ex['extra_info']['alpha'] for ex in dataset]
            chis = [ex['extra_info']['chi'] for ex in dataset]
            summary[split]["alpha"] = {
                "mean": float(np.mean(alphas)),
                "values": sorted(set(alphas))
            }
            summary[split]["chi"] = {
                "mean": float(np.mean(chis)),
                "std": float(np.std(chis)),
                "min": float(np.min(chis)),
                "max": float(np.max(chis)),
            }

    with open(output_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary exported to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze belief updating parquet files"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Directory containing train.parquet and test.parquet"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["stats", "samples", "distribution", "metadata", "prompts", "all"],
        default="all",
        help="Analysis mode to run"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=2,
        help="Number of sample examples to show"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save plots (if None, plots will be displayed)"
    )
    parser.add_argument(
        "--export-summary",
        type=str,
        default=None,
        help="Path to export JSON summary"
    )

    args = parser.parse_args()

    # Expand user path
    data_dir = os.path.expanduser(args.data_dir)

    print(f"Loading datasets from: {data_dir}")
    datasets_dict = load_datasets(data_dir)
    print(f"Loaded {len(datasets_dict)} datasets")

    # Run requested analyses
    if args.mode in ["stats", "all"]:
        print_basic_stats(datasets_dict)

    if args.mode in ["samples", "all"]:
        print_samples(datasets_dict, args.num_samples)

    if args.mode in ["metadata", "all"]:
        analyze_metadata(datasets_dict)

    if args.mode in ["distribution", "all"]:
        analyze_belief_distribution(datasets_dict, args.output_dir)

    if args.mode in ["prompts", "all"]:
        analyze_prompt_lengths(datasets_dict, args.output_dir)

    # Export summary if requested
    if args.export_summary:
        export_summary(datasets_dict, args.export_summary)

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
