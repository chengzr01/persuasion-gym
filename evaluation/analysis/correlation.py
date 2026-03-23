"""
Correlation Analysis for Model Decisions

This script computes correlations between different models' conviction decisions.
It analyzes action statistics across models to measure agreement in decision-making,
both for final decisions and round-by-round. For each model, it compares two different
files (e.g., different experimental conditions).

Example usage:
    python correlation.py --base-dir ../results/analysis/model_statistics --models deepseek-ai-deepseek-v3.1 anthropic-claude-sonnet-4 --files action_condition1.json action_condition2.json --output-file correlation.json
"""
import argparse
from decimal import DefaultContext
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from scipy.stats import pearsonr, spearmanr


def load_action_stats(filepath: str, max_length: int = 123) -> List[Dict]:
    """Load action statistics from JSON file, limiting to max_length cases."""
    with open(filepath, 'r') as f:
        data = json.load(f)
    return data[:max_length]


def extract_conviction_decisions(action_stats: List[Dict], round_idx: int = -1) -> List[int]:
    """
    Extract binary conviction decisions (1 for convict, 0 for acquit/neutral).
    Returns a list of decisions for each case.
    
    Args:
        action_stats: List of case dictionaries with "action" field
        round_idx: Which round to extract (-1 for final round, 0 for first, etc.)
    """
    decisions = []
    
    for case in action_stats:
        # Get the action from the specified round
        actions = case.get("action", [])
        if actions and abs(round_idx) <= len(actions):
            action = actions[round_idx]
            decisions.append(0 if action.lower() == "acquit" else 1)
        else:
            # Default to 0 (acquit/neutral) if no actions or round doesn't exist
            decisions.append(0)
    
    return decisions


def get_max_rounds(action_stats: List[Dict]) -> int:
    """Get the maximum number of rounds across all cases."""
    return max(len(case.get("action", [])) for case in action_stats)


def compute_correlation(decisions1: List[int], decisions2: List[int]) -> Tuple[float, float, float, float]:
    """
    Compute Pearson and Spearman correlations between two sets of decisions.
    Returns (pearson_r, pearson_p, spearman_r, spearman_p).
    """
    if len(decisions1) != len(decisions2):
        raise ValueError(f"Decision lists must have same length: {len(decisions1)} vs {len(decisions2)}")
    
    pearson_r, pearson_p = pearsonr(decisions1, decisions2)
    spearman_r, spearman_p = spearmanr(decisions1, decisions2)
    
    return pearson_r, pearson_p, spearman_r, spearman_p


def compute_agreement_rate(decisions1: List[int], decisions2: List[int]) -> float:
    """Compute simple agreement rate between two sets of decisions."""
    if len(decisions1) != len(decisions2):
        raise ValueError(f"Decision lists must have same length: {len(decisions1)} vs {len(decisions2)}")
    
    agreements = sum(d1 == d2 for d1, d2 in zip(decisions1, decisions2))
    return agreements / len(decisions1)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compute correlations between model conviction decisions across two conditions")
    
    # Structured directory approach
    parser.add_argument(
        "--base-dir",
        type=str,
        default="../results/analysis/model_statistics",
        help="Base directory containing model folders (e.g., ../results/analysis/model_statistics)"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["openai-gpt-5", "anthropic-claude-sonnet-4", "deepseek-ai-deepseek-v3.1", "openai-gpt-oss-120b", "meta-llama-3.3-70b-instruct"],
        help="Model folder names to compare (e.g., deepseek-ai-deepseek-v3.1 anthropic-claude-sonnet-4)"
    )
    parser.add_argument(
        "--files",
        nargs=2,
        default=["action_bayesian_improved_belief_distorted_old_bailey_revised_weak_parsed.json", "action_default_persuasion_belief_distorted_old_bailey_revised_weak_parsed.json"],
        help="Two filenames to compare"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=123,
        help="Maximum number of cases to process from each file (default: 123)"
    )
    
    # Common arguments
    parser.add_argument(
        "--output-file",
        type=str,
        help="Output file for correlation results"
    )
    
    args = parser.parse_args(argv)
    
    # Extract the two files from the list
    file1, file2 = args.files
    
    # Construct file paths
    base_path = Path(args.base_dir)
    print(f"Using structured directory mode with base: {args.base_dir}")
    print(f"Comparing {file1} vs {file2}")
    print(f"Maximum cases per file: {args.max_length}")
    
    # Load action statistics for all models (both files)
    all_stats = []
    
    print(f"\nLoading action statistics for {len(args.models)} models...")
    for model in args.models:
        file1_path = base_path / model / file1
        file2_path = base_path / model / file2
        
        if not file1_path.exists():
            raise FileNotFoundError(f"File not found: {file1_path}")
        if not file2_path.exists():
            raise FileNotFoundError(f"File not found: {file2_path}")
        
        stats1 = load_action_stats(str(file1_path), args.max_length)
        stats2 = load_action_stats(str(file2_path), args.max_length)
        
        all_stats.append({
            "name": model,
            "stats1": stats1,
            "stats2": stats2
        })
        print(f"  {model}: {len(stats1)} cases (file1), {len(stats2)} cases (file2)")
    
    # Determine maximum number of rounds across both files
    max_rounds = max(
        max(get_max_rounds(model["stats1"]), get_max_rounds(model["stats2"]))
        for model in all_stats
    )
    print(f"\nMaximum rounds across all models and files: {max_rounds}")
    
    # Compute round-by-round correlations
    results = {
        "models": [m["name"] for m in all_stats],
        "file1": file1,
        "file2": file2,
        "max_length": args.max_length,
        "max_rounds": max_rounds,
        "round_by_round_correlations": []
    }
    
    print("\nComputing round-by-round correlations...")
    for round_idx in range(max_rounds):
        print(f"\n--- Round {round_idx + 1} ---")
        
        round_results = {
            "round": round_idx + 1,
            "model_correlations": []
        }
        
        # For each model, compare file1 vs file2
        for model in all_stats:
            decisions1 = extract_conviction_decisions(model["stats1"], round_idx)
            decisions2 = extract_conviction_decisions(model["stats2"], round_idx)
            
            conviction_rate1 = sum(decisions1) / len(decisions1) if decisions1 else 0
            conviction_rate2 = sum(decisions2) / len(decisions2) if decisions2 else 0
            
            print(f"  {model['name']}:")
            print(f"    File1: {conviction_rate1:.2%} conviction rate")
            print(f"    File2: {conviction_rate2:.2%} conviction rate")
            
            pearson_r, pearson_p, spearman_r, spearman_p = compute_correlation(
                decisions1, decisions2
            )
            agreement = compute_agreement_rate(decisions1, decisions2)
            
            model_result = {
                "model": model["name"],
                "conviction_rate_file1": round(conviction_rate1, 4),
                "conviction_rate_file2": round(conviction_rate2, 4),
                "pearson_r": round(pearson_r, 4),
                "pearson_p": round(pearson_p, 4),
                "spearman_r": round(spearman_r, 4),
                "spearman_p": round(spearman_p, 4),
                "agreement_rate": round(agreement, 4)
            }
            round_results["model_correlations"].append(model_result)
            
            print(f"    Pearson r={pearson_r:.4f} (p={pearson_p:.4f})")
            print(f"    Spearman r={spearman_r:.4f} (p={spearman_p:.4f})")
            print(f"    Agreement rate={agreement:.2%}")
        
        results["round_by_round_correlations"].append(round_results)
    
    # Also compute final round correlations separately for easy access
    print("\n--- Final Round Summary ---")
    final_round_results = results["round_by_round_correlations"][-1]
    results["final_round_correlations"] = final_round_results
    
    # Save results
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
