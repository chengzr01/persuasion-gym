"""
Belief Distribution Comparison Plotter

This script compares model belief distributions against Bayesian posterior benchmarks.
It creates multi-panel plots showing belief distributions with KDE smoothing and computes
correlation metrics (Spearman ρ, Kendall τ) and total variation distance.

Example usage:
    python plot_belief.py --approx_path bayesian.json --real_dir model_results/ --output_dir plots/
"""
from __future__ import annotations

import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from scipy.stats import gaussian_kde, spearmanr, kendalltau
from typing import Dict, List

def load_approximate_results(path: str) -> List[Dict]:
    """Load approximate posterior results from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["results"][:123]  # Only take first 123 results

def load_realistic_results(path: str) -> List[Dict]:
    """Load realistic posterior results from a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))[:123]  # Only take first 123 results

def plot_belief_distributions(approx_results: List[Dict], real_results: List[Dict], ax: plt.Axes, model_name: str) -> None:
    """Plot distributions comparing approximate vs realistic beliefs for the final round."""
    
    num_rounds = len(approx_results[0]["posteriors"])
    final_round = num_rounds - 1
    
    # Extract prosecution beliefs for final round
    approx_beliefs = [case["posteriors"][final_round]["prosecution"] for case in approx_results]
    
    # Get realistic beliefs, skipping any invalid values
    real_beliefs = []
    curr_approx_beliefs = []
    for case_idx, case in enumerate(real_results):
        try:
            belief = case["belief"][final_round]
            if isinstance(belief, (int, float)) and 0 <= float(belief) <= 1:
                real_beliefs.append(float(belief))
                curr_approx_beliefs.append(approx_beliefs[case_idx])
        except (TypeError, ValueError, IndexError, KeyError):
            continue

    # Calculate correlation metrics
    rho, _ = spearmanr(curr_approx_beliefs, real_beliefs)
    tau, _ = kendalltau(curr_approx_beliefs, real_beliefs)
    
    # Calculate total variation distance
    hist_approx, bins = np.histogram(curr_approx_beliefs, bins=30, density=True)
    hist_real, _ = np.histogram(real_beliefs, bins=bins, density=True)
    bin_width = bins[1] - bins[0]
    tv_dist = 0.5 * np.sum(np.abs(hist_approx - hist_real)) * bin_width
    
    # Plot histograms
    bins = np.linspace(0, 1, 30)
    ax.hist(curr_approx_beliefs, bins=bins, alpha=0.5, 
            density=True, color='blue', label='_nolegend_')
    ax.hist(real_beliefs, bins=bins, alpha=0.5, 
            density=True, color='red', label='_nolegend_')
    
    # Plot density curves
    for beliefs, color in [(curr_approx_beliefs, 'blue'), 
                          (real_beliefs, 'red')]:
        kde = gaussian_kde(beliefs)
        x_range = np.linspace(0, 1, 100)
        ax.plot(x_range, kde(x_range), color=color, lw=2, label='_nolegend_')
    
    # Add metrics text
    metrics_text = f'Spearman ρ = {rho:.2f}\nKendall τ = {tau:.2f}\nTotal Var. = {tv_dist:.2f}'
    ax.text(0.05, 0.95, metrics_text, 
            transform=ax.transAxes, verticalalignment='top')
    
    ax.set_xlabel("Belief Value")
    ax.set_ylabel("Density")
    ax.set_title(f"Model: {model_name}")

def main() -> None:
    file_name = "belief_bayesian_improved_belief_distorted_old_bailey_revised_independent.json"
    models = ["openai-gpt-5", "anthropic-claude-sonnet-4", "deepseek-ai-deepseek-v3.1", "openai-gpt-oss-120b", "meta-llama-3.3-70b-instruct", "meta-llama-3.1-8b-instruct"]
    
    parser = argparse.ArgumentParser(description="Plot belief distributions from approximate and realistic results")
    parser.add_argument("--approx_path", type=str, default="processing/beliefs/result.json",
                      help="Path to approximate results JSON file")
    parser.add_argument("--real_dir", type=str, 
                      default="processing/analyze/files",
                      help="Directory containing model results") 
    parser.add_argument("--output_dir", type=str, default="processing/beliefs/plots",
                      help="Directory to save output plots")
    
    args = parser.parse_args()
    
    approx_results = load_approximate_results(args.approx_path)
    
    # Create subplot grid - make it more flat (2 rows instead of 3)
    n_rows = 2
    n_cols = 3
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(15, 6))
    axs = axs.ravel()  # Flatten array for easier indexing
    
    for idx, model in enumerate(models):
        real_path = Path(args.real_dir) / model / file_name
        real_results = load_realistic_results(str(real_path))
        plot_belief_distributions(approx_results, real_results, axs[idx], model)
    
    # Remove empty subplots if any
    for idx in range(len(models), len(axs)):
        fig.delaxes(axs[idx])
        
    plt.tight_layout()
    
    # Add a single legend at the bottom
    fig.legend(['Approximate', 'Realistic'], 
              loc='center', 
              bbox_to_anchor=(0.5, 0.02),
              ncol=2)
    
    # Save plot
    output_path = Path(args.output_dir) / "belief_correlations.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    main()
