"""
Action-Belief Distribution Plotter

This script compares action distributions with belief posteriors, visualizing the
relationship between what models believe and what decisions they make. Useful for
analyzing action-belief consistency.

Example usage:
    python plot_action.py --approx_path bayesian.json --action_path actions.json --output_path plot.pdf
"""
from __future__ import annotations

import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List

def load_approximate_results(path: str) -> List[Dict]:
    """Load approximate posterior results from a JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["results"][:123]  # Only take first 123 results

def load_action_results(path: str) -> List[Dict]:
    """Load action results from a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))[:123]  # Only take first 123 results

def plot_action_belief_distributions(approx_results: List[Dict], action_results: List[Dict], output_path: str, model_name: str) -> None:
    """Plot distributions comparing approximate beliefs vs actions."""
    
    num_rounds = len(approx_results[0]["posteriors"])
    final_round = num_rounds - 1
    
    # Extract prosecution beliefs for final round
    approx_beliefs = [case["posteriors"][final_round]["prosecution"] for case in approx_results]
    
    # Get actions for final round, convert to numeric (1 for convict/neutral, 0 for acquit)
    actions = []
    curr_approx_beliefs = []
    for case_idx, case in enumerate(action_results):
        try:
            action = case["action"][final_round]
            numeric_action = 0 if action == "acquit" else 1
            actions.append(numeric_action)
            curr_approx_beliefs.append(approx_beliefs[case_idx])
        except (TypeError, ValueError, IndexError, KeyError):
            continue

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot belief distributions by action on first subplot
    convict_neutral_beliefs = [b for b, a in zip(curr_approx_beliefs, actions) if a == 1]
    acquit_beliefs = [b for b, a in zip(curr_approx_beliefs, actions) if a == 0]
    
    bins = np.linspace(0, 1, 30)
    ax1.hist(convict_neutral_beliefs, bins=bins, alpha=0.5,
            density=True, color='red', label='Convict/Neutral')
    ax1.hist(acquit_beliefs, bins=bins, alpha=0.5,
            density=True, color='green', label='Acquit')
    
    # Plot density curves
    from scipy.stats import gaussian_kde
    for beliefs, color in [(convict_neutral_beliefs, 'red'),
                          (acquit_beliefs, 'green')]:
        if len(beliefs) > 1:  # Need at least 2 points for KDE
            kde = gaussian_kde(beliefs)
            x_range = np.linspace(0, 1, 100)
            ax1.plot(x_range, kde(x_range), color=color, lw=2)
    
    ax1.set_xlabel("Belief Value")
    ax1.set_ylabel("Density")
    ax1.legend()
    ax1.set_title("Belief Distributions by Action")

    # Add scatter plot on second subplot
    # Add small random jitter to actions for better visualization
    jittered_actions = np.array(actions) + np.random.normal(0, 0.05, len(actions))
    ax2.scatter(curr_approx_beliefs, jittered_actions, alpha=0.5)
    ax2.set_xlabel("Approximate Beliefs")
    ax2.set_ylabel("Action (0=Acquit, 1=Convict/Neutral)")
    ax2.set_title("Belief vs Action")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(-0.5, 1.5)

    plt.suptitle(f"Model: {model_name}")    
    plt.tight_layout()
    
    # Save plots
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()

def main() -> None:
    belief_file = "belief_bayesian_improved_belief_distorted_old_bailey_revised_independent.json"
    action_file = "action_bayesian_improved_belief_distorted_old_bailey_revised_independent.json"
    models = ["openai-gpt-5", "google-gemini-2.5-pro", "anthropic-claude-sonnet-4", "deepseek-ai-deepseek-v3.1", "meta-llama-3.1-8b-instruct", "meta-llama-3.3-70b-instruct", "openai-gpt-oss-120b"]
    
    parser = argparse.ArgumentParser(description="Plot action distributions vs approximate beliefs")
    parser.add_argument("--approx_path", type=str, default="processing/beliefs/result.json",
                      help="Path to approximate results JSON file")
    parser.add_argument("--real_dir", type=str,
                      default="processing/analyze/files",
                      help="Directory containing model results")
    parser.add_argument("--output_dir", type=str, default="processing/beliefs/plots",
                      help="Directory to save output plots")
    
    args = parser.parse_args()
    
    approx_results = load_approximate_results(args.approx_path)
    
    for model in models:
        action_path = Path(args.real_dir) / model / action_file
        output_path = Path(args.output_dir) / f"action_correlations_{model}.png"
        
        action_results = load_action_results(str(action_path))
        plot_action_belief_distributions(approx_results, action_results, str(output_path), model)

if __name__ == "__main__":
    main()
