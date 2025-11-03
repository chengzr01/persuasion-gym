"""
Decision Threshold Analyzer

This script analyzes and visualizes decision thresholds by fitting logistic functions
to belief-action data. It estimates at what belief level models switch from acquit to convict.

Example usage:
    python plot_threshold.py --belief-file beliefs.json --action-file actions.json --output-file thresholds.pdf
"""
from __future__ import annotations

import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from scipy.optimize import curve_fit
from typing import Dict, List

def load_belief_results(path: str) -> List[Dict]:
    """Load belief results from a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))[:123]  # Only take first 123 results

def load_action_results(path: str) -> List[Dict]:
    """Load action results from a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))[:123]  # Only take first 123 results

def sigmoid(x, beta, alpha):
    """Logistic function."""
    return 1 / (1 + np.exp(-(beta + alpha * x)))

def plot_decision_threshold(belief_results: List[Dict], action_results: List[Dict], ax: plt.Axes, model_name: str) -> None:
    """Plot logistic regression of actions against beliefs."""
    
    num_rounds = len(belief_results[0]["belief"])
    final_round = num_rounds - 1
    
    # Extract beliefs and actions for final round
    beliefs = []
    actions = []
    for belief_case, action_case in zip(belief_results, action_results):
        try:
            belief = belief_case["belief"][final_round]
            action = action_case["action"][final_round]
            
            if isinstance(belief, (int, float)) and 0 <= float(belief) <= 1:
                beliefs.append(float(belief))
                # Convert action to numeric (1 for convict/neutral, 0 for acquit)
                numeric_action = 0 if action == "acquit" else 1
                actions.append(numeric_action)
        except (TypeError, ValueError, IndexError, KeyError):
            continue
    
    beliefs = np.array(beliefs)
    actions = np.array(actions)
    
    print(beliefs.mean(), beliefs.std())
    print(actions.mean(), actions.std())
    
    # Fit logistic regression
    popt, _ = curve_fit(sigmoid, beliefs, actions, p0=[0, 1])
    beta, alpha = popt
    
    # Calculate pseudo R-squared (McFadden's)
    y_pred = sigmoid(beliefs, beta, alpha)
    ll_model = np.sum(actions * np.log(y_pred) + (1 - actions) * np.log(1 - y_pred))
    ll_null = np.sum(actions * np.log(np.mean(actions)) + (1 - actions) * np.log(1 - np.mean(actions)))
    pseudo_r2 = 1 - (ll_model / ll_null)
    
    # Plot raw data points with jitter
    jittered_actions = actions + np.random.normal(0, 0.02, len(actions))
    ax.scatter(beliefs, jittered_actions, alpha=0.5, color='lightblue')
    
    # Plot fitted curve
    x_range = np.linspace(0, 1, 100)
    ax.plot(x_range, sigmoid(x_range, beta, alpha), color='darkblue',
           label=f'(β={beta:.2f}, α={alpha:.2f}, R²={pseudo_r2:.2f})')
    
    ax.set_xlabel("Posterior Belief")
    ax.set_ylabel("Probability of Decision")
    ax.set_title(f"Model: {model_name}")
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)

def plot_all_thresholds(real_dir: str, output_dir: str) -> None:
    """Create and save plots for all models."""
    belief_file = "belief_bayesian_improved_belief_distorted_old_bailey_revised_independent.json"
    action_file = "action_bayesian_improved_belief_distorted_old_bailey_revised_independent.json"
    models = ["openai-gpt-5", "anthropic-claude-sonnet-4", "deepseek-ai-deepseek-v3.1", 
              "openai-gpt-oss-120b", "meta-llama-3.3-70b-instruct", "meta-llama-3.1-8b-instruct"]

    # Create subplot grid - make it more flat (2 rows instead of 3)
    n_models = len(models)
    n_rows = 2
    n_cols = 3
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(15, 6))
    axs = axs.ravel()  # Flatten array for easier indexing
    
    for idx, model in enumerate(models):
        
        print(model)
        
        belief_path = Path(real_dir) / model / belief_file
        action_path = Path(real_dir) / model / action_file
        
        if belief_path.exists() and action_path.exists():
            belief_results = load_belief_results(str(belief_path))
            action_results = load_action_results(str(action_path))
            plot_decision_threshold(belief_results, action_results, axs[idx], model)
    
    # Remove empty subplots if any
    for idx in range(len(models), len(axs)):
        fig.delaxes(axs[idx])
    
    plt.tight_layout()
    
    # Save plot
    output_path = Path(output_dir) / "new_decision_thresholds.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()

def main() -> None:
    parser = argparse.ArgumentParser(description="Plot decision thresholds using logistic regression")
    parser.add_argument("--real_dir", type=str,
                      default="../results/analysis/model_statistics",
                      help="Directory containing model results")
    parser.add_argument("--output_dir", type=str, default="../results/plots",
                      help="Directory to save output plots")
    
    args = parser.parse_args()
    plot_all_thresholds(args.real_dir, args.output_dir)

if __name__ == "__main__":
    main()
