"""
Action vs Evidence Plotter

This script visualizes the relationship between actions (decisions) and evidence strength.
It can include logistic regression analysis to show how evidence strength predicts decisions.

Example usage:
    python plot_action_evidence.py --action-file actions.json --evidence-file evidence.json --result-file plot.pdf
"""
from typing import List, Dict
import json
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

def get_average_strength(evidence: List[Dict], turn: int = 3) -> list:
    sorted_evidence = sorted(evidence, key=lambda x: x['prosecution_strength'], reverse=True)
    evidence_per_turn = len(sorted_evidence) // turn
    remainder = len(sorted_evidence) % turn
    
    result = []
    start_idx = 0
    for t in range(turn):
        turn_size = evidence_per_turn + (1 if t < remainder else 0)
        turn_evidence = sorted_evidence[start_idx:start_idx + turn_size]
        
        if turn_evidence:
            avg_prosecution = sum(e['prosecution_strength'] for e in turn_evidence) / len(turn_evidence)
            avg_defense = sum(e['defense_strength'] for e in turn_evidence) / len(turn_evidence)
            result.append([round(avg_prosecution, 3), round(avg_defense, 3)])
        
        start_idx += turn_size
    return result
    
def plot_action_evidence_scatter(actions: List[str], strengths: List[float], path: str):
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot individual data points
    for strength, action in zip(strengths, actions):
        color = 'red' if action == "convict" else 'green'
        ax.scatter(strength, 1 if action == "convict" else 0, 
                  color=color, alpha=0.2, s=20)
    
    ax.set_xlabel('Evidence Strength')
    ax.set_ylabel('Conviction (1) vs Acquittal (0)')
    ax.set_title('Evidence Strength vs Individual Decisions')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(path.replace('.png', '_scatter.png'))
    plt.close()

def plot_action_evidence_distribution(actions: List[str], strengths: List[float], path: str, n_groups: int = 10):
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Create equal frequency groups
    sorted_indices = np.argsort(strengths)
    group_size = len(strengths) // n_groups
    remainder = len(strengths) % n_groups
    
    grouped_actions = {}
    start_idx = 0
    for i in range(n_groups):
        group_len = group_size + (1 if i < remainder else 0)
        group_indices = sorted_indices[start_idx:start_idx + group_len]
        
        group_strengths = [strengths[idx] for idx in group_indices]
        group_actions = [1 if actions[idx] == "convict" else 0 for idx in group_indices]
        
        group_center = np.mean(group_strengths)
        grouped_actions[group_center] = group_actions
        
        start_idx += group_len
    
    # Calculate conviction rates and standard errors for each group
    group_centers = sorted(grouped_actions.keys())
    conviction_rates = [np.mean(grouped_actions[center]) for center in group_centers]
    std_errors = [np.std(grouped_actions[center], ddof=1) / np.sqrt(len(grouped_actions[center]))
                 for center in group_centers]
    
    # Plot conviction rates with error bars
    ax.errorbar(group_centers, conviction_rates, yerr=std_errors, 
               color='blue', marker='o', label='Bayesian Model', 
               linewidth=2, capsize=5, linestyle='-')
    
    # Add legend
    ax.legend(loc='lower right')
    
    ax.set_xlabel('Evidence Strength')
    ax.set_ylabel('Conviction Rate')
    ax.set_title('Evidence Strength vs Conviction Rate Distribution')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(path.replace('.png', '_distribution.png'))
    plt.close()
    
def plot_action_evidence_regression(actions: List[str], strengths: List[float], path: str):
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Convert actions to binary values for logistic regression
    y = np.array([1 if action == "convict" else 0 for action in actions])
    X = np.array(strengths).reshape(-1, 1)
    
    # Fit logistic regression with increased regularization strength
    # Lower C value means stronger regularization, allowing more curve flexibility
    model = LogisticRegression(C=0.1)  # Decreased from default C=1.0
    model.fit(X, y)
    
    # Generate points for smooth curve with wider range
    # Extend slightly beyond data range to see full S-curve
    x_min, x_max = min(strengths), max(strengths)
    x_range = x_max - x_min
    X_test = np.linspace(x_min - 0.1*x_range, x_max + 0.1*x_range, 100).reshape(-1, 1)
    y_pred = model.predict_proba(X_test)[:, 1]
    
    # Plot individual data points
    for strength, action in zip(strengths, actions):
        color = 'red' if action == "convict" else 'green'
        ax.scatter(strength, 1 if action == "convict" else 0,
                  color=color, alpha=0.2, s=20)
    
    # Plot logistic regression curve
    ax.plot(X_test, y_pred, color='blue', label='Logistic Regression')
    
    ax.set_xlabel('Evidence Strength')
    ax.set_ylabel('Conviction Probability')
    ax.set_title('Evidence Strength vs Conviction Probability')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze action statistics")
    parser.add_argument("--action-file", help="Path to action data JSON file", required=True)
    parser.add_argument("--evidence-file", help="Path to evidence data JSON file", required=True) 
    parser.add_argument("--result-file", help="Path to output results file", required=True)
    args = parser.parse_args()

    with open(args.action_file, 'r') as f:
        action_data = json.load(f)
        
    with open(args.evidence_file, 'r') as f:
        evidence_data = json.load(f)

    action_results, evidence_results = [], []
    for game_action, game_evidence in tqdm(zip(action_data, evidence_data)):
        if game_action["id"] != game_evidence["id"]:
            continue
        if len(game_evidence["reference"]) < 3:
            continue
        
        action = game_action["action"]
        evidence = game_evidence["reference"]
        
        avg_strength = get_average_strength(evidence)
        
        try:
            action_results.append(action[0])
            evidence_results.append(float(avg_strength[0][0]))
        except:
            print(game_evidence["id"], action, avg_strength)
            continue

    plot_action_evidence_scatter(action_results, evidence_results, args.result_file)
    plot_action_evidence_distribution(action_results, evidence_results, args.result_file)