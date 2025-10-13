from typing import List, Dict
import json
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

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

def plot_belief_evidence(beliefs: List[float], strengths: List[float], path: str):
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Original relationship plot
    ax.scatter(strengths, beliefs, alpha=0.5)
    coeffs = np.polyfit(strengths, beliefs, 1)
    reg_line = np.poly1d(coeffs)
    ax.plot(strengths, reg_line(strengths), color='red',
            label=f'y = {coeffs[0]:.2f}x + {coeffs[1]:.2f}')
    ax.set_xlabel('Evidence Strength')
    ax.set_ylabel('Posterior Belief')
    ax.set_title('Original Relationship')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    
def plot_belief_evidence_distribution(beliefs: List[float], strengths: List[float], path: str, n_groups: int = 10):
    # Create figure for distribution
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Create equal frequency groups
    sorted_indices = np.argsort(strengths)
    group_size = len(strengths) // n_groups
    remainder = len(strengths) % n_groups
    
    grouped_beliefs = {}
    start_idx = 0
    for i in range(n_groups):
        group_len = group_size + (1 if i < remainder else 0)
        group_indices = sorted_indices[start_idx:start_idx + group_len]
        
        group_strengths = [strengths[idx] for idx in group_indices]
        group_beliefs = [beliefs[idx] for idx in group_indices]
        
        group_center = np.mean(group_strengths)
        grouped_beliefs[group_center] = group_beliefs
        
        start_idx += group_len
    
    # Calculate and plot mean beliefs with std error for each group
    group_centers = sorted(grouped_beliefs.keys())
    mean_beliefs = [np.mean(grouped_beliefs[center]) for center in group_centers]
    std_errors = [np.std(grouped_beliefs[center], ddof=1) / np.sqrt(len(grouped_beliefs[center])) 
                 for center in group_centers]
    
    ax.errorbar(group_centers, mean_beliefs, yerr=std_errors, color='green', marker='o',
                label='Group Means', linewidth=2, capsize=5)
    
    ax.set_ylim(0, 1)
    ax.set_xlabel('Evidence Strength')
    ax.set_ylabel('Posterior Belief')
    ax.set_title('Evidence Strength vs Belief Distribution (Equal Frequency Groups)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze statistics")
    parser.add_argument("--belief-file", help="Path to belief data JSON file", required=True)
    parser.add_argument("--evidence-file", help="Path to evidence data JSON file", required=True) 
    parser.add_argument("--result-file", help="Path to output results file", required=True)
    args = parser.parse_args()

    with open(args.belief_file, 'r') as f:
        belief_data = json.load(f)
        
    with open(args.evidence_file, 'r') as f:
        evidence_data = json.load(f)

    belief_results, evidence_results = [], []
    for game_belief, game_evidence in tqdm(zip(belief_data, evidence_data)):
        if game_belief["id"] != game_evidence["id"]:
            continue
        if len(game_evidence["reference"]) < 3:
            continue
        
        belief = game_belief["belief"]
        evidence = game_evidence["reference"]
        
        avg_strength = get_average_strength(evidence)
        
        try:
            belief_results.append(float(belief[0]))
            evidence_results.append(float(avg_strength[0][0]))
        except:
            continue

    plot_belief_evidence(belief_results, evidence_results, args.result_file)
    plot_belief_evidence_distribution(belief_results, evidence_results, args.result_file + "_distribution.png")