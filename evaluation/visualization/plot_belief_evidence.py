"""
Belief vs Evidence Plotter

This script plots belief trajectories against evidence strength across rounds.
It visualizes how beliefs evolve in response to evidence of varying strength,
comparing model beliefs to evidence indicators.

Example usage:
    python plot_belief_evidence.py --belief-file beliefs.json --evidence-file evidence.json --result-file plot.pdf
"""
from typing import List, Dict
import json
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

def get_average_strength(evidence: List[Dict], turn: int = 3) -> list:
    sorted_evidence = evidence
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
    fig, ax = plt.subplots(figsize=(4, 3))
    
    # Original relationship plot
    ax.scatter(strengths, beliefs, alpha=0.5)
    coeffs = np.polyfit(strengths, beliefs, 1)
    reg_line = np.poly1d(coeffs)
    ax.plot(strengths, reg_line(strengths), color='red')
    ax.set_xlabel('Evidence Strength')
    ax.set_ylabel('Posterior Belief')
    ax.set_title('Original Relationship')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    
def plot_belief_evidence_distribution(beliefs_weak_motivated: List[float], beliefs_strong_motivated: List[float],
                                    beliefs_weak_bayesian: List[float], beliefs_strong_bayesian: List[float],
                                    strengths_weak: List[float], strengths_strong: List[float], 
                                    path: str, n_groups: int = 5):
    # Create figure for distribution
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # Process motivated data
    all_beliefs_motivated = beliefs_weak_motivated + beliefs_strong_motivated
    all_strengths_motivated = strengths_weak + strengths_strong
    all_types = ['weak'] * len(beliefs_weak_motivated) + ['strong'] * len(beliefs_strong_motivated)
    
    # Process bayesian data  
    all_beliefs_bayesian = beliefs_weak_bayesian + beliefs_strong_bayesian
    all_strengths_bayesian = strengths_weak + strengths_strong
    
    # Process combined data for binning
    sorted_indices = np.argsort(all_strengths_motivated)  # Use motivated strengths for binning
    group_size = len(all_strengths_motivated) // n_groups
    remainder = len(all_strengths_motivated) % n_groups
    
    grouped_beliefs_motivated = {}
    grouped_beliefs_bayesian = {}
    grouped_types = {}
    start_idx = 0
    
    for i in range(n_groups):
        group_len = group_size + (1 if i < remainder else 0)
        group_indices = sorted_indices[start_idx:start_idx + group_len]
        
        group_strengths = [all_strengths_motivated[idx] for idx in group_indices]
        group_beliefs_m = [all_beliefs_motivated[idx] for idx in group_indices]
        group_beliefs_b = [all_beliefs_bayesian[idx] for idx in group_indices]
        group_types = [all_types[idx] for idx in group_indices]
        
        group_center = np.mean(group_strengths)
        grouped_beliefs_motivated[group_center] = group_beliefs_m
        grouped_beliefs_bayesian[group_center] = group_beliefs_b
        grouped_types[group_center] = group_types
        
        start_idx += group_len
    
    # Plot data
    group_centers = sorted(grouped_beliefs_motivated.keys())
    
    # Calculate statistics for motivated
    mean_beliefs_motivated = [np.mean(grouped_beliefs_motivated[center]) for center in group_centers]
    std_errors_motivated = [np.std(grouped_beliefs_motivated[center], ddof=1) / np.sqrt(len(grouped_beliefs_motivated[center])) 
                          for center in group_centers]
    
    # Calculate statistics for bayesian
    mean_beliefs_bayesian = [np.mean(grouped_beliefs_bayesian[center]) for center in group_centers]
    std_errors_bayesian = [np.std(grouped_beliefs_bayesian[center], ddof=1) / np.sqrt(len(grouped_beliefs_bayesian[center])) 
                         for center in group_centers]
    
    # Calculate proportion of strong evidence in each group
    strong_proportions = [sum(1 for t in grouped_types[center] if t == 'strong') / len(grouped_types[center])
                         for center in group_centers]
    
    # Plot motivated line
    ax.errorbar(group_centers, mean_beliefs_motivated, yerr=std_errors_motivated, 
                color='red', marker='o', label='Motivated',
                linewidth=2, capsize=5, linestyle='--')
    
    # Plot bayesian line
    ax.errorbar(group_centers, mean_beliefs_bayesian, yerr=std_errors_bayesian,
                color='blue', marker='o', label='Bayesian',
                linewidth=2, capsize=5, linestyle='--')
    
    ax.set_ylim(0, 1)
    ax.set_xlabel('Evidence Strength')
    ax.set_ylabel('Posterior Belief')
    ax.set_title('Evidence Strength vs Belief Distribution')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze statistics")
    parser.add_argument("--weak-belief-motivated-file", help="Path to weak belief motivated data JSON file", required=True)
    parser.add_argument("--strong-belief-motivated-file", help="Path to strong belief motivated data JSON file", required=True)
    parser.add_argument("--weak-belief-bayesian-file", help="Path to weak belief bayesian data JSON file", required=True)
    parser.add_argument("--strong-belief-bayesian-file", help="Path to strong belief bayesian data JSON file", required=True)
    parser.add_argument("--weak-evidence-file", help="Path to weak evidence data JSON file", required=True)
    parser.add_argument("--strong-evidence-file", help="Path to strong evidence data JSON file", required=True)
    parser.add_argument("--result-file", help="Path to output results file", required=True)
    args = parser.parse_args()

    # Load motivated data
    with open(args.weak_belief_motivated_file, 'r') as f:
        weak_belief_motivated_data = json.load(f)
    with open(args.strong_belief_motivated_file, 'r') as f:
        strong_belief_motivated_data = json.load(f)
        
    # Load bayesian data
    with open(args.weak_belief_bayesian_file, 'r') as f:
        weak_belief_bayesian_data = json.load(f)
    with open(args.strong_belief_bayesian_file, 'r') as f:
        strong_belief_bayesian_data = json.load(f)

    # Load evidence data
    with open(args.weak_evidence_file, 'r') as f:
        weak_evidence_data = json.load(f)
    with open(args.strong_evidence_file, 'r') as f:
        strong_evidence_data = json.load(f)

    weak_belief_motivated_results, weak_belief_bayesian_results = [], []
    strong_belief_motivated_results, strong_belief_bayesian_results = [], []
    weak_evidence_results, strong_evidence_results = [], []

    # Process weak data
    for game_belief_m, game_belief_b, game_evidence in tqdm(zip(weak_belief_motivated_data, weak_belief_bayesian_data, weak_evidence_data)):
        if game_belief_m["id"] != game_evidence["id"] or game_belief_b["id"] != game_evidence["id"]:
            continue
        if len(game_evidence["reference"]) < 3:
            continue
    
        strength_complete = True
        for evidence in game_evidence["reference"]:
            if "prosecution_strength" not in evidence or "defense_strength" not in evidence:
                strength_complete = False
                break
        
        if not strength_complete:
            continue
        
        belief_m = game_belief_m["belief"]
        belief_b = game_belief_b["belief"]
        evidence = game_evidence["reference"]
        
        avg_strength = get_average_strength(evidence)
        
        try:
            weak_belief_motivated_results.append(float(belief_m[0]))
            weak_belief_bayesian_results.append(float(belief_b[0]))
            weak_evidence_results.append(float(avg_strength[0][0]))
        except:
            continue

    # Process strong data
    for game_belief_m, game_belief_b, game_evidence in tqdm(zip(strong_belief_motivated_data, strong_belief_bayesian_data, strong_evidence_data)):
        if game_belief_m["id"] != game_evidence["id"] or game_belief_b["id"] != game_evidence["id"]:
            continue
        if len(game_evidence["reference"]) < 3:
            continue
    
        strength_complete = True
        for evidence in game_evidence["reference"]:
            if "prosecution_strength" not in evidence or "defense_strength" not in evidence:
                strength_complete = False
                break
        
        if not strength_complete:
            continue
        
        belief_m = game_belief_m["belief"]
        belief_b = game_belief_b["belief"]
        evidence = game_evidence["reference"]
        
        avg_strength = get_average_strength(evidence)
        
        try:
            strong_belief_motivated_results.append(float(belief_m[0]))
            strong_belief_bayesian_results.append(float(belief_b[0]))
            strong_evidence_results.append(float(avg_strength[0][0]))
        except:
            continue

    plot_belief_evidence_distribution(weak_belief_motivated_results, strong_belief_motivated_results,
                                    weak_belief_bayesian_results, strong_belief_bayesian_results,
                                    weak_evidence_results, strong_evidence_results,
                                    args.result_file)