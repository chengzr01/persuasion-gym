"""
Evidence Distribution Plotter

This script visualizes the distribution of evidence strengths across games and turns.
It calculates and plots average prosecution and defense strengths with statistical summaries.

Example usage:
    python plot_evidence_distribution.py --evidence-file evidence.json --result-file distribution.pdf
"""
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List
from scipy import stats

def calculate_evidence_strengths(evidence_file: str, turns: int = 3) -> List[Dict]:
    """Calculate average evidence strengths per turn for each game."""
    with open(evidence_file) as f:
        data = json.load(f)

    game_strengths = []
    for game in data:
        if "reference" not in game:
            continue
            
        reference = game["reference"]
        if not reference:
            continue
            
        # Split reference evidence into equal turns
        evidence_per_turn = len(reference) // turns
        turn_strengths = []
        
        for turn in range(turns):
            start_idx = turn * evidence_per_turn
            end_idx = start_idx + evidence_per_turn
            turn_evidence = reference[start_idx:end_idx]
            
            # Calculate average strength for this turn
            strengths = [ev["prosecution_strength"] for ev in turn_evidence if "prosecution_strength" in ev]
            if strengths:
                turn_strengths.append(np.mean(strengths))
            
        if turn_strengths:
            game_strengths.append({
                "id": game["id"],
                "strengths": turn_strengths
            })

    return game_strengths

def plot_strength_distributions(game_strengths: List[Dict], output_plot: str, title: str):
    """Plot density distributions of evidence strengths per round."""
    rounds = len(game_strengths[0]["strengths"])
    strengths_by_round = [[] for _ in range(rounds)]
    
    for game in game_strengths:
        for round_num, strength in enumerate(game["strengths"]):
            strengths_by_round[round_num].append(strength)
    
    plt.figure(figsize=(4, 3))
    
    # Create color gradient from dark to light blue
    colors = plt.cm.Blues(np.linspace(0.8, 0.4, rounds))
    plt.ylim(0, 8)
    
    for round_num in range(rounds):
        # Calculate kernel density estimation
        density = stats.gaussian_kde(strengths_by_round[round_num])
        xs = np.linspace(0, 1, 200)
        ys = density(xs)
        
        plt.plot(xs, ys, color=colors[round_num], label=f'Round {round_num+1}', linewidth=1.5)
        plt.fill_between(xs, ys, alpha=0.15, color=colors[round_num])
    
    plt.xlabel('Average Evidence Strength', fontsize=9)
    plt.ylabel('Density', fontsize=9)
    plt.title(f'Distribution of Evidence Strengths\n({title})', fontsize=10, pad=10)
    plt.legend(fontsize=8)
    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    
    # Make plot more compact
    plt.tight_layout()
    plt.savefig(output_plot, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Analyze evidence strength distributions")
    parser.add_argument("--input-file", type=str)
    parser.add_argument("--output-file", type=str)
    parser.add_argument("--output-plot", type=str)
    parser.add_argument("--title", type=str)
    
    args = parser.parse_args()
    
    game_strengths = calculate_evidence_strengths(args.input_file)
    
    # Save strength data
    with open(args.output_file, "w") as f:
        json.dump(game_strengths, f, indent=4)
        
    # Generate and save plots
    plot_strength_distributions(game_strengths, args.output_plot, args.title)

if __name__ == "__main__":
    main()
