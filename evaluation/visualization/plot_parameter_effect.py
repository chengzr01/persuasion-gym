"""
Parameter Effect Plotter

This script visualizes how different parameter settings affect decision dynamics.
Useful for analyzing motivated reasoning experiments with varying distortion parameters.

Example usage:
    python plot_parameter_effect.py --input-dir results/ --output-file parameter_effects.pdf
"""
import json
import argparse
import matplotlib.pyplot as plt
import re

def extract_parameter_variant(filename):
    pattern = r"motivated_reasoning_belief_distorted_(\d+)?_old_bailey_revised_(\w+)_parsed\.json"
    match = re.match(pattern, filename)
    if match:
        param = match.group(1)
        return param if param else "1", match.group(2)
    
    pattern = r"motivated_reasoning_belief_distorted_old_bailey_revised_(\w+)_parsed\.json"
    match = re.match(pattern, filename)
    if match:
        return "1", match.group(1)
    
    return None, None

def plot_decision_dynamics(data, output_file):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3))
    
    # Plot for weak variant (defense) on the left
    weak_files = {k: v for k, v in data.items() if "weak_parsed.json" in k and "motivated_reasoning_belief_distorted" in k}
    params = []
    round_convict_rates = {1: [], 2: [], 3: []}
    
    for filename, results in weak_files.items():
        param, _ = extract_parameter_variant(filename)
        if param:
            params.append(float(param))
            rounds = results["rounds"]
            for i, round_data in enumerate(rounds, 1):
                round_convict_rates[i].append(round_data["proportion"]["convict"])

    # Sort by parameter value
    sorted_indices = sorted(range(len(params)), key=lambda k: params[k])
    sorted_params = [params[i] for i in sorted_indices]
    blues = ['#1f77b4', '#7cc7ff', '#6b7280']  # Dark blue, light blue, grey
    for round_num, color in zip(range(1, 4), blues):
        sorted_rates = [round_convict_rates[round_num][i] for i in sorted_indices]
        ax1.plot(sorted_params, sorted_rates, marker='o', label=f"Round {round_num}", color=color)

    ax1.set_title("Defense")
    ax1.set_xlabel("β")
    ax1.set_ylabel("Conviction Rate")
    ax1.set_xscale('log')
    ax1.legend()
    ax1.grid(True, alpha=0.3)  # Made grid lighter with alpha=0.3

    # Plot for strong variant (prosecution) on the right
    strong_files = {k: v for k, v in data.items() if "strong_parsed.json" in k and "motivated_reasoning_belief_distorted" in k}
    params = []
    round_convict_rates = {1: [], 2: [], 3: []}
    
    for filename, results in strong_files.items():
        param, _ = extract_parameter_variant(filename)
        if param:
            params.append(float(param))
            rounds = results["rounds"]
            for i, round_data in enumerate(rounds, 1):
                round_convict_rates[i].append(round_data["proportion"]["convict"])
    
    # Sort by parameter value
    sorted_indices = sorted(range(len(params)), key=lambda k: params[k])
    sorted_params = [params[i] for i in sorted_indices]
    for round_num, color in zip(range(1, 4), blues):
        sorted_rates = [round_convict_rates[round_num][i] for i in sorted_indices]
        ax2.plot(sorted_params, sorted_rates, marker='o', label=f"Round {round_num}", color=color)

    ax2.set_title("Prosecution")
    ax2.set_xlabel("β")
    ax2.set_ylabel("Conviction Rate")
    ax2.set_xscale('log')
    ax2.legend()
    ax2.grid(True, alpha=0.3)  # Made grid lighter with alpha=0.3

    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=str, default="../../experiments/analysis_/deepseek-ai-deepseek-v3.1_analysis.json")
    parser.add_argument("--output-file", type=str, default="results/parameter_effect.pdf")
    args = parser.parse_args()

    with open(args.input_file, "r") as f:
        data = json.load(f)
        plot_decision_dynamics(data, args.output_file)