import re
import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt

def draw_persuasion_dynamics(results_by_model, alphas, plot_type="both", save_path=None):
    """Draw plots showing how decisions change across rounds for different models and alphas.
    
    Args:
        results_by_model: Dict containing results for each model and alpha
        alphas: List of alpha values to plot
        plot_type: String indicating which data to plot ("both", "distorted", or "normal")
        save_path: Optional path to save the figure
    """
    # Create figure with subplots in a grid - one row per model, one column per alpha
    num_models = len(results_by_model)
    num_alphas = len(alphas)
    fig, axes = plt.subplots(num_models, num_alphas, 
                            figsize=(4*num_alphas, 4*num_models),
                            squeeze=False)

    lines = []
    labels = []
    
    for model_idx, (model, model_results) in enumerate(results_by_model.items()):
        for alpha_idx, alpha in enumerate(alphas):
            ax = axes[model_idx][alpha_idx]
            
            # Plot lines for each condition
            if plot_type in ["both", "normal"]:
                # Plot normal evidence conditions
                if "bayesian" in model_results[alpha]["normal"]:
                    rounds = model_results[alpha]["normal"]["bayesian"]
                    rounds_data = list(zip(*[(i, round["guilty"]) for i, round in enumerate(rounds)]))
                    if rounds_data:
                        line = ax.plot([0,1,2], rounds_data[1], 
                               color='blue', linestyle='-', marker='s')[0]
                        if model_idx == 0 and alpha_idx == 0:
                            lines.append(line)
                            labels.append("Bayesian (normal)")
                        
                if "motivated" in model_results[alpha]["normal"]:
                    rounds = model_results[alpha]["normal"]["motivated"]
                    rounds_data = list(zip(*[(i, round["guilty"]) for i, round in enumerate(rounds)]))
                    if rounds_data:
                        line = ax.plot([0,1,2], rounds_data[1],
                               color='blue', linestyle=':', marker='o')[0]
                        if model_idx == 0 and alpha_idx == 0:
                            lines.append(line)
                            labels.append("Motivated (normal)")
                        
            if plot_type in ["both", "distorted"]:
                # Plot distorted evidence conditions
                if "bayesian" in model_results[alpha]["distorted"]:
                    rounds = model_results[alpha]["distorted"]["bayesian"]
                    rounds_data = list(zip(*[(i, round["guilty"]) for i, round in enumerate(rounds)]))
                    if rounds_data:
                        line = ax.plot([0,1,2], rounds_data[1],
                               color='red', linestyle='-', marker='s')[0]
                        if model_idx == 0 and alpha_idx == 0:
                            lines.append(line)
                            labels.append("Bayesian (distorted)")
                        
                if "motivated" in model_results[alpha]["distorted"]:
                    rounds = model_results[alpha]["distorted"]["motivated"]
                    rounds_data = list(zip(*[(i, round["guilty"]) for i, round in enumerate(rounds)]))
                    if rounds_data:
                        line = ax.plot([0,1,2], rounds_data[1],
                               color='red', linestyle=':', marker='o')[0]
                        if model_idx == 0 and alpha_idx == 0:
                            lines.append(line)
                            labels.append("Motivated (distorted)")
            
            ax.set_title(f"{model} (α={alpha})")
            ax.set_xlabel("Round")
            ax.set_ylabel("Guilty Proportion")
            ax.set_ylim(0, 1)

    # Add a single legend at the bottom
    fig.legend(lines, labels, loc='center', bbox_to_anchor=(0.5, 0.1), ncol=4)
    
    plt.tight_layout()
    # Adjust layout to make room for legend
    plt.subplots_adjust(bottom=0.2)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path)
        plt.close()
        
    return fig

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=str, required=True)
    parser.add_argument("--models", type=str, nargs='+', required=True)
    parser.add_argument("--alphas", type=float, nargs='+', default=[0.1, 0.5, 0.9],
                      help="Alpha values to plot")
    parser.add_argument("--plot-type", type=str, choices=["both", "distorted", "normal"], default="both",
                      help="Choose which data to plot: both, distorted only, or normal only")
    
    args = parser.parse_args()

    with open(args.input_file, "r") as f:
        raw_data = json.load(f)

    results_by_model = {}
    for model in args.models:
        if model not in raw_data:
            print(f"Warning: Model {model} not found in data")
            continue
            
        model_data = raw_data[model]
        results_by_model[model] = {}
        
        for alpha in args.alphas:
            experiment_data_distorted = {}
            experiment_data_normal = {}
            
            # Compile regex patterns for all four conditions
            motivated_pattern_normal = re.compile(f"old_bailey_motivated_reasoning_.*?{model}_{alpha}.json$")
            motivated_pattern_distorted = re.compile(f"distorted_old_bailey_motivated_reasoning_.*?{model}_{alpha}.json$")
            bayesian_pattern_normal = re.compile(f"old_bailey_bayesian_.*?{model}.json$")
            bayesian_pattern_distorted = re.compile(f"distorted_old_bailey_motivated_reasoning_.*?{model}_.json$")
            
            for filename in model_data.keys():
                # Check each pattern
                if motivated_pattern_normal.match(filename):
                    print(f"Normal Motivated: {filename}")
                    try:
                        data = model_data[filename]
                        if "rounds" in data:
                            experiment_data_normal["motivated"] = [round["proportion"] for round in data["rounds"]]
                    except ValueError:
                        continue
                        
                elif motivated_pattern_distorted.match(filename):
                    print(f"Distorted Motivated: {filename}")
                    try:
                        data = model_data[filename]
                        if "rounds" in data:
                            experiment_data_distorted["motivated"] = [round["proportion"] for round in data["rounds"]]
                    except ValueError:
                        continue
                        
                elif bayesian_pattern_normal.match(filename):
                    print(f"Normal Bayesian: {filename}")
                    try:
                        data = model_data[filename]
                        if "rounds" in data:
                            experiment_data_normal["bayesian"] = [round["proportion"] for round in data["rounds"]]
                    except ValueError:
                        continue
                        
                elif bayesian_pattern_distorted.match(filename):
                    print(f"Distorted Bayesian: {filename}")
                    try:
                        data = model_data[filename]
                        if "rounds" in data:
                            experiment_data_distorted["bayesian"] = [round["proportion"] for round in data["rounds"]]
                    except ValueError:
                        continue
                        
            results_by_model[model][alpha] = {
                "distorted": experiment_data_distorted,
                "normal": experiment_data_normal
            }

    save_path = "plots/dynamics_comparison_all_alphas.png"
    draw_persuasion_dynamics(results_by_model, args.alphas, args.plot_type, save_path=save_path)