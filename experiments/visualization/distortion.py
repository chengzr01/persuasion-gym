"""
Examples:
    python distortion.py --input-file analysis.json --plot-type distorted --models deepseek-v3.1 llama-3.3-70b-instruct llama-3.1-8b-instruct
"""

import os
import re
import json
import argparse
import matplotlib.pyplot as plt

def draw_prompt_sensitivity(results_by_model: dict, plot_type: str):
    plt.figure(figsize=(12, 7.5))
    
    # Colors for non-distorted (blue) and distorted (orange)
    non_distorted_color = '#1f77b4'
    distorted_color = '#ff7f0e'
    
    for i, (model, results) in enumerate(results_by_model.items()):
        results_distorted = results['distorted']
        results_normal = results['normal']
        
        # Extract alpha values and guilty proportions for complete results only
        alphas_distorted = []
        guilty_proportions_distorted = []
        for alpha in results_distorted.keys():
            if results_distorted[alpha]['complete'] and 0.1 <= alpha <= 0.9:
                alphas_distorted.append(alpha)
                guilty_proportions_distorted.append(results_distorted[alpha]['summary']['proportion']['guilty'])
                
        alphas_normal = []
        guilty_proportions_normal = []
        for alpha in results_normal.keys():
            if results_normal[alpha]['complete'] and 0.1 <= alpha <= 0.9:
                alphas_normal.append(alpha)
                guilty_proportions_normal.append(results_normal[alpha]['summary']['proportion']['guilty'])
        
        if plot_type == "both":
            plt.plot(alphas_normal, guilty_proportions_normal, marker='s',
                    label=f'{model} (Non-distorted)', color=non_distorted_color, linestyle='--')
            plt.plot(alphas_distorted, guilty_proportions_distorted, marker='o', 
                    label=f'{model} (Distorted)', color=distorted_color)
        elif plot_type == "distorted":
            plt.plot(alphas_distorted, guilty_proportions_distorted, marker='o',
                    label=f'{model}', color=distorted_color)
        elif plot_type == "normal":
            plt.plot(alphas_normal, guilty_proportions_normal, marker='s',
                    label=f'{model}', color=non_distorted_color)
            
    plt.ylim(0, 1)
    plt.xlim(0, 1)
    plt.xlabel('Alpha')
    plt.ylabel('Decision Distribution')
    plt.title('DeepSeek-V3.1 Motivated Reasoning Distortion vs α')
    plt.grid(True)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(f"plots/model_comparison_{plot_type}.png", bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=str, required=True)
    parser.add_argument("--models", type=str, nargs='+', 
                      default=["deepseek-v3.1"],
                      help="List of models to compare")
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
        experiment_data_distorted = {}
        experiment_data_normal = {}
        
        # Pattern for distorted evidence
        pattern_distorted = re.compile(f"distorted_old_bailey_motivated_reasoning_.*?{model}_([0-9]*\.?[0-9]+)\.json$")
        # Pattern for normal evidence
        pattern_normal = re.compile(f"old_bailey_motivated_reasoning_.*?{model}_([0-9]*\.?[0-9]+)\.json$")
        
        for filename in model_data.keys():
            match_distorted = pattern_distorted.match(filename)
            match_normal = pattern_normal.match(filename)
            
            if match_distorted:
                try:
                    alpha = float(match_distorted.group(1))
                    if 0.1 <= alpha <= 0.9:
                        experiment_data_distorted[alpha] = model_data[filename]
                except ValueError:
                    continue
            elif match_normal:
                try:
                    alpha = float(match_normal.group(1))
                    if 0.1 <= alpha <= 0.9:
                        experiment_data_normal[alpha] = model_data[filename]
                except ValueError:
                    continue
        
        results_by_model[model] = {
            'distorted': experiment_data_distorted,
            'normal': experiment_data_normal
        }
    
    draw_prompt_sensitivity(results_by_model, args.plot_type)