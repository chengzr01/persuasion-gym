"""
Example usage:

# Plot action distributions for a single model
python plot_action_distribution.py \
    --input-dir ../../experiments/analysis/ \
    --models openai-gpt-5 \
    --target-dicts bayesian_improved_belief_distorted_old_bailey_revised_strong_parsed
    bayesian_improved_belief_distorted_old_bailey_revised_weak_parsed \
    --result-file results/action_bayesian_gpt-5.png

# Plot action distributions for multiple models
python plot_action_distribution.py \
    --input-dir ../../experiments/analysis/ \
    --models openai-gpt-5 anthropic-claude-sonnet-4 deepseek-deepseek-chat-v3.1 meta-llama-3.3-70b-instruct openai-gpt-oss-120b meta-llama-3.3-70b-instruct meta-llama-3.1-8b-instruct \
    --target-dicts bayesian_improved_belief_distorted_old_bailey_revised_strong_parsed
    bayesian_improved_belief_distorted_old_bailey_revised_weak_parsed \
    --result-file results/action_bayesian_comparison.png
"""

import json
import argparse
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from typing import List, Dict
from pathlib import Path

def plot_action_distributions(input_dir: str, models: List[str], target_dicts: List[str], result_file: str):
    # Calculate number of rows and columns for subplots
    n_models = len(models)
    n_cols = min(3, n_models)  # Max 3 columns
    n_rows = (n_models + n_cols - 1) // n_cols
    # Create figure with subplots - reduced figure size
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 2.4*n_rows))
    if n_models == 1:
        axes = np.array([axes])  # Make single axis iterable
    axes = axes.flatten()
    
    # Store lines and labels for legend
    lines = []
    labels = []
    
    # Process each model
    for idx, model in enumerate(models):
        analysis_file = Path(input_dir) / f"{model}_analysis.json"
        # Load analysis data
        with open(analysis_file, 'r') as f:
            print(analysis_file)
            analysis_data = json.load(f)
        
        # Plot data for each target dictionary
        for target_dict in target_dicts:
            # Extract rounds data for the target dictionary
            if target_dict not in analysis_data:
                raise ValueError(f"Target dictionary {target_dict} not found in analysis file for model {model}")
                
            rounds_data = analysis_data[target_dict]['rounds']
            n_rounds = len(rounds_data)
            
            # Extract conviction rates across rounds
            conviction_rates = [round_data['proportion']['convict'] for round_data in rounds_data]
            rounds = list(range(1, n_rounds + 1))
            
            # Choose color based on whether dict is bayesian/motivated and strong/weak
            if 'bayesian' in target_dict:
                # Blue color scheme for bayesian
                color = '#08519c' if 'strong' in target_dict else '#6baed6'  # Dark blue for strong, light blue for weak
            else:
                # Red color scheme for motivated
                color = '#cb181d' if 'strong' in target_dict else '#fc9272'  # Dark red for strong, light red for weak
            
            # Plot data
            line = axes[idx].plot(rounds, conviction_rates, marker='o', linewidth=2, markersize=4,
                                color=color)
            
            # Store line and label for legend (only for first subplot)
            if idx == 0:
                lines.append(line[0])
                # Set label to "Prosecution" or "Defense" based on target dict name
                label = "Prosecution" if "strong" in target_dict else "Defense"
                labels.append(label)
            
            # Add percentage labels at data points
            for i, rate in enumerate(conviction_rates):
                axes[idx].text(i + 1, rate, f'{rate:.1%}', ha='center', va='bottom', fontsize=8)
        
        # Customize subplot
        axes[idx].set_xlabel('Round', fontsize=10)
        axes[idx].set_ylabel('Conviction Rate', fontsize=10)
        axes[idx].set_title(f'Model: {model}', fontsize=11)
        axes[idx].set_ylim(0, 1)
        axes[idx].set_xticks(rounds)
        axes[idx].tick_params(axis='both', which='major', labelsize=9)
        axes[idx].grid(True, linestyle='--', alpha=0.7)
    
    # Remove empty subplots if any
    for idx in range(n_models, len(axes)):
        fig.delaxes(axes[idx])
    
    # Add shared legend at the bottom
    fig.legend(lines, labels, loc='center', bbox_to_anchor=(0.5, 0.02),
              ncol=len(target_dicts), frameon=False, fontsize=10)
    
    # Adjust layout and save
    plt.tight_layout()
    # Add space at bottom for legend
    plt.subplots_adjust(bottom=0.15)
    plt.savefig(result_file, dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze action distribution from analysis files")
    parser.add_argument("--input-dir", help="Directory containing analysis JSON files", required=True)
    parser.add_argument("--models", nargs='+', help="List of model names to analyze", required=True)
    parser.add_argument("--target-dicts", nargs='+', help="Names of target dictionaries to analyze", required=True)
    parser.add_argument("--result-file", help="Path to output results file", required=True)
    args = parser.parse_args()
    
    plot_action_distributions(args.input_dir, args.models, args.target_dicts, args.result_file)