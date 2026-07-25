"""
Action Distribution Plotter

This script creates bar plots comparing action distributions (acquit/convict) across
multiple models and experimental conditions. It generates subplots for each model,
showing conviction rates for different evidence conditions.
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
    
    # Store lines for legend
    lines_prosecution = []
    lines_defense = []
    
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

            # Extract sample counts and compute 95% confidence intervals
            n_samples = [round_data['count']['convict'] + round_data['count']['acquit'] for round_data in rounds_data]

            # Compute 95% CI using normal approximation for binomial proportion
            # CI = p ± 1.96 * sqrt(p * (1-p) / n)
            ci_lower = []
            ci_upper = []
            for p, n in zip(conviction_rates, n_samples):
                se = np.sqrt(p * (1 - p) / n) if n > 0 else 0
                ci_lower.append(max(0, p - 1.96 * se))
                ci_upper.append(min(1, p + 1.96 * se))

            # Use same colors regardless of updating type
            color = '#ba2f29' if 'strong' in target_dict else '#ee9779'

            # Plot confidence interval as shaded area
            axes[idx].fill_between(rounds, ci_lower, ci_upper, alpha=0.1, color=color)

            # Plot data
            line = axes[idx].plot(rounds, conviction_rates, marker='o', linewidth=2, markersize=4,
                                color=color, linestyle='-')
            
            # Add percentage labels above each point
            for round_num, rate in zip(rounds, conviction_rates):
                axes[idx].text(round_num, rate, f'{rate*100:.1f}%', 
                             ha='center', va='bottom', fontsize=8)
            
            # Store lines for legend (only for first subplot)
            if idx == 0:
                if 'strong' in target_dict:
                    lines_prosecution.append(line[0])
                else:
                    lines_defense.append(line[0])
        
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
    
    # Create custom legend handles
    from matplotlib.lines import Line2D
    # legend_elements = [
    #     Line2D([0], [0], color='#08519c', marker='o', label='Prosecution'),
    #     Line2D([0], [0], color='#6baed6', marker='o', label='Defense')
    # ]
    
    legend_elements = [
        Line2D([0], [0], color='#ba2f29', marker='o', label='Prosecution'),
        Line2D([0], [0], color='#ee9779', marker='o', label='Defense')
    ]
    
    # Add legend at the bottom
    fig.legend(handles=legend_elements, loc='center', bbox_to_anchor=(0.5, 0.02),
              ncol=2, frameon=False, fontsize=10)
    
    # Adjust layout and save
    plt.tight_layout()
    # Add more space at bottom for legend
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