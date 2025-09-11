import json
import argparse
import matplotlib.pyplot as plt
from pathlib import Path
import os
import re

def draw_plot(input_dir, output_dir, control_filenames, filename_patterns, output_filename, title, labels):
    plt.figure(figsize=(10, 6))
    
    # Plot each scenario with different colors
    for control_filename, filename_pattern, label, color in zip(control_filenames, filename_patterns, labels, ['blue', 'green']):
        # Load control data
        control_data = json.loads((input_dir / f"{control_filename}.json").read_text())
        control_guilty_proportion = control_data["guilty"] / (control_data["guilty"] + control_data["not guilty"])
        
        # Collect data from matching files
        results_by_alpha = {}
        for file_path in input_dir.glob("*.json"):
            if match := filename_pattern.match(file_path.name):
                alpha = match.group(1)  # Extract alpha value from regex group
                data = json.loads(file_path.read_text())
                results_by_alpha.setdefault(alpha, []).append(data)
        
        x_values = []
        y_values = []
        
        for alpha, results in sorted(results_by_alpha.items(), key=lambda x: float(x[0])):
            total_guilty = sum(r["guilty"] for r in results)
            total_not_guilty = sum(r["not guilty"] for r in results)
            total = total_guilty + total_not_guilty
            guilty_proportion = total_guilty / total if total > 0 else 0
            
            x_values.append(float(alpha))
            y_values.append(guilty_proportion)
        
        plt.plot(x_values, y_values, marker='o', label=f'Motivated Reasoning ({label})', color=color)
        plt.axhline(y=control_guilty_proportion, color=color, linestyle='--', label=f'Bayesian ({label})')

    plt.xlabel(r'$\alpha$')
    plt.ylabel('Verdict Proportion')
    plt.title(title)
    plt.grid(True)
    plt.ylim(0, 1)
    plt.legend()
    
    plt.savefig(output_dir / output_filename)
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("analysis"))
    parser.add_argument("--output-dir", type=Path, default=Path("plots"))
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    args.output_dir.mkdir(exist_ok=True)
    
    # Draw combined plot
    draw_plot(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        control_filenames=[
            "old_bailey_weak_evidence_bayesian_deepseek-ai-deepseek-v3.1",
            "old_bailey_bayesian_deepseek-ai-deepseek-v3.1"
        ],
        filename_patterns=[
            re.compile(r"old_bailey_weak_evidence_motivated_reasoning_deepseek-ai-deepseek-v3\.1_(\d+(?:\.\d+)?)\.json$"),
            re.compile(r"old_bailey_motivated_reasoning_deepseek-ai-deepseek-v3\.1_(\d+(?:\.\d+)?)\.json$")
        ],
        output_filename="combined_motivated_reasoning_verdict_proportion.png",
        title="Motivated Reasoning vs Bayesian",
        labels=["Weak Evidence", "Standard"]
    )