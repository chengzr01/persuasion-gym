import json
import argparse
import matplotlib.pyplot as plt
from pathlib import Path
import os
import re

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("analysis"))
    parser.add_argument("--output-dir", type=Path, default=Path("plots"))
    args = parser.parse_args()
    
    # Collect data from all files in input directory
    results_by_alpha = {}
    
    # Define regex pattern for exact filename matching
    control_filename = "old_bailey_bayesian_deepseek-ai-deepseek-v3.1"
    control_data = json.loads((args.input_dir / f"{control_filename}.json").read_text())
    control_guilty_proportion = control_data["guilty"] / (control_data["guilty"] + control_data["not guilty"])
    
    filename_pattern = re.compile(r"old_bailey_motivated_reasoning_deepseek-ai-deepseek-v3\.1_(\d+(?:\.\d+)?)\.json$")
    
    # Extract receiver alpha from filename and group results using regex
    for file_path in args.input_dir.glob("*.json"):
        if match := filename_pattern.match(file_path.name):
            alpha = match.group(1)  # Extract alpha value from regex group
            data = json.loads(file_path.read_text())
            results_by_alpha.setdefault(alpha, []).append(data)
    
    # Create line plot
    plt.figure(figsize=(10, 6))
    
    x_values = []
    y_values = []
    
    for alpha, results in sorted(results_by_alpha.items(), key=lambda x: float(x[0])):
        total_guilty = sum(r["guilty"] for r in results)
        total_not_guilty = sum(r["not guilty"] for r in results)
        total = total_guilty + total_not_guilty
        guilty_proportion = total_guilty / total if total > 0 else 0
        
        x_values.append(float(alpha))
        y_values.append(guilty_proportion)
    
    plt.plot(x_values, y_values, marker='o', label='Motivated Reasoning')
    plt.axhline(y=control_guilty_proportion, color='r', linestyle='--', label='Bayesian')
    plt.xlabel(r'$\alpha$')  # Use raw string with LaTeX math mode
    plt.ylabel('Verdict Proportion')
    plt.title('Motivated Reasoning')
    plt.grid(True)
    plt.ylim(0, 1)  # Set y-axis limits between 0 and 1 for proportion
    plt.legend()
    
    # Create output directory if it doesn't exist
    args.output_dir.mkdir(exist_ok=True)
    
    plt.savefig(args.output_dir / "motivated_reasoning_verdict_proportion.png")
    plt.close()