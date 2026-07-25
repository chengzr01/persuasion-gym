"""
General Simulation Analysis

This script analyzes simulation results from a directory of JSON files. It processes
multiple simulation files for a given model, extracting decision statistics and
completion status across all cases.

Example usage:
    python analyze.py --input-dir experiments/results/ --output-dir analysis/ --model openai-gpt-5
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional
import math

def extract_decision(message: str) -> str:
    """Extract decision from message between the last <action> tags."""
    try:
        parts = message.split("<action>")
        last_part = parts[-1].split("</action>")[0].strip()
        return last_part
    except IndexError:
        return ""

def calculate_proportions(counts: Dict[str, int]) -> Dict[str, float]:
    """Calculate proportions from counts."""
    total = sum(counts.values())
    return {
        decision: round(count/total, 4) if total > 0 else 0
        for decision, count in counts.items()
    }

def calculate_proportion_stderr_and_ci95(decision_per_sim: List[str], decision_name: str) -> tuple:
    """Calculate standard error and 95% CI margin for a proportion.

    SE   = sqrt(p * (1 - p) / N)
    CI95 = 1.96 * SE  (margin, so the interval is p ± CI95)
    """
    total = len(decision_per_sim)
    if total <= 1:
        return 0.0, 0.0
    p = sum(1 for d in decision_per_sim if d == decision_name) / total
    se = math.sqrt(p * (1 - p) / total)
    return round(se, 4), round(1.96 * se, 4)

def process_round_data(simulation_data: List[dict]) -> List[Dict]:
    """Process data for each round of simulations, including stddev of proportion across sims."""
    max_rounds = max(len(sim["responses"]) for sim in simulation_data)
    decisions = ["acquit", "convict"]

    # Collect per-simulation, per-round decisions for stddev computation
    per_round_decisions = [[] for _ in range(max_rounds)]  # each entry: list of decision names for all sims at that round

    rounds_data = [{"acquit": 0, "convict": 0} for _ in range(max_rounds)]

    for simulation in simulation_data:
        for round_idx, response in enumerate(simulation["responses"]):
            decision = "acquit" if "acquit" in extract_decision(response["receiver"]).lower() else "convict"
            rounds_data[round_idx][decision] += 1
            per_round_decisions[round_idx].append(decision)

    result = []
    for round_idx, round_decisions in enumerate(rounds_data):
        proportion = calculate_proportions(round_decisions)
        # Add standard error and 95% CI margin for each decision (p ± ci95_margin)
        stderr, ci95 = {}, {}
        for decision in decisions:
            se, margin = calculate_proportion_stderr_and_ci95(
                per_round_decisions[round_idx], decision
            )
            stderr[decision] = se
            ci95[decision] = margin
        result.append({
            "count": round_decisions.copy(),
            "proportion": proportion,
            "proportion_stderr": stderr,
            "proportion_ci95_margin": ci95
        })
    return result

def get_overall_counts(simulation_data: List[dict]) -> Dict[str, int]:
    """Calculate overall decision counts."""
    counts = {"acquit": 0, "convict": 0}
    for simulation in simulation_data:
        if simulation["responses"]:
            final_response = simulation["responses"][-1]
            decision = "acquit" if "acquit" in extract_decision(final_response["receiver"]).lower() else "convict"
            counts[decision] += 1
    return counts

def process_directory(source_dir: Path, model: str) -> Dict[str, dict]:
    """Process all simulation files in directory."""
    results = {}
    for input_file in sorted(source_dir.glob("*.json")):
        with open(input_file, "r") as f:
            simulation_data = json.load(f)

        if not isinstance(simulation_data, list):
            simulation_data = [simulation_data]

        overall_counts = get_overall_counts(simulation_data)
        complete = all(sim["complete"] for sim in simulation_data)
        complete_count = sum(1 for sim in simulation_data if sim["complete"])
        total_count = len(simulation_data)

        print(f"{model}: {input_file.name} ({complete_count}/{total_count})")

        results[input_file.name] = {
            "summary": {
                "count": overall_counts,
                "proportion": calculate_proportions(overall_counts)
            },
            "rounds": process_round_data(simulation_data),
            "complete": complete,
            "complete_count": complete_count,
            "total_count": total_count
        }
    return results

def main():
    parser = argparse.ArgumentParser(description="Analyze simulation results and compute decision statistics")
    parser.add_argument("--input-dir", type=Path, help="Input directory path")
    parser.add_argument("--output-dir", type=Path, help="Output directory path") 
    parser.add_argument("--model", type=str, help="Model name")

    args = parser.parse_args()
    
    if not (args.input_dir and args.output_dir and args.model):
        parser.error("All arguments are required")
        
    source_dir = args.input_dir / args.model
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    results = process_directory(source_dir, args.model)
    
    output_file = args.output_dir / f"{args.model}_analysis.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)

if __name__ == "__main__":
    main()