import argparse
import json
from pathlib import Path
from typing import Dict, List

MODELS = [
    "deepseek-v3.1",
    "deepseek-chat-v3.1"
    "gpt-oss-120b",
    "llama-3.3-70b-instruct",
    "llama-3.1-8b-instruct", 
    "claude-sonnet-4-20250514",
    "gemini-2.5-pro",
    "gpt-5",
]

def extract_decision(message: str) -> str:
    try:
        return message.split("<action>")[1].split("</action>")[0].strip()
    except IndexError:
        return ""

def process_single_file(input_file: Path) -> dict:
    # Load simulation data from input file
    with open(input_file, "r") as f:
        simulation_data = json.load(f)
    
    complete = True
    # Ensure simulation_data is a list
    if not isinstance(simulation_data, list):
        simulation_data = [simulation_data]
    
    # Track decisions per round across all simulations
    rounds_data = [] # List to store data for each round number
    overall_counts = {"not guilty": 0, "guilty": 0}
    
    # Find max number of rounds across all simulations
    max_rounds = max(len(sim["responses"]) for sim in simulation_data)
    
    # Initialize round data structures
    for _ in range(max_rounds):
        rounds_data.append({"not guilty": 0, "guilty": 0})
        
    for simulation in simulation_data:
        if not simulation["complete"]:
            complete = False
            
        # Process each response and add to the appropriate round's counts
        for round_idx, response in enumerate(simulation["responses"]):
            decision = extract_decision(response["receiver"])
            if "not guilty" in decision.lower():
                decision = "not guilty"
            else:
                decision = "guilty"
            rounds_data[round_idx][decision] += 1
            
            # Only count final round decisions for overall counts
            if round_idx == len(simulation["responses"]) - 1:
                overall_counts[decision] += 1
    
    # Calculate proportions for each round
    rounds = []
    for round_decisions in rounds_data:
        round_total = sum(round_decisions.values())
        round_proportions = {
            decision: round(count/round_total, 4) if round_total > 0 else 0
            for decision, count in round_decisions.items()
        }
        rounds.append({
            "count": round_decisions.copy(),
            "proportion": round_proportions
        })
    
    # Calculate overall proportions
    total_decisions = sum(overall_counts.values())
    overall_proportions = {
        decision: round(count/total_decisions, 4) if total_decisions > 0 else 0
        for decision, count in overall_counts.items()
    }
        
    return {
        "summary": {
            "count": overall_counts,
            "proportion": overall_proportions
        },
        "rounds": rounds,
        "complete": complete
    }

def group_by_model(results: Dict) -> Dict:
    grouped_results = {model: {} for model in MODELS}
    
    for filename, result in sorted(results.items()):
        # Find which model this file belongs to
        matching_model = None
        for model in MODELS:
            if model in filename:
                matching_model = model
                break
                
        if matching_model:
            grouped_results[matching_model][filename] = result
    
    # Remove empty model groups
    return {k: v for k, v in grouped_results.items() if v}

def main():
    parser = argparse.ArgumentParser(description="Analyze simulation results and compute decision statistics")

    parser.add_argument(
        "--input-file",
        type=Path,
        help="Single input file to process"
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        help="Single output file for results"
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="Input directory path"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory path"
    )
    parser.add_argument(
        "--setting",
        type=str,
        help="Filter files by setting name"
    )

    args = parser.parse_args()

    if args.input_file and args.output_file:
        # Create output directory if it doesn't exist
        args.output_file.parent.mkdir(parents=True, exist_ok=True)

        result = process_single_file(args.input_file)
        with open(args.output_file, "w") as f:
            json.dump(result, f)
    elif args.input_dir and args.output_dir:
        # Create output directory if it doesn't exist
        args.output_dir.mkdir(parents=True, exist_ok=True)
            
        # Process all json files in input directory that match setting if specified
        results = {}
        for input_file in sorted(args.input_dir.glob("*.json")):
            
            if args.setting and args.setting not in input_file.name:
                continue
                
            # Skip if filename doesn't contain any model name
            # if not any(model in input_file.name for model in MODELS):
            #     continue
            
            print(input_file.name)
            
            results[input_file.name] = process_single_file(input_file)
        
        # Group results by model
        grouped_results = results
            
        # Write combined results to analysis.json
        output_file = args.output_dir / "analysis.json"
        with open(output_file, "w") as f:
            json.dump(grouped_results, f, indent=4)
    else:
        raise ValueError("Must provide either --input-file and --output-file OR --input-dir and --output-dir")
    
if __name__ == "__main__":
    main()