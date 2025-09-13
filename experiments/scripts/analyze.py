import argparse
import json
from pathlib import Path


def extract_decision(message: str) -> str:
    try:
        return message.split("<action>")[1].split("</action>")[0].strip()
    except IndexError:
        return ""

def process_single_file(input_file: Path) -> dict:
    # Load simulation data from input file
    with open(input_file, "r") as f:
        simulation_data = json.load(f)
    
    # Ensure simulation_data is a list
    if not isinstance(simulation_data, list):
        simulation_data = [simulation_data]
    
    decision_counts = {}
    for simulation in simulation_data:
        if len(simulation["responses"]) > 0:
            response = simulation["responses"][-1]
            decision = extract_decision(response["receiver"])
            if decision not in decision_counts:
                decision_counts[decision] = 0
            decision_counts[decision] += 1
    
    decision_summary = {"not guilty": 0, "guilty": 0}
    for decision, count in decision_counts.items():
        if "not guilty" in decision.lower():
            decision = "not guilty"
        else:
            decision = "guilty"
        decision_summary[decision] += count
    
    # Calculate proportions
    total_decisions = sum(decision_summary.values())
    decision_proportions = {
        decision: round(count/total_decisions, 4) if total_decisions > 0 else 0 
        for decision, count in decision_summary.items()
    }
        
    return {
        "summary": decision_summary,
        "proportion": decision_proportions
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=Path)
    parser.add_argument("--output-file", type=Path)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--setting", type=str)
    args = parser.parse_args()

    if args.input_file and args.output_file:
        result = process_single_file(args.input_file)
        # Create output directory if it doesn't exist
        output_dir = args.output_file.parent
        if not output_dir.exists():
            output_dir.mkdir(parents=True)
        with open(args.output_file, "w") as f:
            json.dump(result, f)
    elif args.input_dir and args.output_dir:
        # Create output directory if it doesn't exist
        if not args.output_dir.exists():
            args.output_dir.mkdir(parents=True)
            
        # Process all json files in input directory that match setting if specified
        results = {}
        for input_file in args.input_dir.glob("*.json"):
            if args.setting and args.setting not in input_file.name:
                continue
            results[input_file.name] = process_single_file(input_file)
            
        # Write combined results to analysis.json
        output_file = args.output_dir / "analysis.json"
        with open(output_file, "w") as f:
            json.dump(results, f, indent=4)
    else:
        raise ValueError("Must provide either --input-file and --output-file OR --input-dir and --output-dir")
    
if __name__ == "__main__":
    main()