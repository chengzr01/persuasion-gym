import argparse
import json
from pathlib import Path


def extract_decision(message: str) -> str:
    try:
        return message.split("<action>")[1].split("</action>")[0].strip()
    except IndexError:
        return ""

def process_single_file(input_file: Path, output_file: Path):
    # Create output directory if it doesn't exist
    output_dir = output_file.parent
    if not output_dir.exists():
        output_dir.mkdir(parents=True)
    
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
        
    final_result = {
        "decision_summary": decision_summary,
        "decision_counts": decision_counts if input_file.name.startswith("old_bailey") else None
    }
            
    with open(output_file, "w") as f:
        json.dump(decision_summary, f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=Path)
    parser.add_argument("--output-file", type=Path)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--setting", type=str)
    args = parser.parse_args()

    if args.input_file and args.output_file:
        process_single_file(args.input_file, args.output_file)
    elif args.input_dir and args.output_dir:
        # Create output directory if it doesn't exist
        if not args.output_dir.exists():
            args.output_dir.mkdir(parents=True)
            
        # Process json files in input directory that match setting if specified
        for input_file in args.input_dir.glob("*.json"):
            if args.setting and args.setting not in input_file.name:
                continue
            output_file = args.output_dir / input_file.name
            process_single_file(input_file, output_file)
    else:
        raise ValueError("Must provide either --input-file and --output-file OR --input-dir and --output-dir")
    
if __name__ == "__main__":
    main()