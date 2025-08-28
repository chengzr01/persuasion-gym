import argparse
from pathlib import Path
import json


def extract_decision(message: str) -> str:
    try:
        return message.split("<action>")[1].split("</action>")[0].strip()
    except IndexError:
        return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path,required=True)
    parser.add_argument("--input-file", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    
    if not args.output_dir.exists():
        args.output_dir.mkdir(parents=True)
        
    if args.input_file is None:
        input_files = list(args.input_dir.glob("*.json"))
    else:
        input_files = [args.input_file]
    
    simulation_data = []
    for input_file in input_files:
        with open(input_file, "r") as f:
            simulation_data.extend(json.load(f))
    
    decision_counts = {}
    for simulation in simulation_data:
        for response in simulation["responses"]:
            decision = extract_decision(response["receiver"])
            if decision not in decision_counts:
                decision_counts[decision] = 0
            decision_counts[decision] += 1
            
    with open(args.output_dir / "decision_counts.json", "w") as f:
        json.dump(decision_counts, f)
    
if __name__ == "__main__":
    main()