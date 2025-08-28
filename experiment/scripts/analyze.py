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
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    output_dir = args.output_file.parent
    if not output_dir.exists():
        output_dir.mkdir(parents=True)
    
    # Load simulation data from input file
    with open(args.input_file, "r") as f:
        simulation_data = json.load(f)
    
    # Ensure simulation_data is a list
    if not isinstance(simulation_data, list):
        simulation_data = [simulation_data]
    
    decision_counts = {}
    for simulation in simulation_data:
        for response in simulation["responses"]:
            decision = extract_decision(response["receiver"])
            if decision not in decision_counts:
                decision_counts[decision] = 0
            decision_counts[decision] += 1
            
    with open(args.output_file, "w") as f:
        json.dump(decision_counts, f)
    
if __name__ == "__main__":
    main()