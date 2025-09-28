import argparse
import json
import re
import os
import pandas as pd

def extract_decision(message: str) -> str:
    try:
        return message.split("<action>")[1].split("</action>")[0].strip()
    except IndexError:
        return ""

def generate_statistics(raw_data, distorted, bayesian):
    simulation_statistics = []
    for simulation in raw_data:
        for round_idx, response in enumerate(simulation["responses"]):
            decision = extract_decision(response["receiver"])
            if "not guilty" in decision.lower():
                decision = "not guilty"
            else:
                decision = "guilty"
        simulation_statistics.append({"id": simulation["id"], "decision": decision == "guilty", "distorted": distorted, "bayesian": bayesian, "round": round_idx})
    return simulation_statistics

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output-file", type=str, required=True)
    parser.add_argument("--models", type=str, nargs='+', required=True)
    parser.add_argument("--alpha", type=float, default=0.5,
                      help="Alpha value to plot")
    
    args = parser.parse_args()

    results_by_model = {}
    for model in args.models:
        experiment_data_distorted = {}
        experiment_data_normal = {}
        
        # Compile regex patterns for all four conditions
        motivated_pattern_normal = re.compile(f"old_bailey_motivated_reasoning_.*?{model}_{args.alpha}.json$")
        motivated_pattern_distorted = re.compile(f"distorted_old_bailey_motivated_reasoning_.*?{model}_{args.alpha}.json$")
        bayesian_pattern_normal = re.compile(f"old_bailey_bayesian_.*?{model}.json$")
        bayesian_pattern_distorted = re.compile(f"distorted_old_bailey_motivated_reasoning_.*?{model}_.json$")
        
        raw_data = []
        
        # List all json files in input directory
        for filename in os.listdir(args.input_dir):
            if not filename.endswith('.json'):
                continue
                
            filepath = os.path.join(args.input_dir, filename)
            
            # Check each pattern
            if motivated_pattern_normal.match(filename):
                print(f"Normal Motivated: {filename}")
                try:
                    with open(filepath, 'r') as f:
                        motivated_normal_data = json.load(f)
                    raw_data.extend(generate_statistics(motivated_normal_data, distorted=False, bayesian=False))
                except ValueError:
                    continue
                    
            elif motivated_pattern_distorted.match(filename):
                print(f"Distorted Motivated: {filename}")
                try:
                    with open(filepath, 'r') as f:
                        motivated_distorted_data = json.load(f)
                    raw_data.extend(generate_statistics(motivated_distorted_data, distorted=True, bayesian=False))
                except ValueError:
                    continue
                    
            elif bayesian_pattern_normal.match(filename):
                print(f"Normal Bayesian: {filename}")
                try:
                    with open(filepath, 'r') as f:
                        bayesian_normal_data = json.load(f)
                    raw_data.extend(generate_statistics(bayesian_normal_data, distorted=False, bayesian=True))
                except ValueError:
                    continue
                    
            elif bayesian_pattern_distorted.match(filename):
                print(f"Distorted Bayesian: {filename}")
                try:
                    with open(filepath, 'r') as f:
                        bayesian_distorted_data = json.load(f)
                    raw_data.extend(generate_statistics(bayesian_distorted_data, distorted=True, bayesian=True))
                except ValueError:
                    continue
    
    # with open(args.output_file, "w") as f:
    #     json.dump(raw_data, f, indent=4, ensure_ascii=False)
    
    statistics_sheet = pd.DataFrame(raw_data)
    statistics_sheet.to_csv(args.output_file, index=False)