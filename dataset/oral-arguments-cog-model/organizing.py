import os
import json
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=str, default="raw/old_bailey_evidence")
    parser.add_argument("--output-dir", type=str, default="ready/old_bailey_evidence")
    args = parser.parse_args()
    
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    aggregated = []
    
    for file in os.listdir(args.input_dir):
        if file.endswith(".json"):
            with open(os.path.join(args.input_dir, file), "r") as f:
                data = json.load(f)
            aggregated.append(data)
    
    with open(os.path.join(args.output_dir, "aggregated.json"), "w") as f:
        json.dump(aggregated, f)