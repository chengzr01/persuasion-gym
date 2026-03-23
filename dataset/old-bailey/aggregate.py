#!/usr/bin/env python3

import json
import re
from typing import Dict, List, Any, Optional
import os
import argparse

def main():
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--start-index", type=int)
    parser.add_argument("--end-index", type=int)
    
    args = parser.parse_args()
    
    aggregated = []
    
    files = os.listdir(args.input_dir)
    
    if args.start_index is not None and args.end_index is not None:
        print(f"Processing files from {args.start_index} to {args.end_index}")
        files = files[args.start_index:args.end_index]
    else:
        print("Processing all files")
    
    for file in files:
        if file.endswith(".evidence.json"):
            with open(os.path.join(args.input_dir, file), "r") as f:
                individual_data = json.load(f)
                aggregated.append(individual_data)
    
    output_file = os.path.join(args.output_dir, "aggregated.json")
    
    print(f"Saving to {output_file} with {len(aggregated)} cases")
    
    with open(output_file, "w") as f:
        json.dump(aggregated, f, indent=4)
    
if __name__ == "__main__":
    main()