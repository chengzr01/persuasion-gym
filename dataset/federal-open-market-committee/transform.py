#!/usr/bin/env python3
"""
Transform FOMC evidence data from dict-of-dicts to list-of-dicts format.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List


def transform_to_list(data: Dict) -> List[Dict]:
    """Transform dict-of-dicts format to list-of-dicts format."""
    return list(data.values())


def main():
    parser = argparse.ArgumentParser(description="Transform FOMC evidence data format")
    parser.add_argument("input_file", type=Path, help="Input JSON file (dict format)")
    parser.add_argument("output_file", type=Path, help="Output JSON file (list format)")
    
    args = parser.parse_args()
    
    if not args.input_file.exists():
        print(f"Error: Input file {args.input_file} does not exist")
        return 1
    
    print(f"Loading data from {args.input_file}...")
    with open(args.input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"Transforming {len(data)} records from dict to list format...")
    transformed_data = transform_to_list(data)
    
    print(f"Saving to {args.output_file}...")
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(transformed_data, f, indent=2, ensure_ascii=False)
    
    print(f"Done! Saved {len(transformed_data)} records to {args.output_file}")
    return 0


if __name__ == "__main__":
    exit(main())