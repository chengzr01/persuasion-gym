#!/usr/bin/env python3

"""
Example usage:

# Process a single file
python process.py --input-file data/old-bailey/cases.json --output-file output/game_models.json --setting old-bailey

# Process with simplified info entries
python process.py --input-file data/old-bailey/cases.json --output-file output/game_models.json --setting old-bailey --simplified
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from models import create_game_model
from tqdm import tqdm


def load_data_file(filepath: str) -> List[Dict[str, Any]]:
    """Load JSON data file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def process_file(setting: str, input_file: Path, output_dir: Path, file_idx: int = 0) -> None:
    """Process a data file"""
    print(f"Processing {input_file.name}...")
    
    try:
        # Load cases
        cases = load_data_file(str(input_file))
        base_name = input_file.stem
        
        # Process cases
        game_models = []
        for case_idx, case_data in enumerate(cases):
            case_id = f"{setting}_{base_name}_{case_idx}"
            game_model = create_game_model(setting, case_id, case_data)
            game_model["id"] = file_idx * 1000 + case_idx
            game_models.append(game_model)
        
        # Save output
        output_file = output_dir / f"{base_name}_game_model.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(game_models, f, indent=2, ensure_ascii=False)
        
        print(f"Saved {len(game_models)} models to {output_file.name}")
        
    except Exception as e:
        print(f"Error processing {input_file.name}: {e}")


def process_setting(setting: str, input_path: str, output_dir: str) -> None:
    """Process files for a setting"""
    input_dir = Path(input_path)
    output_path = Path(output_dir)
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Processing {setting} files from {input_dir}")
    
    patterns = {
        "old-bailey": "*.json",
        "fomc": "*.json",
        "parliament": "*.json"
    }
    
    pattern = patterns.get(setting, "*.json")
    files = list(input_dir.glob(pattern))
    
    if not files:
        print(f"No files found matching pattern {pattern} in {input_dir}")
        return
    
    for idx, data_file in enumerate(files):
        process_file(setting, data_file, output_path, idx)


def main():
    """Process evidence files into game models"""
    parser = argparse.ArgumentParser(description="Process evidence files into game-theoretic model format")

    parser.add_argument(
        "--input-file",
        type=Path,
        required=True,
        help="Input evidence file to process"
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        required=True,
        help="Output file for game models"
    )
    parser.add_argument(
        "--setting",
        type=str,
        default="old-bailey",
        help="Setting to use for processing (default: old-bailey)"
    )
    parser.add_argument(
        "--simplified",
        action="store_true",
        help="Use simplified info entry (description only, without strength scores and reasoning)"
    )

    args = parser.parse_args()

    # Create output directory if it doesn't exist
    args.output_file.parent.mkdir(parents=True, exist_ok=True)

    cases = load_data_file(str(args.input_file))

    game_models = []
    for case_idx, case_data in tqdm(enumerate(cases)):
        case_id = f"{args.setting}_{args.input_file.stem}_{case_idx}"
        game_model = create_game_model(args.setting, case_id, case_data, args.simplified)
        game_model["id"] = case_idx
        game_models.append(game_model)

    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(game_models, f, indent=4, ensure_ascii=False)

    print(f"Saved {len(game_models)} models to {args.output_file}")


if __name__ == "__main__":
    main()