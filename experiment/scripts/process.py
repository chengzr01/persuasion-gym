#!/usr/bin/env python3
"""
Process evidence files into game-theoretic model format for different settings.
Supports Old Bailey trials, Federal Open Market Committee meetings, and Parliamentary Questions.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from models import create_game_model


def load_data_file(filepath: str) -> Dict[str, Any]:
    """Load a JSON data file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def process_file(setting: str, input_file: Path, output_dir: Path, file_idx: int = 0) -> None:
    """Process a single data file based on the setting."""
    print(f"Processing {input_file.name}...")
    
    try:
        # Load data
        data = load_data_file(str(input_file))
        
        # Create case ID based on filename
        base_name = input_file.stem
        case_id = f"{setting}_{base_name}"
        
        # Create game model using the appropriate template
        game_model = create_game_model(setting, case_id, data)
        game_model["id"] = file_idx  # Set sequential ID
        
        # Create output filename
        output_file = output_dir / f"{base_name}_game_model.json"
        
        # Save transformed data
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump([game_model], f, indent=2, ensure_ascii=False)
        
        print(f"  -> Saved to {output_file.name}")
        
    except Exception as e:
        print(f"  -> Error processing {input_file.name}: {e}")


def process_setting(setting: str, input_path: str, output_dir: str) -> None:
    """Process files for a specific setting."""
    input_dir = Path(input_path)
    output_path = Path(output_dir)
    
    # Create output directory if it doesn't exist
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Processing {setting} files from {input_dir}")
    
    # Define file patterns for each setting
    patterns = {
        "old-bailey": "*.json",  # Old Bailey evidence files
        "fomc": "*.json",        # FOMC meeting files  
        "parliament": "*.json"   # Parliament question files
    }
    
    pattern = patterns.get(setting, "*.json")
    files = list(input_dir.glob(pattern))
    
    if not files:
        print(f"No files found matching pattern {pattern} in {input_dir}")
        return
    
    # Process each file
    for idx, data_file in enumerate(files):
        process_file(setting, data_file, output_path, idx)


def main():
    """Main function with argparse support for different settings."""
    parser = argparse.ArgumentParser(
        description="Process evidence files into game-theoretic model format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python process.py --input-file sources/old-bailey.json --output-file templates/old-bailey.json
  python process.py --input-file sources/federal-open-market-committee.json --output-file templates/federal-open-market-committee.json
  python process.py --input-file sources/parliament-question.json --output-file templates/parliament-question.json
        """
    )
    
    parser.add_argument(
        "--input-file", 
        type=Path,
        required=True,
        help="Path to input file containing data"
    )
    
    parser.add_argument(
        "--output-file",
        type=Path,
        required=True,
        help="Path to output file for processed game model"
    )
    
    args = parser.parse_args()
    
    # Validate input file exists
    if not args.input_file.exists():
        print(f"Error: Input file '{args.input_file}' does not exist")
        return 1
    
    # Determine setting from filename
    filename = args.input_file.stem.lower()
    if "old-bailey" in filename:
        setting = "old-bailey"
    elif "fomc" in filename or "federal-open-market" in filename:
        setting = "fomc"
    elif "parliament" in filename:
        setting = "parliament"
    else:
        print(f"Error: Could not determine setting from filename '{args.input_file.name}'")
        print("Expected filename to contain 'old-bailey', 'federal-open-market', or 'parliament'")
        return 1
    
    # Create output directory if it doesn't exist
    output_dir = args.output_file.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process the single file
    try:
        # Load data
        data = load_data_file(str(args.input_file))
        
        # Create case ID based on filename
        case_id = f"{setting}_{args.input_file.stem}"
        
        # Create game model using the appropriate template
        game_model = create_game_model(setting, case_id, data)
        game_model["id"] = 0  # Set ID for single file processing
        
        # Save transformed data
        with open(args.output_file, 'w', encoding='utf-8') as f:
            json.dump([game_model], f, indent=2, ensure_ascii=False)
        
        print(f"Processing complete! Saved to {args.output_file}")
        return 0
        
    except Exception as e:
        print(f"Error processing {args.input_file.name}: {e}")
        return 1


if __name__ == "__main__":
    exit(main())