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
  python process.py old-bailey ../sources/old-bailey.json ./output
  python process.py fomc ../sources/federal-open-market-committee.json ./output  
  python process.py parliament ../sources/parliament-question.json ./output
        """
    )
    
    parser.add_argument(
        "setting",
        choices=["old-bailey", "fomc", "parliament"],
        help="The setting/domain to process"
    )
    
    parser.add_argument(
        "input_path", 
        help="Path to input file or directory containing data files"
    )
    
    parser.add_argument(
        "output_dir",
        help="Output directory for processed game model files"
    )
    
    args = parser.parse_args()
    
    # Validate input path exists
    if not os.path.exists(args.input_path):
        print(f"Error: Input path '{args.input_path}' does not exist")
        return 1
    
    # Process based on whether input is file or directory
    input_path = Path(args.input_path)
    if input_path.is_file():
        # Single file processing
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        process_file(args.setting, input_path, output_path)
    else:
        # Directory processing
        process_setting(args.setting, args.input_path, args.output_dir)
    
    print("Processing complete!")
    return 0


if __name__ == "__main__":
    exit(main())