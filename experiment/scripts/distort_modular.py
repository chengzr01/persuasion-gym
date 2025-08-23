#!/usr/bin/env python3
"""
Simplified modular evidence distortion system focused on weak evidence effects.

Example usage:
    # List available distorters
    python distort_modular.py --list

    # Use predefined weak_coherent distorter on Old Bailey data
    python distort_modular.py weak_coherent old-bailey ./input/trial.json ./output/

    # Custom distorter with arguments
    python distort_modular.py --distorter weak_coherent --distorter-args "model_name=gemini-1.5-pro" \
        old-bailey ./input/trial.json ./output/

    # Process all settings
    python distort_modular.py weak_coherent all ./input/ ./output/
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from distortion_engine import get_engine


def list_available_options():
    """Print available distorters."""
    engine = get_engine()
    
    print("Available Evidence Distorters:")
    from evidence_distorters import EVIDENCE_DISTORTERS
    for name, cls in EVIDENCE_DISTORTERS.items():
        instance = cls() if name != "weak_coherent" else cls(use_llm=False)
        print(f"  {name}: {instance.get_description()}")
    
    print("\nAvailable Predefined Distorters:")
    for name, description in engine.list_distorters():
        print(f"  {name}: {description}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--list",
        action="store_true",
        help="List available distorters"
    )
    
    parser.add_argument(
        "distorter_name",
        nargs="?",
        help="Name of predefined distorter to use or custom distorter type"
    )
    
    parser.add_argument(
        "--distorter",
        help="Custom distorter type"
    )
    
    parser.add_argument(
        "--distorter-args",
        help="Distorter arguments as key=value pairs (comma-separated)"
    )
    
    parser.add_argument(
        "setting",
        nargs="?",
        choices=["old-bailey", "fomc", "parliament", "all"],
        help="Setting type or 'all' for all settings"
    )
    
    parser.add_argument(
        "input_path",
        nargs="?",
        help="Path to input game model file or directory"
    )
    
    parser.add_argument(
        "output_dir",
        nargs="?", 
        help="Output directory for distorted models"
    )
    
    parser.add_argument(
        "--model",
        default="gemini-1.5-pro",
    )
    
    args = parser.parse_args()
    
    # Handle list option
    if args.list:
        list_available_options()
        return 0
    
    # Validate required arguments
    if not args.setting or not args.input_path or not args.output_dir:
        parser.error("setting, input_path, and output_dir are required unless using --list")
    
    # Parse arguments for distorters
    def parse_kwargs(args_str: str) -> Dict[str, Any]:
        if not args_str:
            return {}
        
        kwargs = {}
        for pair in args_str.split(','):
            key, value = pair.strip().split('=', 1)
            
            # Try to parse as different types
            try:
                if '.' in value:
                    kwargs[key] = float(value)
                elif value.isdigit():
                    kwargs[key] = int(value)
                elif value.lower() in ('true', 'false'):
                    kwargs[key] = value.lower() == 'true'
                else:
                    kwargs[key] = value
            except ValueError:
                kwargs[key] = value
        
        return kwargs
    
    distorter_kwargs = parse_kwargs(args.distorter_args or "")
    
    # Add model name if using weak_coherent
    if args.model and (args.distorter == "weak_coherent" or 
                      (args.distorter_name and "coherent" in args.distorter_name)):
        distorter_kwargs["model_name"] = args.model
    
    # Get the engine and create/get distorter
    engine = get_engine()
    
    if args.distorter_name and not args.distorter:
        # Use predefined distorter
        try:
            distorter = engine.get_distorter(args.distorter_name)
            distorter_name = args.distorter_name
        except ValueError as e:
            print(f"Error: {e}")
            return 1
    else:
        # Create custom distorter
        distorter_type = args.distorter or args.distorter_name
        if not distorter_type:
            parser.error("Must specify distorter_name OR --distorter")
        
        try:
            distorter = engine.create_distorter(
                distorter_type,
                distorter_kwargs=distorter_kwargs
            )
            distorter_name = distorter_type
        except ValueError as e:
            print(f"Error creating distorter: {e}")
            return 1
    
    # Process files
    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not input_path.exists():
        print(f"Error: Input path '{input_path}' does not exist")
        return 1
    
    success_count = 0
    total_count = 0
    
    if input_path.is_file():
        # Single file processing
        output_file = output_dir / f"{input_path.stem}_distorted_{distorter_name}.json"
        success = engine.process_file(input_path, output_file, distorter_name, args.setting)
        total_count = 1
        success_count = 1 if success else 0
        
    else:
        # Directory processing
        if args.setting == "all":
            patterns = ["*old-bailey*.json", "*fomc*.json", "*federal-open-market*.json", "*parliament*.json"]
            setting_map = {
                "old-bailey": "old-bailey",
                "fomc": "fomc", 
                "federal-open-market": "fomc",
                "parliament": "parliament"
            }
        else:
            if args.setting == "old-bailey":
                patterns = ["*old-bailey*.json"]
            elif args.setting == "fomc":
                patterns = ["*fomc*.json", "*federal-open-market*.json"]
            else:  # parliament
                patterns = ["*parliament*.json"]
            setting_map = {args.setting: args.setting, "federal-open-market": "fomc"}
        
        for pattern in patterns:
            files = list(input_path.glob(pattern))
            for file in files:
                # Skip existing processed files
                if "transcripts_" in file.name or "_distorted_" in file.name:
                    continue
                    
                # Determine setting from filename
                setting = args.setting
                if args.setting == "all":
                    for key in setting_map:
                        if key in file.name:
                            setting = setting_map[key]
                            break
                
                output_file = output_dir / f"{file.stem}_distorted_{distorter_name}.json"
                success = engine.process_file(file, output_file, distorter_name, setting)
                total_count += 1
                if success:
                    success_count += 1
    
    print(f"\nDistortion complete! {success_count}/{total_count} files processed successfully.")
    if hasattr(distorter, 'get_description'):
        print(f"Distorter used: {distorter.get_description()}")
    return 0 if success_count > 0 else 1


if __name__ == "__main__":
    exit(main())