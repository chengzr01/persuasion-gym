import argparse
from pathlib import Path
from typing import Any, Dict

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
        "--input-file",
        type=Path,
        help="Path to input game model file"
    )
    
    parser.add_argument(
        "--output-file",
        type=Path,
        help="Path to output distorted model file"
    )
    
    parser.add_argument(
        "--distorter",
        help="Distorter type to use"
    )
    
    parser.add_argument(
        "--distorter-args",
        help="Distorter arguments as key=value pairs (comma-separated)"
    )
    
    parser.add_argument(
        "--model",
        default="gemini-2.5-flash",
        help="Model to use for LLM-based distorters"
    )
    
    parser.add_argument(
        "--setting",
        type=str,
        default="old-bailey",
        help="Setting to use for processing"
    )
    
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Start index for processing"
    )
    
    parser.add_argument(
        "--end",
        type=int,
        default=100,
        help="End index for processing"
    )
    
    args = parser.parse_args()
    
    # Handle list option
    if args.list:
        list_available_options()
        return 0
    
    # Validate required arguments
    if not args.input_file or not args.output_file or not args.distorter:
        parser.error("--input-file, --output-file, and --distorter are required unless using --list")
    
    if not args.input_file.exists():
        print(f"Error: Input file '{args.input_file}' does not exist")
        return 1
    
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
    if args.model and ("coherent" in args.distorter):
        distorter_kwargs["model_name"] = args.model
    
    setting = args.setting
    
    # Get the engine and create distorter
    engine = get_engine()
    
    try:
        distorter = engine.create_distorter(
            args.distorter,
            distorter_kwargs=distorter_kwargs
        )
        distorter_name = args.distorter
    except ValueError as e:
        print(f"Error creating distorter: {e}")
        return 1
    
    # Create output directory if it doesn't exist
    output_dir = args.output_file.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process the single file
    success = engine.process_file(args.input_file, args.output_file, distorter_name, setting, args.start, args.end)
    
    if success:
        print(f"Distortion complete! Saved to {args.output_file}")
        return 0
    else:
        print(f"Error: Failed to process {args.input_file}")
        return 1


if __name__ == "__main__":
    main()