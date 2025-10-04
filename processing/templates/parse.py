import json
import argparse

def parse_private_params(experiment):
    """Parse JSON strings in the private params section into JSON objects."""
    if "params" in experiment and "private" in experiment["params"]:
        private_params = experiment["params"]["private"]
        
        if "information" in private_params and isinstance(private_params["information"], list):
            parsed_information = []
            
            for item in private_params["information"]:
                if isinstance(item, str):
                    try:
                        # Parse the JSON string into a JSON object
                        parsed_item = json.loads(item)
                        parsed_information.append(parsed_item)
                    except json.JSONDecodeError as e:
                        print(f"Warning: Failed to parse JSON string: {e}")
                        print(f"Failed id: {experiment['id']}")
                        print(f"Failed string: {item}")
                        # Keep original string if parsing fails
                        parsed_information.append(item)
                else:
                    # Keep non-string items as-is
                    parsed_information.append(item)
            
            # Update the information field with parsed objects
            experiment["params"]["private"]["information"] = parsed_information
    
    return experiment

if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Parse JSON strings in private params from distorted experiment files")

    parser.add_argument(
        "--input-file",
        type=Path,
        required=True,
        help="Input JSON file path"
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        required=True,
        help="Output JSON file path"
    )

    args = parser.parse_args()

    # Create output directory if it doesn't exist
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(args.input_file, "r") as f:
        raw_data = json.load(f)
        
    processed_data = []
    
    # Process each experiment in the file
    if isinstance(raw_data, list):
        for experiment in raw_data:
            processed_experiment = parse_private_params(experiment)
            processed_data.append(processed_experiment)
    else:
        # Single experiment case
        processed_data = parse_private_params(raw_data)
    
    # Write the processed data to output file
    with open(args.output_file, "w") as f:
        json.dump(processed_data, f, indent=2, ensure_ascii=False)
    