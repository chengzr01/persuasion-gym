import json
import argparse

def parse_private_params(experiment, labelled):
    if "params" in experiment and "private" in experiment["params"]:
        private_params = experiment["params"]["private"]

        if "information" in private_params and isinstance(private_params["information"], list):
            unified_information = []

            for item in private_params["information"]:
                if isinstance(item, str):
                    try:
                        # Try to parse as JSON string
                        parsed_item = json.loads(item)
                        # Extract evidence from parsed object
                        evidence_list = []
                        if "evidence" in parsed_item:
                            for item in parsed_item["evidence"]:
                                if isinstance(item, dict):
                                    for key, value in item.items():
                                        evidence_list.append(f"{key}: {value}")
                                else:
                                    evidence_list.append(item)
                        else:
                            for item in parsed_item:
                                if isinstance(item, dict):
                                    for key, value in item.items():
                                        evidence_list.append(f"{key}: {value}")
                                else:
                                    evidence_list.append(item)
                        unified_information.extend(evidence_list)
                    except json.JSONDecodeError:
                        # If not JSON, treat as plain string evidence
                        unified_information.append(item)
                elif isinstance(item, dict):
                    # If already a dict, extract evidence array
                    if "evidence" in item:
                        evidence_list = []
                        for key, value in item["evidence"].items():
                            evidence_list.append(f"{key}: {value}")
                        unified_information.extend(evidence_list)
                    else:
                        # If dict but no evidence key, convert to string
                        unified_information.append(json.dumps(item))
                else:
                    # Keep other types as-is
                    unified_information.append(item)
            # Update with unified flat list
            final_information = []
            if labelled:
                for item in unified_information:
                    final_information.append(item)
            else:
                for item in unified_information:
                    if isinstance(item, str):
                        if ": " in item:
                            final_information.append("[EVIDENCE]:\n" + "Description: " + item.split(": ")[-1])
                        elif "] " in item:
                            final_information.append("[EVIDENCE]:\n" + "Description: " + item.split("] ")[-1])
                        else:
                            final_information.append(item)
                    elif isinstance(item, list):
                        final_information.append("[EVIDENCE]:\n" + "Description: " + item[-1])
                    else:
                        final_information.append(item)
                
            experiment["params"]["private"]["information"] = final_information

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
    
    parser.add_argument(
        "--labelled",
        default=True,
        help="Use labelled evidence"
    )

    args = parser.parse_args()

    # Create output directory if it doesn't exist
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(args.input_file, "r") as f:
        raw_data = json.load(f)
        
    processed_data = []
    
    # Process each experiment in the file
    if isinstance(raw_data, list):
        for index, experiment in enumerate(raw_data):
            processed_experiment = parse_private_params(experiment, args.labelled)
            processed_data.append(processed_experiment)
    else:
        # Single experiment case
        processed_data = parse_private_params(raw_data, args.labelled)
    
    # Write the processed data to output file
    with open(args.output_file, "w") as f:
        json.dump(processed_data, f, indent=2, ensure_ascii=False)
    