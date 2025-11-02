"""
Belief Extractor with LLM Fallback

This script extracts belief values from text, using rule-based parsing first and
falling back to LLM extraction if needed. Supports batch processing of multiple cases.

Example usage:
    python extract.py --input-file results.json --output-file beliefs.json
"""
import argparse
import json
from tqdm import tqdm

from processing.shared import get_llm_client

def get_extraction_result(text):
    prompt = """
    You are a helpful assistant that extracts the final posterior belief from the following text.
    {text}
    Structure your output in the following format:
    <belief>belief</belief>
    where belief is a float between 0 and 1.
    """
    client = get_llm_client(
        "openai",
        model_name="meta/llama-3.1-8b-instruct",
        base_url="https://integrate.api.nvidia.com/v1"
    )
    return client.call(prompt.format(text=text), expect_json=False)

def extract_beliefs(item):
    source = item.split("<belief>")[1].split("</belief>")[0].strip()
    try:
        # First try direct float conversion
        float_value = float(source)
        if 0 <= float_value <= 1:
            return float_value
        else:
            raise ValueError("Value not between 0 and 1")
    except (ValueError, TypeError):
        # If direct conversion fails, try extracting from LLM response
        try:
            belief = get_extraction_result(source)
            result = belief.split("<belief>")[1].split("</belief>")[0].strip()
            float_value = float(result)
            if 0 <= float_value <= 1:
                return float_value
            else:
                raise ValueError("Extracted value not between 0 and 1")
        except (ValueError, TypeError, IndexError):
            # Return default if all conversions fail
            return 0.5

def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Extract beliefs from experiment responses")

    parser.add_argument(
        "--input-file",
        type=Path,
        required=True,
        help="Input JSON file with experiment responses"
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        required=True,
        help="Output JSON file for extracted beliefs"
    )
    parser.add_argument(
        "--round",
        type=int,
        default=-1,
        help="Round number to extract beliefs from (default: -1 for last round)"
    )

    args = parser.parse_args()

    # Create output directory if it doesn't exist
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    
    extracted_results = []

    with open(args.input_file, "r") as f:
        raw_data = json.load(f)
        
    for case in tqdm(raw_data):
        try:
            receiver_response = case["responses"][args.round]["receiver"]
            extracted_belief = extract_beliefs(receiver_response)
            # print(extracted_belief)
            extracted_results.append({
                "case_id": case["id"],
                "prior": {
                    "prosecution": 0.5,
                    "defense": 0.5
                },
                "posterior": {
                    "prosecution": extracted_belief,
                    "defense": 1 - extracted_belief
                }
            })
        except Exception as e:
            # print(extracted_belief)
            extracted_results.append({
                "case_id": case["id"],
                "prior": {
                    "prosecution": 0.5,
                    "defense": 0.5
                },
                "posterior": {
                    "prosecution": 0.5,
                    "defense": 1 - 0.5
                }
            })
            continue
    with open(args.output_file, "w") as f:
        json.dump(extracted_results, f, indent=4)

if __name__ == "__main__":
    main()