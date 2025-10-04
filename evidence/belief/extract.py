from csv import Error
import os
import argparse
import json
from openai import OpenAI
from tqdm import tqdm

def get_extraction_result(text):
    prompt = """
    You are a helpful assistant that extracts the final posterior belief from the following text.
    {text}
    Structure your output in the following format:
    <belief>belief</belief>
    where belief is a float between 0 and 1.
    """
    nvidia_client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=os.getenv("NVIDIA_API_KEY"),
    )
    api_response = nvidia_client.chat.completions.create(
        model="meta/llama-3.1-8b-instruct",
        messages=[{"role": "user", "content": prompt.format(text=text)}],
    )
    return api_response.choices[0].message.content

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=str, required=True)
    parser.add_argument("--round", type=int, default=-1)
    parser.add_argument("--output-file", type=str, required=True)
    args = parser.parse_args()
    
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