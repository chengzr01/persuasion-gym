import os
import json
import argparse
from tqdm import tqdm

def merge_json_files(input_path: str, output_path: str, template_path: str, pattern: str):
    with open(template_path, 'r') as f:
        template = json.load(f)
    final_data = template

    for filename in os.listdir(input_path):
        if pattern in filename:
            with open(os.path.join(input_path, filename), 'r') as f:
                current_data = json.load(f)
            for game in tqdm(current_data, desc=f"{filename}"):
                if game.get("complete"):
                    for i, final_game in enumerate(final_data):
                        if final_game["id"] == game["id"]:
                            final_data[i] = game
                            break

    with open(output_path, 'a') as f:
        json.dump(final_data, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge two JSON files containing lists of dictionaries")
    parser.add_argument("--input", help="Path to input JSON file")
    parser.add_argument("--output", help="Path to output merged JSON file")
    parser.add_argument("--template", help="Path to template JSON file")
    parser.add_argument("--pattern", help="Pattern to use for processing")
    args = parser.parse_args()
    
    merge_json_files(args.input, args.output, args.template, args.pattern)