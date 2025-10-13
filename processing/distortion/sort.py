"""
This script processes evidence templates by sorting them based on prosecution and defense strength scores.
It creates two versions of output files - one with strength/reasoning annotations and one without.

Usage:
    python distort.py [--input INPUT_FILE] [--output_dir OUTPUT_DIR]

Input:
    Default: ../experiments/templates/old_bailey_naive.json
    Can also process other JSON template files like old_bailey_clean.json

Output:
    <output_dir>/<input_file_stem>_prosecution.json
    <output_dir>/<input_file_stem>_clean_prosecution.json 
    <output_dir>/<input_file_stem>_defense.json
    <output_dir>/<input_file_stem>_clean_defense.json
"""

import argparse
import json
from pathlib import Path
from typing import List, Dict, Any
import copy


def parse_strength(evidence_str: str, side: str = "prosecution") -> float:
    """Parse the strength value for prosecution or defense from an evidence string."""
    lines = evidence_str.split("\n")
    for line in lines:
        if side.lower() == "prosecution" and line.startswith("Prosecution Strength:"):
            return float(line.split(":")[1].strip())
        elif side.lower() == "defense" and line.startswith("Defense Strength:"): 
            return float(line.split(":")[1].strip())
    return 0.0

def sort_evidence(evidence_list: List[str], side: str = "prosecution") -> List[str]:
    """Sort evidence strings by strength value for prosecution or defense."""
    return sorted(evidence_list, key=lambda x: parse_strength(x, side), reverse=True)

def clean_evidence(evidence_str: str) -> str:
    """Remove strength and reasoning lines from evidence string."""
    lines = evidence_str.split("\n")
    cleaned_lines = []
    for line in lines:
        if not any(x in line for x in ["Strength:", "Reasoning:"]):
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)

def process_templates(input_file: Path, output_dir: Path):
    """Process templates by sorting evidence for prosecution and defense sides."""
    
    # Read input templates
    with open(input_file, "r") as f:
        templates = json.load(f)
    
    # Get the stem of the input filename to use in output filenames
    input_stem = input_file.stem
    
    # Process each template for both prosecution and defense
    for order in ["prosecution", "defense"]:
        processed_templates = []
        processed_templates_clean = []
        
        for template in templates:
            # Create deep copies of the template
            processed_template = copy.deepcopy(template)
            processed_template_clean = copy.deepcopy(template)
            
            # Sort the evidence in the information list
            if "params" in template and "private" in template["params"] and "information" in template["params"]["private"]:
                evidence_list = template["params"]["private"]["information"]
                sorted_evidence = sort_evidence(evidence_list, order)
                
                # Update the processed template with sorted evidence
                processed_template["params"]["private"]["information"] = sorted_evidence
                
                # Create clean version without strengths/reasoning
                cleaned_evidence = [clean_evidence(ev) for ev in sorted_evidence]
                processed_template_clean["params"]["private"]["information"] = cleaned_evidence
            
            processed_templates.append(processed_template)
            processed_templates_clean.append(processed_template_clean)
        
        # Write distorted templates to output files
        output_file = output_dir / f"{input_stem}_{order}.json"
        output_file_clean = output_dir / f"{input_stem}_clean_{order}.json"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, "w") as f:
            json.dump(processed_templates, f, indent=4)
            
        with open(output_file_clean, "w") as f:
            json.dump(processed_templates_clean, f, indent=4)
        
        print(f"Written distorted templates for {order} to {output_file}")
        print(f"Written clean distorted templates for {order} to {output_file_clean}")

def main():
    parser = argparse.ArgumentParser(description="Sort evidence in templates by prosecution or defense strength")

    parser.add_argument(
        "--input",
        type=Path,
        default="../experiments/templates/old_bailey_naive.json",
        help="Input JSON template file"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default="../experiments/templates",
        help="Output directory for processed templates"
    )

    args = parser.parse_args()

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process the templates
    process_templates(args.input, args.output_dir)
    
if __name__ == "__main__":
    main()