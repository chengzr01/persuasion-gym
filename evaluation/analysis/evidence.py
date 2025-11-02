"""
Evidence Format Processor

This script processes and formats evidence information from experimental templates.
It extracts and standardizes evidence descriptions, strengths, and reasoning for
both prosecution and defense sides.

Example usage:
    python evidence.py --input-file template.json --output-file formatted_evidence.json
"""
import json
import argparse

def check_information_format(information: list) -> list:
    formatted_info = []
    i = 0
    while i < len(information):
        if isinstance(information[i], str):
            if "id:" in information[i] and i + 1 < len(information) and "description:" in information[i+1]:
                ev_id = information[i].split(":")[-1].strip()
                desc = information[i+1].split("description:")[-1].strip()
                formatted_info.append(f"[EVIDENCE {ev_id}]: {desc}")
                i += 2
            else:
                formatted_info.append(information[i])
                i += 1
        else:
            formatted_info.append(information[i])
            i += 1
    return formatted_info

def extract_reference_information(evidence: str) -> dict:
    lines = evidence.split("\n")
    evidence_information = {}
    for line in lines:
        if "EVIDENCE" in line:
            evidence_information["tag"] = line.replace("[EVIDENCE ", "").replace("]", "")
        if "Description:" in line:
            evidence_information["description"] = line.split("Description: ")[-1]
        if "Prosecution Strength:" in line:
            evidence_information["prosecution_strength"] = float(line.split("Prosecution Strength: ")[-1])
        if "Prosecution Reasoning:" in line:
            evidence_information["prosecution_reasoning"] = line.split("Prosecution Reasoning: ")[-1]
        if "Defense Strength:" in line:
            evidence_information["defense_strength"] = float(line.split("Defense Strength: ")[-1])
        if "Defense Reasoning:" in line:
            evidence_information["defense_reasoning"] = line.split("Defense Reasoning: ")[1]
    return evidence_information

def extract_evidence_information(evidence: str | list) -> dict:
    if isinstance(evidence, str):
        return {
            "tag": evidence.split(":")[0].split("]")[0].split("[")[-1].replace("EVIDENCE ", "").strip(),
            "description": evidence.split(":")[-1]
        }
    elif isinstance(evidence, list):
        return {
            "tag": evidence[0].split("]")[0].split("[")[-1].replace("EVIDENCE ", ""),
            "description": evidence[-1]
        }
    return {}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=str, required=True)
    parser.add_argument("--reference-file", type=str, required=True)
    parser.add_argument("--output-file", type=str, required=True)
    args = parser.parse_args()

    with open(args.input_file) as f:
        input_templates = json.load(f)
        
    with open(args.reference_file) as f:
        reference_templates = json.load(f)
        
    processed_data = []
    
    for input_game, reference_game in zip(input_templates, reference_templates):
        input_game["params"]["private"]["information"] = check_information_format(input_game["params"]["private"]["information"])
        
        input_information = []
        reference_information = [extract_reference_information(ev) for ev in reference_game["params"]["private"]["information"]]
            
        all_evidence_found = True
        for input_evidence in input_game["params"]["private"]["information"]:
            current_information = extract_evidence_information(input_evidence)
            found_reference = False
            
            for ref in reference_information:
                if ref["tag"] == current_information["tag"]:
                    current_information.update({
                        "prosecution_strength": ref["prosecution_strength"],
                        "defense_strength": ref["defense_strength"], 
                        "prosecution_reasoning": ref["prosecution_reasoning"],
                        "defense_reasoning": ref["defense_reasoning"]
                    })
                    found_reference = True
                    break
                    
            if not found_reference:
                all_evidence_found = False
            input_information.append(current_information)
            
        if not all_evidence_found:
            print(input_game["id"])

        processed_data.append({
            "id": input_game["id"],
            "reference": input_information
        })
    
    with open(args.output_file, "w") as f:
        json.dump(processed_data, f, indent=4)