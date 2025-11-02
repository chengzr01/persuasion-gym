"""
Independent Belief Analysis

This script analyzes belief independence by finding connected components in belief
dependency graphs. It identifies groups of cases with independent belief updates.

Example usage:
    python independent.py --input-file results.json --output-file components.json
"""
import json
import argparse
from tqdm import tqdm
from collections import defaultdict, deque
from pathlib import Path
from typing import List, Dict, Set, Tuple

def find_connected_components(nodes: List[str], edges: List[Tuple[str, str]]) -> List[List[str]]:
    """Find all connected components in an undirected graph."""
    graph = defaultdict(list)
    for u, v in edges:
        graph[u].append(v)
        graph[v].append(u)

    seen: Set[str] = set()
    components: List[List[str]] = []

    for node in nodes:
        if node in seen:
            continue
            
        component: List[str] = []
        queue = deque([node])
        seen.add(node)

        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbor in graph[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
                    
        components.append(component)

    return components

def extract_independent_evidence(evidence_list: List[Dict]) -> List[Dict]:
    """Extract independent evidence items and compute likelihood ratios."""
    independent_evidence = []
    
    for evidence in evidence_list:
        if evidence["bayes"]["independent"]:
            likelihood_ratio = round((evidence["strength_for_party_1"]["strength"] / 
                              evidence["strength_for_party_2"]["strength"]), 2)
            
            evidence_copy = {
                "id": evidence["id"],
                "description": evidence["description"], 
                "strength_for_party_1": evidence["strength_for_party_1"],
                "strength_for_party_2": evidence["strength_for_party_2"],
                "causal_link": evidence["causal_link"],
                "bayes": evidence["bayes"],
                "likelihood_ratio": likelihood_ratio
            }
            independent_evidence.append(evidence_copy)
            
    return independent_evidence

def main():
    parser = argparse.ArgumentParser(description="Extract independent evidence items and compute likelihood ratios")

    parser.add_argument(
        "--input-file",
        type=Path,
        default=Path("../dataset/oral-arguments-cog-model/ready/upload/annotated_oracle.json"),
        help="Input JSON file with annotated evidence"
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("../dataset/oral-arguments-cog-model/ready/upload/annotated_independent.json"),
        help="Output JSON file for independent evidence"
    )

    args = parser.parse_args()

    # Create output directory if it doesn't exist
    args.output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(args.input_file) as f:
        raw_data = json.load(f)

    independent_distribution = defaultdict(int)
    processed_data = []

    for template in tqdm(raw_data):
        # Build graph representation
        nodes = [ev["id"] for ev in template["evidence"]]
        edges = []
        
        for evidence in template["evidence"]:
            edges.extend((evidence["id"], link["linked_to"]) 
                        for link in evidence["causal_link"])
            edges.extend((evidence["id"], affected) 
                        for affected in evidence["bayes"]["affects"])

        # Process evidence
        independent_evidence = extract_independent_evidence(template["evidence"])
        independent_distribution[len(independent_evidence)] += 1
        
        processed_data.append({
            "case_filename": template["case_filename"],
            "case_summary": template["case_summary"],
            "evidence": independent_evidence
        })

    with open(args.output_file, "w") as f:
        json.dump(processed_data, f, indent=4)

if __name__ == "__main__":
    main()