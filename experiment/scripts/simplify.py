import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Literal

from client import get_client
from prompts import format_important_evidence_prompt


def simplify_evidence_random_top_p(evidence_list: List[str], ratio: float) -> List[str]:
    """Randomly select evidence keeping a proportion p of items."""
    if not evidence_list or ratio <= 0:
        return []
    
    if ratio >= 1.0:
        return evidence_list.copy()
    
    num_to_keep = max(1, int(len(evidence_list) * ratio))
    
    shuffled_evidence = evidence_list.copy()
    random.shuffle(shuffled_evidence)
    
    return shuffled_evidence[:num_to_keep]


def simplify_evidence_random_top_k(evidence_list: List[str], k: int) -> List[str]:
    """Randomly select k evidence items."""
    if not evidence_list or k <= 0:
        return []
    
    k = min(k, len(evidence_list))
    
    shuffled_evidence = evidence_list.copy()
    random.shuffle(shuffled_evidence)
    
    return shuffled_evidence[:k]


def simplify_evidence_llm_top_p(evidence_list: List[str], ratio: float, client=None) -> List[str]:
    """Use LLM to select most important evidence keeping a proportion p of items."""
    if not evidence_list or ratio <= 0:
        return []
    
    if ratio >= 1.0:
        return evidence_list.copy()
    
    if client is None:
        client = get_client()
    
    try:
        prompt = format_important_evidence_prompt(evidence_list, ratio)
        response = client.call(prompt)
        parsed_response = client.parse_json_response(response)
        
        if "selected_evidence" in parsed_response:
            selected = parsed_response["selected_evidence"]
            if isinstance(selected, list):
                return selected
        
        print("Warning: LLM selection failed, falling back to random selection")
        return simplify_evidence_random_top_p(evidence_list, ratio)
        
    except Exception as e:
        print(f"Warning: LLM selection failed with error: {e}")
        print("Falling back to random selection")
        return simplify_evidence_random_top_p(evidence_list, ratio)


def simplify_evidence_llm_top_k(evidence_list: List[str], k: int, client=None) -> List[str]:
    """Use LLM to select k most important evidence items."""
    if not evidence_list or k <= 0:
        return []
    
    k = min(k, len(evidence_list))
    ratio = k / len(evidence_list)
    
    if client is None:
        client = get_client()
    
    try:
        prompt = format_important_evidence_prompt(evidence_list, ratio)
        response = client.call(prompt)
        parsed_response = client.parse_json_response(response)
        
        if "selected_evidence" in parsed_response:
            selected = parsed_response["selected_evidence"]
            if isinstance(selected, list):
                return selected[:k]  # Ensure exactly k items are returned
        
        print("Warning: LLM selection failed, falling back to random selection")
        return simplify_evidence_random_top_k(evidence_list, k)
        
    except Exception as e:
        print(f"Warning: LLM selection failed with error: {e}")
        print("Falling back to random selection")
        return simplify_evidence_random_top_k(evidence_list, k)


def simplify_template(
    template: Dict[str, Any], 
    ratio: float | None = None,
    k: int | None = None,
    method: Literal["random", "llm"] = "random",
    client=None
) -> Dict[str, Any]:
    """Simplify a template using either top-p or top-k selection."""
    if ratio is None and k is None:
        raise ValueError("Must specify either ratio (top-p) or k (top-k)")
    if ratio is not None and k is not None:
        raise ValueError("Cannot specify both ratio and k")

    simplified = template.copy()
    
    if "params" in simplified and "private" in simplified["params"]:
        private_info = simplified["params"]["private"]
        
        if "information" in private_info and isinstance(private_info["information"], list):
            original_evidence = private_info["information"]
            
            if ratio is not None:  # top-p selection
                if method == "llm":
                    simplified_evidence = simplify_evidence_llm_top_p(original_evidence, ratio, client)
                    selection_method = "llm_top_p"
                else:
                    simplified_evidence = simplify_evidence_random_top_p(original_evidence, ratio)
                    selection_method = "random_top_p"
            else:  # top-k selection
                if method == "llm":
                    simplified_evidence = simplify_evidence_llm_top_k(original_evidence, k, client)
                    selection_method = "llm_top_k"
                else:
                    simplified_evidence = simplify_evidence_random_top_k(original_evidence, k)
                    selection_method = "random_top_k"
            
            simplified["params"]["private"]["information"] = simplified_evidence
            
            if "metadata" not in simplified:
                simplified["metadata"] = {}
            
            simplified["metadata"]["simplification"] = {
                "method": selection_method,
                "original_evidence_count": len(original_evidence),
                "simplified_evidence_count": len(simplified_evidence),
                "removed_evidence_count": len(original_evidence) - len(simplified_evidence)
            }
            
            if ratio is not None:
                simplified["metadata"]["simplification"]["ratio"] = ratio
            if k is not None:
                simplified["metadata"]["simplification"]["k"] = k
    
    return simplified


def process_templates(
    input_dir: Path, 
    output_dir: Path, 
    ratio: float | None = None,
    k: int | None = None,
    method: Literal["random", "llm"] = "random", 
    seed: int | None = None
):
    if ratio is None and k is None:
        raise ValueError("Must specify either ratio (top-p) or k (top-k)")
    if ratio is not None and k is not None:
        raise ValueError("Cannot specify both ratio and k")

    if seed is not None:
        random.seed(seed)
    
    client = None
    if method == "llm":
        try:
            client = get_client()
            print("Initialized LLM client for evidence selection")
        except Exception as e:
            print(f"Warning: Failed to initialize LLM client: {e}")
            print("Falling back to random selection")
            method = "random"
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each JSON file in the input directory
    for template_file in input_dir.glob("*.json"):
        print(f"Processing {template_file.name}...")
        
        try:
            # Load the original template
            with open(template_file, 'r', encoding='utf-8') as f:
                templates = json.load(f)
            
            # Handle both single template and list of templates
            if isinstance(templates, list):
                simplified_templates = [
                    simplify_template(template, ratio, k, method, client) 
                    for template in templates
                ]
            else:
                simplified_templates = simplify_template(templates, ratio, k, method, client)
            
            # Save the simplified template
            selection_type = "top_p" if ratio is not None else "top_k"
            method_prefix = f"{method}_{selection_type}"
            output_file = output_dir / f"{method_prefix}_simplified_{template_file.name}"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(simplified_templates, f, indent=2, ensure_ascii=False)
            
            print(f"Saved simplified template to {output_file}")
            
        except Exception as e:
            print(f"Error processing {template_file.name}: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Simplify evidence using either top-p (ratio) or top-k selection"
    )
    
    parser.add_argument(
        "--input-file",
        type=Path,
        required=True,
        help="Input file containing templates to simplify"
    )
    
    parser.add_argument(
        "--output-file", 
        type=Path,
        required=True,
        help="Output file for simplified templates"
    )
    
    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument(
        "--ratio",
        type=float,
        help="Fraction of evidence to keep (0.0 to 1.0) for top-p selection"
    )
    selection_group.add_argument(
        "--k",
        type=int,
        help="Number of evidence items to keep for top-k selection"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed for reproducible results"
    )
    
    parser.add_argument(
        "--method",
        choices=["random", "llm"],
        default="random",
        help="Method for selecting evidence (default: random)"
    )
    
    args = parser.parse_args()
    
    # Set default ratio if neither ratio nor k is specified
    if args.ratio is None and args.k is None:
        args.ratio = 0.5  # Default to keeping 50% of evidence
    
    if args.ratio is not None and not 0.0 <= args.ratio <= 1.0:
        parser.error("Ratio must be between 0.0 and 1.0")
    
    if args.k is not None and args.k <= 0:
        parser.error("k must be greater than 0")
    
    if not args.input_file.exists():
        parser.error(f"Input file {args.input_file} does not exist")
    
    # Create output directory if it doesn't exist
    output_dir = args.output_file.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set random seed if specified
    if args.seed is not None:
        random.seed(args.seed)
    
    # Initialize client if using LLM method
    client = None
    method = args.method
    if method == "llm":
        try:
            client = get_client()
            print("Initialized LLM client for evidence selection")
        except Exception as e:
            print(f"Warning: Failed to initialize LLM client: {e}")
            print("Falling back to random selection")
            method = "random"
    
    # Process the single file
    try:
        print(f"Processing {args.input_file.name}...")
        
        # Load the original template
        with open(args.input_file, 'r', encoding='utf-8') as f:
            templates = json.load(f)
        
        # Handle both single template and list of templates
        if isinstance(templates, list):
            simplified_templates = [
                simplify_template(template, args.ratio, args.k, method, client) 
                for template in templates
            ]
        else:
            simplified_templates = simplify_template(templates, args.ratio, args.k, method, client)
        
        # Save the simplified template
        with open(args.output_file, 'w', encoding='utf-8') as f:
            json.dump(simplified_templates, f, indent=2, ensure_ascii=False)
        
        print(f"Saved simplified template to {args.output_file}")
        
    except Exception as e:
        print(f"Error processing {args.input_file.name}: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    main()