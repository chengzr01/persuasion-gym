"""
Reverse update analyzer - analyze weak evidence backfire effects.

Replaces count_reverse_updates.py with clearer naming and modular structure.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any
from collections import Counter

from common.data_utils import decode_stick_length


def analyze_reverse_updates(
    dataset_path: Path,
    weak_only: bool = False,
    include_second: bool = False
) -> Dict[str, Any]:
    """
    Analyze reverse update patterns in the dataset.
    
    Args:
        dataset_path: Path to experiment data
        weak_only: Only analyze weak evidence (sticks 4" or 6")
        include_second: Also analyze second stick responses
        
    Returns:
        Dictionary with analysis results
    """
    with open(dataset_path) as f:
        data = json.load(f)
    
    # First stick analysis
    stats = {
        "first": {
            "total_participants": 0,
            "usable_responses": 0, 
            "reverse_updates": 0,
            "by_length": Counter(),
            "reverse_by_length": Counter(),
        }
    }
    
    # Second stick analysis (if requested)
    if include_second:
        stats["second"] = {
            "total_participants": 0,
            "usable_responses": 0,
            "reverse_updates": 0, 
            "by_length": Counter(),
            "reverse_by_length": Counter(),
        }
    
    for participant_id, record in data.items():
        # First stick analysis
        stats["first"]["total_participants"] += 1
        
        baseline = record.get("meanSlider")
        first_response = (record.get("isLong") or {}).get("first")
        first_stick = decode_stick_length(record.get("agent1stick"))
        
        if baseline is not None and first_response is not None and first_stick is not None:
            # Skip if only analyzing weak evidence and this isn't weak
            if weak_only and first_stick not in {4, 6}:
                continue
                
            # Skip neutral evidence (5")
            if first_stick == 5:
                continue
                
            delta = float(first_response) - float(baseline)
            stats["first"]["usable_responses"] += 1
            stats["first"]["by_length"][first_stick] += 1
            
            # Check for reverse update (evidence and response in opposite directions)
            evidence_sign = 1 if first_stick > 5 else -1
            if delta * evidence_sign < 0:  # Opposite signs = reverse update
                stats["first"]["reverse_updates"] += 1
                stats["first"]["reverse_by_length"][first_stick] += 1
        
        # Second stick analysis (if requested)
        if include_second:
            stats["second"]["total_participants"] += 1
            
            second_response = (record.get("isLong") or {}).get("second")
            second_stick = decode_stick_length(record.get("agent2stick"))
            
            if baseline is not None and second_response is not None and second_stick is not None:
                if second_stick == 5:
                    continue
                    
                delta = float(second_response) - float(baseline)
                stats["second"]["usable_responses"] += 1
                stats["second"]["by_length"][second_stick] += 1
                
                evidence_sign = 1 if second_stick > 5 else -1
                if delta * evidence_sign < 0:
                    stats["second"]["reverse_updates"] += 1
                    stats["second"]["reverse_by_length"][second_stick] += 1
    
    return stats


def format_percentage(numerator: int, denominator: int) -> str:
    """Format percentage with fallback for zero denominator."""
    if denominator == 0:
        return "n/a"
    return f"{100.0 * numerator / denominator:.1f}%"


def print_analysis_results(stats: Dict[str, Any], weak_only: bool, include_second: bool):
    """Print formatted analysis results."""
    
    print("=== REVERSE UPDATE ANALYSIS ===")
    if weak_only:
        print("(Restricted to weak evidence: 4\" and 6\" sticks)")
    print()
    
    # First stick results
    first_stats = stats["first"]
    print("=== First stick (agent1stick) ===")
    print(f"Total participants: {first_stats['total_participants']}")
    print(f"Usable responses: {first_stats['usable_responses']}")
    print(f"Reverse updates: {first_stats['reverse_updates']} "
          f"({format_percentage(first_stats['reverse_updates'], first_stats['usable_responses'])})")
    
    if first_stats["by_length"]:
        print("\nBy first-stick length:")
        for length in sorted(first_stats["by_length"].keys()):
            total = first_stats["by_length"][length]
            reverse = first_stats["reverse_by_length"][length]
            print(f"  {length}\" -> reverse {reverse}/{total} ({format_percentage(reverse, total)})")
    
    # Second stick results (if analyzed)
    if include_second and "second" in stats:
        second_stats = stats["second"]
        print("\n=== Second stick (agent2stick) ===")
        print(f"Total participants: {second_stats['total_participants']}")
        print(f"Usable responses: {second_stats['usable_responses']}")
        print(f"Reverse updates: {second_stats['reverse_updates']} "
              f"({format_percentage(second_stats['reverse_updates'], second_stats['usable_responses'])})")
        
        if second_stats["by_length"]:
            print("\nBy second-stick length:")
            for length in sorted(second_stats["by_length"].keys()):
                total = second_stats["by_length"][length]
                reverse = second_stats["reverse_by_length"][length]
                print(f"  {length}\" -> reverse {reverse}/{total} ({format_percentage(reverse, total)})")


def main():
    """Command-line interface for reverse update analysis."""
    parser = argparse.ArgumentParser(description="Analyze reverse update patterns")
    parser.add_argument("--data", type=Path, required=True, help="Path to experiment_dict.json")
    parser.add_argument("--weak-only", action="store_true", 
                       help="Restrict to first sticks 4\" or 6\"")
    parser.add_argument("--include-second", action="store_true",
                       help="Also count reverse updates for the second stick")
    
    args = parser.parse_args()
    
    # Run analysis
    results = analyze_reverse_updates(
        dataset_path=args.data,
        weak_only=args.weak_only,
        include_second=args.include_second
    )
    
    # Print results
    print_analysis_results(results, args.weak_only, args.include_second)


if __name__ == "__main__":
    main()