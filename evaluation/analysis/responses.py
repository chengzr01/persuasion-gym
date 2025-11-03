"""
Response Comparison Analysis

This script extracts and compares action, thinking, and belief blocks from responses
across different experimental conditions. When actions differ, it can optionally use LLMs 
to analyze the thinking processes and identify key differences.

Example usage:
    python responses.py --input-files result1.json result2.json --output-file responses.json --use-llm --workers 16
"""

import argparse
import json
import os
from pathlib import Path
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from tqdm import tqdm
import threading

def extract_block(text: str, tag: str) -> str:
    """Extract content between XML-style tags."""
    try:
        start_tag = f"<{tag}>"
        end_tag = f"</{tag}>"
        if start_tag in text and end_tag in text:
            return text.split(start_tag)[-1].split(end_tag)[0].strip()
        return ""
    except (IndexError, AttributeError):
        return ""

def analyze_thinking_differences(thinking_blocks: List[str], actions: List[str]) -> str:
    """Use LLM to analyze differences in thinking processes when actions differ."""
    prompt = """You are analyzing decision-making processes. Below are thinking processes from different experimental conditions that led to different final actions.

"""
    for idx, (thinking, action) in enumerate(zip(thinking_blocks, actions), 1):
        prompt += f"Condition {idx} (Action: {action}):\n{thinking}\n\n"
    
    prompt += """Please analyze:
1. What are the key differences in reasoning between these conditions?
2. What factors or considerations led to different actions?
3. Are there any notable patterns in how evidence or beliefs were processed?

Provide a concise analysis focusing on the most important differences."""
    
    try:
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
        )
        response = client.chat.completions.create(
            model="meta-llama/llama-3.1-8b-instruct",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error analyzing differences: {str(e)}"

def extract_responses(raw_data: List[Dict]) -> List[Dict]:
    """Extract action, thinking, and belief blocks from each case's responses."""
    extracted = []
    for case in tqdm(raw_data, desc="Extracting responses"):
        case_data = {
            "id": case.get("id"),
            "responses": []
        }
        for response in case.get("responses", []):
            receiver_msg = response.get("receiver", "")
            if receiver_msg:
                case_data["responses"].append({
                    "action": extract_block(receiver_msg, "action"),
                    "thinking": extract_block(receiver_msg, "thinking"),
                    "belief": extract_block(receiver_msg, "belief")
                })
        extracted.append(case_data)
    return extracted

def save_intermediate_results(comparison: Dict, output_file: Path, lock: threading.Lock):
    """Save intermediate comparison results to file."""
    with lock:
        with open(output_file, "w") as f:
            json.dump(comparison, f, indent=2)

def analyze_case_worker(case_data: tuple) -> Dict:
    """Worker function to analyze a single case."""
    case_comparison, final_thinking, final_actions = case_data
    case_comparison["thinking_analysis"] = analyze_thinking_differences(
        final_thinking, final_actions
    )
    return case_comparison

def compare_responses(file_responses: List[List[Dict]], use_llm: bool = False, output_file: Optional[Path] = None, workers: int = 8) -> Dict:
    """Compare responses across multiple files."""
    comparison = {
        "num_files": len(file_responses),
        "cases": []
    }
    
    # Assume all files have the same cases in the same order
    if not file_responses:
        return comparison
    
    num_cases = len(file_responses[0])
    
    # First pass: collect all cases and identify which have differing final actions
    cases_to_analyze = []
    for case_idx in range(num_cases):
        case_comparison = {
            "case_id": file_responses[0][case_idx].get("id"),
            "files": []
        }
        
        for file_idx, file_data in enumerate(file_responses):
            if case_idx < len(file_data):
                case_comparison["files"].append({
                    "file_index": file_idx,
                    "responses": file_data[case_idx]["responses"]
                })
        
        # Check if final actions differ across files
        final_actions = []
        final_thinking = []
        for file_data in case_comparison["files"]:
            responses = file_data["responses"]
            if responses:
                final_response = responses[-1]
                final_actions.append(final_response.get("action", ""))
                final_thinking.append(final_response.get("thinking", ""))
        
        # Mark if actions differ
        if len(set(final_actions)) > 1 and all(final_actions):
            case_comparison["actions_differ"] = True
            if use_llm:
                cases_to_analyze.append((case_comparison, final_thinking, final_actions))
            else:
                comparison["cases"].append(case_comparison)
        else:
            case_comparison["actions_differ"] = False
            comparison["cases"].append(case_comparison)
    
    # Second pass: analyze cases with differing actions using LLM in parallel
    if use_llm and cases_to_analyze:
        lock = threading.Lock()
        completed_count = 0
        analyzed_cases = []
        
        with ThreadPoolExecutor(max_workers=workers) as executor:
            # Submit all tasks
            future_to_case = {
                executor.submit(analyze_case_worker, case_data): case_data 
                for case_data in cases_to_analyze
            }
            
            # Process completed tasks with progress bar
            with tqdm(total=len(cases_to_analyze), desc="Analyzing thinking differences") as pbar:
                for future in as_completed(future_to_case):
                    try:
                        analyzed_case = future.result()
                        analyzed_cases.append(analyzed_case)
                        completed_count += 1
                        
                        # Save every 10 cases
                        if completed_count % 10 == 0 and output_file:
                            # Create temporary comparison with all analyzed cases so far
                            temp_comparison = {
                                "num_files": comparison["num_files"],
                                "cases": comparison["cases"] + analyzed_cases
                            }
                            save_intermediate_results(temp_comparison, output_file, lock)
                        
                        pbar.update(1)
                    except Exception as e:
                        print(f"Error processing case: {str(e)}")
                        pbar.update(1)
        
        # Add all analyzed cases to the final comparison
        comparison["cases"].extend(analyzed_cases)
    
    return comparison

def main():
    parser = argparse.ArgumentParser(description="Extract and compare action, thinking, and belief blocks from responses")
    parser.add_argument("--input-files", type=Path, nargs='+', required=True, help="Input JSON files with experiment responses")
    parser.add_argument("--output-file", type=Path, required=True, help="Output JSON file for comparison results")
    parser.add_argument("--use-llm", action="store_true", help="Use LLM to analyze thinking differences when actions differ")
    parser.add_argument("--workers", type=int, default=8, help="Number of parallel workers for LLM analysis (default: 8)")
    args = parser.parse_args()
    
    all_file_responses = []
    for input_file in tqdm(args.input_files, desc="Processing files"):
        with open(input_file, "r") as f:
            raw_data = json.load(f)
            extracted = extract_responses(raw_data)
            all_file_responses.append(extracted)
    
    comparison_results = compare_responses(
        all_file_responses, 
        use_llm=args.use_llm, 
        output_file=args.output_file,
        workers=args.workers
    )
    
    with open(args.output_file, "w") as f:
        json.dump(comparison_results, f, indent=2)
    
    print(f"Comparison results written to {args.output_file}")

if __name__ == "__main__":
    main()