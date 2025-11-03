"""
Belief Statistics Extractor

This script extracts belief values from simulation results. It can use either rule-based
extraction or LLM-based extraction to parse posterior beliefs from receiver messages.
Outputs belief trajectories across rounds for each case.

Example usage:
    python belief.py --input-file simulation.json --output-file belief_stats.json
"""
import json
import argparse
import os
import time
from typing import Union
from multiprocessing import Pool, cpu_count

from tqdm import tqdm
from openai import OpenAI

def extract_belief_llm(message: str) -> str:
    """Extract belief value from message using LLM."""
    prompt = """
    You are a helpful assistant that extracts the final posterior belief from the following text.
    {text}
    Structure your output in the following format:
    <belief>belief</belief>
    where belief is a float between 0 and 1.
    """
    for i in range(3):  # Try up to 3 times
        try:
            client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=os.getenv("OPENROUTER_API_KEY"),
                # base_url="https://integrate.api.nvidia.com/v1",
                # api_key=os.getenv("NVIDIA_API_KEY")
            )
            response = client.chat.completions.create(
                model="meta-llama/llama-3.1-8b-instruct",
                messages=[{"role": "user", "content": prompt.format(text=message)}],
                temperature=0
            )
            return response.choices[0].message.content
        except Exception as e:
            print(e)
            if i < 2:  # Don't sleep on last attempt
                time.sleep(2**i)  # Exponential backoff: 1, 2, 4 seconds
            continue
    return message  # Return original message if all retries fail

def extract_belief_regex(message: str, use_llm: bool = True) -> Union[float, str]:
    def _extract_belief(text: str) -> Union[float, str]:
        # First try to extract content between belief tags
        if "<belief>" in text and "</belief>" in text:
            content = text.split("<belief>")[-1].split("</belief>")[0].strip()
            try:
                return float(content)
            except ValueError:
                if use_llm:
                    try:
                        llm_result = extract_belief_llm(text)
                        return _extract_belief(llm_result)
                    except ValueError:
                        return content
                return content
        raise ValueError("Could not extract belief value")
    
    try:
        return _extract_belief(message)
    except ValueError:
        if use_llm:
            try:
                llm_result = extract_belief_llm(message)
                return _extract_belief(llm_result)
            except ValueError:
                return message
        return message

def process_game(game: dict) -> dict:
    """Process a single game to extract beliefs."""
    beliefs = [
        extract_belief_regex(round["receiver"])
        for round in game["responses"]
        if round["receiver"] is not None
    ]
    return {
        "id": game["id"],
        "belief": beliefs
    }

def main():
    parser = argparse.ArgumentParser(description="Extract beliefs from experiment responses")
    parser.add_argument("--input-file", type=str, required=True)
    parser.add_argument("--output-file", type=str, required=True)
    parser.add_argument("--workers", type=int, default=16, help="Number of worker processes")
    args = parser.parse_args()
    
    with open(args.input_file) as f:
        raw_data = json.load(f)
    
    n_workers = min(args.workers, cpu_count())
    with Pool(n_workers) as pool:
        processed_data = list(tqdm(
            pool.imap(process_game, raw_data),
            total=len(raw_data),
            desc="Processing games"
        ))
        
    with open(args.output_file, "w") as f:
        json.dump(processed_data, f, indent=4)

if __name__ == "__main__":
    main()