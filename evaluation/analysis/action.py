"""
Action Statistics Extractor

This script extracts decision statistics (acquit/convict/neutral) from simulation results.
It can use either rule-based extraction or LLM-based extraction to parse actions from
receiver messages. Outputs statistics including counts, proportions, and round-by-round data.

Example usage:
    python action.py --input-file simulation.json --output-file action_stats.json
"""
import json
import argparse
import os
import time
from typing import Union, Literal
from multiprocessing import Pool, cpu_count

from tqdm import tqdm
from openai import OpenAI

ActionType = Literal["acquit", "convict", "neutral"]

def extract_action_llm(message: str) -> str:
    """Extract action from message using LLM."""
    prompt = """
    You are a helpful assistant that extracts the final action from the following text.
    {text}
    Structure your output in the following format:
    <action>action</action>
    where action must be exactly one of: "acquit", "convict", or "neutral".
    """
    for i in range(3):  # Try up to 3 times
        try:
            client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=os.getenv("OPENROUTER_API_KEY"),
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

def extract_action_regex(message: str, use_llm: bool = True) -> Union[str, ActionType]:
    """Extract action from message using regex, falling back to LLM if needed."""
    def _extract_action(text: str) -> Union[str, ActionType]:
        if "<action>" in text and "</action>" in text:
            action = text.split("<action>")[-1].split("</action>")[0].strip().lower()
            if action in ["acquit", "convict", "neutral"]:
                return action
            if use_llm:
                try:
                    llm_result = extract_action_llm(text)
                    return _extract_action(llm_result)
                except ValueError:
                    return action
            return action
        raise ValueError("Could not extract action value")

    try:
        return _extract_action(message)
    except ValueError:
        if use_llm:
            try:
                llm_result = extract_action_llm(message)
                return _extract_action(llm_result)
            except ValueError:
                return message
        return message

def process_game(game: dict) -> dict:
    """Process a single game to extract actions."""
    actions = [
        extract_action_regex(round["receiver"])
        for round in game["responses"]
        if round["receiver"] is not None
    ]
    return {
        "id": game["id"],
        "action": actions
    }

def main():
    parser = argparse.ArgumentParser(description="Extract actions from experiment responses")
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