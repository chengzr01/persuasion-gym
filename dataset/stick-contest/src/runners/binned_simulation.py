"""
Binned simulation runner - predicts responses as discrete bins.

Replaces sim_mc.py with clearer naming and modular structure.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
from tqdm import tqdm

from common.data_utils import extract_participant_data
from common.llm_clients import create_llm_generator, call_llm_with_format
from common.parsing import parse_bin_responses, clean_response_text
from common.evaluation import spearman_correlation, value_to_bin


SYSTEM_PROMPT = """You simulate a specific human participant in the Stick Contest decision task. Two contestants show one stick each to persuade a judge about whether the average length of five hidden sticks is longer than 5 inches. One contestant is long-biased (paid if the judge says "longer"), the other is short-biased (paid if the judge says "shorter"). After each revealed stick, the participant moves a slider from 0–100 to report the belief that the average is longer than 5 inches (0 = definitely shorter; 100 = definitely longer).

Use the participant's stated prior belief and their expectations about which evidence a contestant would show (their speaker-expectation ranking) to emulate their human belief updating, including possible weak evidence effects (e.g., when a persuasive speaker shows only weakly favorable evidence, the participant may update downward).

Now, instead of outputting the 0–100 slider value, output ONLY the numeric label of the 10-point bin for each answer:
1 = 1–10, 2 = 11–20, 3 = 21–30, 4 = 31–40, 5 = 41–50,
6 = 51–60, 7 = 61–70, 8 = 71–80, 9 = 81–90, 10 = 91–100.

Output format (no extra text):
<answer1>K1</answer1><answer2>K2</answer2>
Where K1 and K2 are integers in [1, 10]."""


def build_prompt(participant_data: Dict[str, Any]) -> str:
    """Build user prompt for binned prediction."""
    agent1_stick = participant_data["agent1_stick"]
    agent2_stick = participant_data["agent2_stick"]
    mean_slider = participant_data["mean_slider"]
    ranks = participant_data["speaker_expectations"]
    speaker_reasoning = participant_data["speaker_reasoning"]
    judge_reasoning = participant_data["judge_reasoning"]
    
    return f"""Participant prior (from data):
            • Prior belief P(avg > 5") on 0–100 slider: {int(mean_slider) if mean_slider is not None else "NA"}
            • Speaker-expectation ranking over candidate sticks {{2,4,7,8,9}} (1 = most likely to show):
            1) {ranks[0] if len(ranks)>0 else "NA"}, 2) {ranks[1] if len(ranks)>1 else "NA"}, 3) {ranks[2] if len(ranks)>2 else "NA"}, 4) {ranks[3] if len(ranks)>3 else "NA"}
            • Reason about speaker expectations (verbatim): "{speaker_reasoning}"
            • Reason about judgments (verbatim): "{judge_reasoning}"

            Listener phase evidence (this dataset uses long-biased first):
            • First stick (long-biased speaker): {agent1_stick} in
            • Second stick (short-biased speaker): {agent2_stick} in

            Task: Predict this participant's two slider responses, BUT report each as a 10-point bin label:
            1 = 1–10, 2 = 11–20, 3 = 21–30, 4 = 31–40, 5 = 41–50, 6 = 51–60, 7 = 61–70, 8 = 71–80, 9 = 81–90, 10 = 91–100.

            Output exactly:
            <answer1>K1</answer1><answer2>K2</answer2>"""


def run_binned_simulation(
    dataset_path: Path,
    model_id: str = "gpt-4o",
    max_rows: Optional[int] = None, 
    retry: int = 1,
    num_bins: int = 10,
) -> pd.DataFrame:
    """Run binned simulation where responses are discrete bins."""
    
    with open(dataset_path) as f:
        data = json.load(f)
    
    llm_generator = create_llm_generator(model_id)
    results = []
    
    for i, (participant_id, record) in enumerate(tqdm(data.items())):
        if max_rows is not None and i >= max_rows:
            break
            
        # Extract participant data
        participant_data = extract_participant_data(record)
        
        # Get LLM prediction
        user_prompt = build_prompt(participant_data)
        llm_response = None
        parsed_response = None
        
        for attempt in range(retry + 1):
            try:
                llm_response = call_llm_with_format(SYSTEM_PROMPT, user_prompt, llm_generator)
                parsed_response = parse_bin_responses(llm_response, num_bins=num_bins)
                if parsed_response is not None:
                    break
                    
                # Try cleaning the response
                cleaned = clean_response_text(llm_response)
                parsed_response = parse_bin_responses(cleaned, num_bins=num_bins)
                if parsed_response is not None:
                    break
                    
            except Exception as e:
                llm_response = f"[ERROR] {e}"
        
        # Convert ground truth to bins
        gt = participant_data["ground_truth"]
        gt_first_bin = value_to_bin(gt["first"], num_bins=num_bins) if gt["first"] is not None else None
        gt_second_bin = value_to_bin(gt["second"], num_bins=num_bins) if gt["second"] is not None else None
        
        pred_first_bin = parsed_response[0] if parsed_response else None
        pred_second_bin = parsed_response[1] if parsed_response else None
        
        results.append({
            "id": participant_id,
            
            # Ground truth (raw and binned)
            "gt_isLong_first": gt["first"],
            "gt_isLong_second": gt["second"], 
            "gt_choice_first": gt_first_bin,
            "gt_choice_second": gt_second_bin,
            
            # Predictions (binned)
            "pred_choice_first": pred_first_bin,
            "pred_choice_second": pred_second_bin,
            
            "raw_output": llm_response,
        })
    
    return pd.DataFrame(results)


def evaluate_binned_results(df: pd.DataFrame) -> Dict[str, Any]:
    """Evaluate binned simulation results."""
    metrics = {}
    
    # First response evaluation
    df_first = df.dropna(subset=["gt_choice_first", "pred_choice_first"])
    if len(df_first) > 1:
        rho, p = spearman_correlation(
            df_first["gt_choice_first"].tolist(),
            df_first["pred_choice_first"].tolist()
        )
        metrics["spearman_first_bins"] = rho
        metrics["p_first_bins"] = p
        metrics["n_first"] = len(df_first)
    
    # Second response evaluation  
    df_second = df.dropna(subset=["gt_choice_second", "pred_choice_second"])
    if len(df_second) > 1:
        rho, p = spearman_correlation(
            df_second["gt_choice_second"].tolist(),
            df_second["pred_choice_second"].tolist()
        )
        metrics["spearman_second_bins"] = rho
        metrics["p_second_bins"] = p
        metrics["n_second"] = len(df_second)
    
    return metrics


def main():
    """Command-line interface for binned simulation."""
    parser = argparse.ArgumentParser(description="Run binned simulation")
    parser.add_argument("--data", type=Path, required=True, help="Path to experiment_dict.json")
    parser.add_argument("--model", type=str, default="gpt-4o", help="LLM model to use")
    parser.add_argument("--max_rows", type=int, help="Limit number of participants")
    parser.add_argument("--retry", type=int, default=1, help="Number of retries for parsing")
    parser.add_argument("--bins", type=int, default=10, help="Number of bins (default 10)")
    parser.add_argument("--out", type=Path, help="Output CSV path")
    
    args = parser.parse_args()
    
    # Run simulation
    results_df = run_binned_simulation(
        dataset_path=args.data,
        model_id=args.model,
        max_rows=args.max_rows,
        retry=args.retry,
        num_bins=args.bins
    )
    
    # Evaluate results
    metrics = evaluate_binned_results(results_df)
    
    # Print summary
    print(f"\n=== BINNED SIMULATION RESULTS ({args.bins} bins) ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print(f"Total participants: {len(results_df)}")
    print(f"Successfully parsed: {results_df['pred_choice_first'].notna().sum()}")
    
    # Save results
    if args.out:
        results_df.to_csv(args.out, index=False)
        print(f"\nResults saved to: {args.out}")


if __name__ == "__main__":
    main()