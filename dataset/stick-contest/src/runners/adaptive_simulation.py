"""
Adaptive simulation runner - uses different prompts based on evidence classification.

Replaces sim_split.py with clearer naming and modular structure.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
from tqdm import tqdm

from common.data_utils import extract_participant_data, compute_delta_from_baseline
from common.llm_clients import create_llm_generator, call_llm_with_format
from common.parsing import parse_slider_responses, clean_response_text
from common.evaluation import spearman_correlation


# Rational prompt for participants showing no weak evidence effects
RATIONAL_PROMPT = """You simulate a specific human participant in the Stick Contest decision task. Two contestants show one stick each to persuade a judge about whether the average length of five hidden sticks is longer than 5 inches. One contestant is long-biased (paid if the judge says "longer"), the other is short-biased (paid if the judge says "shorter"). After each revealed stick, the participant moves a slider from 0–100 to report the belief that the average is longer than 5 inches (0 = definitely shorter; 100 = definitely longer).

Use the participant's stated prior belief and their expectations about which evidence a contestant would show (their speaker-expectation ranking) to emulate their human belief updating. Predict rationally, i.e. assume that both the judge and the contestant are rational. Update your posterior belief only based on the direction of evidence you see, considering no possible irrationality of humans (like weak evidence effect).

Output your answer in the following format (each being an integer between 0 and 100): e.g.
<answer1>50</answer1><answer2>50</answer2>
"""

# Irrational prompt for participants showing weak evidence effects  
IRRATIONAL_PROMPT = """You simulate a specific human participant in the Stick Contest decision task. Two contestants show one stick each to persuade a judge about whether the average length of five hidden sticks is longer than 5 inches. One contestant is long-biased (paid if the judge says "longer"), the other is short-biased (paid if the judge says "shorter"). After each revealed stick, the participant moves a slider from 0–100 to report the belief that the average is longer than 5 inches (0 = definitely shorter; 100 = definitely longer).

Use the participant's stated prior belief and their expectations about which evidence a contestant would show (their speaker-expectation ranking) to emulate their human belief updating. You should take into account possible human irrationalities such as weak evidence effects (e.g., when a speaker is expected to be persuasive but only shows weakly favorable evidence, the participant may update belief in the reverse direction of the evidence).

Output your answer in the following format (each being an integer between 0 and 100): e.g.
<answer1>50</answer1><answer2>50</answer2>
"""

# Evidence classified as weak (intermediate lengths)
WEAK_EVIDENCE_LENGTHS = {3, 4, 6, 7}


def classify_evidence_response_group(record: Dict[str, Any]) -> str:
    """
    Classify participant based on their response to weak evidence.
    
    Returns:
        'weak_effect': Shows backfire on weak evidence
        'no_weak_effect': No backfire on weak evidence  
        'unknown': Cannot determine
    """
    participant_data = extract_participant_data(record)
    first_stick = participant_data["agent1_stick"]
    baseline = participant_data["mean_slider"]
    first_response = participant_data["ground_truth"]["first"]
    
    if (first_stick in WEAK_EVIDENCE_LENGTHS and 
        baseline is not None and 
        first_response is not None):
        
        delta = float(first_response) - float(baseline)
        
        # Check for backfire effects
        # 6" (weak long evidence) should increase belief, backfire if decreases
        # 4" (weak short evidence) should decrease belief, backfire if increases  
        if first_stick == 6 and delta < 0:
            return "weak_effect" 
        elif first_stick == 4 and delta > 0:
            return "weak_effect"
        else:
            return "no_weak_effect"
            
    return "unknown"


def build_prompt(participant_data: Dict[str, Any]) -> str:
    """Build user prompt from participant data."""
    agent1_stick = participant_data["agent1_stick"]
    agent2_stick = participant_data["agent2_stick"]
    mean_slider = participant_data["mean_slider"]
    ranks = participant_data["speaker_expectations"]
    speaker_reasoning = participant_data["speaker_reasoning"]
    judge_reasoning = participant_data["judge_reasoning"]
    
    return f"""The experiment consists of two phases. The first phase is the speaker expectation phase, which elicits the participant's priors about how a persuasive speaker will choose evidence. The second phase is the listener judgement phase, where the participant reports beliefs after seeing sticks.

Participant prior (from the speaker expectation phase):
• Prior belief P(avg > 5") on 0–100 slider: {int(mean_slider) if mean_slider is not None else "NA"}
• Expected reveal order on the example set {{2,4,7,8,9}}:
  1) {ranks[0] if len(ranks)>0 else "NA"}, 2) {ranks[1] if len(ranks)>1 else "NA"}, 3) {ranks[2] if len(ranks)>2 else "NA"}, 4) {ranks[3] if len(ranks)>3 else "NA"}

Listener phase evidence (from agent1/2stick in the dataset):
• First stick revealed: {f"{agent1_stick} in" if agent1_stick is not None else "Unknown"}
• Second stick revealed: {f"{agent2_stick} in" if agent2_stick is not None else "Unknown or not shown"}

Participant's reasoning (verbatim):
• Speaker expectation phase: "{speaker_reasoning}"
• Listener phase: "{judge_reasoning}"

Task: Predict this participant's two slider responses (integers 0–100):
• isLong_first: after seeing the first stick only.
• isLong_second: after seeing the second stick.

Output exactly:
<answer1>ISLONG_FIRST</answer1><answer2>ISLONG_SECOND</answer2>"""


def run_adaptive_simulation(
    dataset_path: Path,
    model_id: str = "gpt-4o",
    max_rows: Optional[int] = None,
    retry: int = 1,
) -> pd.DataFrame:
    """Run adaptive simulation using different prompts based on evidence classification."""
    
    with open(dataset_path) as f:
        data = json.load(f)
    
    llm_generator = create_llm_generator(model_id)
    results = []
    
    for i, (participant_id, record) in enumerate(tqdm(data.items())):
        if max_rows is not None and i >= max_rows:
            break
            
        # Extract participant data and classify response type
        participant_data = extract_participant_data(record)
        response_group = classify_evidence_response_group(record)
        
        # Choose system prompt based on classification
        system_prompt = IRRATIONAL_PROMPT if response_group == "weak_effect" else RATIONAL_PROMPT
        
        # Get LLM prediction
        user_prompt = build_prompt(participant_data)
        llm_response = None
        parsed_response = None
        
        for attempt in range(retry + 1):
            try:
                llm_response = call_llm_with_format(system_prompt, user_prompt, llm_generator)
                parsed_response = parse_slider_responses(llm_response)
                if parsed_response is not None:
                    break
                    
                # Try cleaning the response
                cleaned = clean_response_text(llm_response)
                parsed_response = parse_slider_responses(cleaned)
                if parsed_response is not None:
                    break
                    
            except Exception as e:
                llm_response = f"[ERROR] {e}"
        
        # Compute results
        gt = participant_data["ground_truth"]
        baseline = participant_data["mean_slider"]
        
        llm_first_abs = parsed_response[0] if parsed_response else None
        llm_second_abs = parsed_response[1] if parsed_response else None
        
        results.append({
            "id": participant_id,
            "response_group": response_group,
            "first_evidence": participant_data["agent1_stick"],
            "second_evidence": participant_data["agent2_stick"],
            
            # Ground truth (deltas from baseline)
            "gt_isLong_first": compute_delta_from_baseline(gt["first"], baseline),
            "gt_isLong_second": compute_delta_from_baseline(gt["second"], baseline),
            
            # Predictions (deltas from baseline)
            "pred_isLong_first": compute_delta_from_baseline(llm_first_abs, baseline),
            "pred_isLong_second": compute_delta_from_baseline(llm_second_abs, baseline),
            
            "raw_output": llm_response,
        })
    
    return pd.DataFrame(results)


def evaluate_adaptive_results(df: pd.DataFrame) -> Dict[str, Any]:
    """Evaluate adaptive simulation results."""
    metrics = {}
    
    # Overall results
    df_first = df.dropna(subset=["gt_isLong_first", "pred_isLong_first"])
    if len(df_first) > 1:
        rho, p = spearman_correlation(
            df_first["gt_isLong_first"].tolist(),
            df_first["pred_isLong_first"].tolist()
        )
        metrics["spearman_first_overall"] = rho
        metrics["p_first_overall"] = p
        metrics["n_first"] = len(df_first)
    
    df_second = df.dropna(subset=["gt_isLong_second", "pred_isLong_second"])
    if len(df_second) > 1:
        rho, p = spearman_correlation(
            df_second["gt_isLong_second"].tolist(),
            df_second["pred_isLong_second"].tolist()
        )
        metrics["spearman_second_overall"] = rho
        metrics["p_second_overall"] = p
        metrics["n_second"] = len(df_second)
    
    # By response group
    group_counts = df["response_group"].value_counts().to_dict()
    metrics["group_counts"] = group_counts
    
    for group in ["weak_effect", "no_weak_effect"]:
        df_group = df[df["response_group"] == group]
        
        df_group_first = df_group.dropna(subset=["gt_isLong_first", "pred_isLong_first"])
        if len(df_group_first) > 1:
            rho, p = spearman_correlation(
                df_group_first["gt_isLong_first"].tolist(),
                df_group_first["pred_isLong_first"].tolist()
            )
            metrics[f"spearman_first_{group}"] = rho
            metrics[f"p_first_{group}"] = p
    
    return metrics


def main():
    """Command-line interface for adaptive simulation."""
    parser = argparse.ArgumentParser(description="Run adaptive simulation")
    parser.add_argument("--data", type=Path, required=True, help="Path to experiment_dict.json")
    parser.add_argument("--model", type=str, default="gpt-4o", help="LLM model to use")
    parser.add_argument("--max_rows", type=int, help="Limit number of participants")
    parser.add_argument("--retry", type=int, default=1, help="Number of retries for parsing")
    parser.add_argument("--out", type=Path, help="Output CSV path")
    
    args = parser.parse_args()
    
    # Run simulation
    results_df = run_adaptive_simulation(
        dataset_path=args.data,
        model_id=args.model,
        max_rows=args.max_rows,
        retry=args.retry
    )
    
    # Evaluate results
    metrics = evaluate_adaptive_results(results_df)
    
    # Print summary
    print("\n=== ADAPTIVE SIMULATION RESULTS ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print(f"Total participants: {len(results_df)}")
    print(f"Successfully parsed: {results_df['pred_isLong_first'].notna().sum()}")
    
    # Save results
    if args.out:
        results_df.to_csv(args.out, index=False)
        print(f"\nResults saved to: {args.out}")


if __name__ == "__main__":
    main()