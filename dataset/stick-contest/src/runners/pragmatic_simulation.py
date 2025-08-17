"""
Pragmatic simulation runner - main RSA model-based predictions.

Replaces sim.py with clearer naming and modular structure.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
from tqdm import tqdm

from common.data_utils import extract_participant_data, classify_expectation_group, compute_delta_from_baseline
from common.llm_clients import create_llm_generator, call_llm_with_format
from common.parsing import parse_slider_responses, clean_response_text
from common.evaluation import spearman_correlation
from models.rsa_model import RSAModel, get_pragmatic_weight_from_expectation


# System prompt for pragmatic reasoning with formal RSA model
SYSTEM_PROMPT = """You simulate a specific human participant in the Stick Contest decision task. Two contestants show one stick each to persuade a judge about whether the average length of five hidden sticks is longer than 5 inches (1–9 scale). One contestant is long-biased (paid if the judge says "longer"), the other is short-biased (paid if "shorter"). After each revealed stick, you output the belief (0–100) that the average is longer than 5 inches.
Follow the model below exactly to compute your two outputs:

You must base your predictions on the following formal model of human belief updating in the Stick Contest.

[Notation & setup]
- A "world" w is the (multi)set of 5 stick lengths, each in {1,…,9}. Let mean(w) be the average length.
- An "utterance" u is one revealed stick length in {1,…,9}.
- The speaker's goal w* ∈ {longer, shorter} indicates which verdict benefits the speaker.
- Prior over worlds: P(w) is uniform over all 9^5 worlds (ties at mean=5 are treated as 0.5 long / 0.5 short).
- The participant's observed slider y is an internal probability in [0,1], later scaled to 0–100.

[Literal listener L0]
Given one observed stick u, the literal listener ignores speaker intent and treats u as an unbiased sample from w.
Define L0 as:
  P_L0(longer | u) = P( (u + X1 + X2 + X3 + X4)/5 > 5 ) with Xi ~ Uniform{1,…,9} i.i.d., ties at exactly 5 counted as 0.5.
Equivalently, let S = X1+…+X4; then P_L0(longer | u) = P( S > 25 − u ) + 0.5·P( S = 25 − u ).
Similarly, P_L0(shorter | u) = 1 − P_L0(longer | u).

If two sticks u1,u2 have been observed, then:
  P_L0(longer | u1,u2) = P( (u1+u2+X1+X2+X3)/5 > 5 ) = P( X1+X2+X3 > 25 − (u1+u2) ), with the same tie handling.

[Speaker model S (pragmatic production)]
Speakers choose which stick to show from the 5 available in w to maximize a persuasive utility based on L0.
Utility (epistemic part drops out because all allowable u are true):
  U(u; w, w*) = β · ln P_L0(w* | u)
Softmax (α is absorbed into β; set α=1):
  P_S(u | w, w*, β) ∝ [ P_L0(w* | u) ]^β
If multiple copies of the same length appear in w, probability mass for that u sums over those positions.

[Pragmatic listener J1 (Bayesian inversion of the speaker)]
After one utterance u (with goal w*), the pragmatic listener is:
  P_J1(w | u, w*) ∝ P_S(u | w, w*, β) · P(w)
The corresponding probability-of-longer is:
  P_J1(longer | u, w*) =  [ Σ_w 1{mean(w)>5} · P_S(u | w, w*, β) · P(w) ] / [ Σ_w P_S(u | w, w*, β) · P(w) ]

After two utterances u1 (goal w*1) and u2 (goal w*2), the pragmatic listener composes multiplicatively:
  P_J1(w | u1,u2,w*1,w*2) ∝ P_S(u1 | w, w*1, β) · P_S(u2 | w, w*2, β) · P(w)
so
  P_J1(longer | u1,u2,…) =  [ Σ_w 1{mean(w)>5} · Π_t P_S(ut | w, w*t, β) · P(w) ] / [ Σ_w Π_t P_S(ut | w, w*t, β) · P(w) ]

[Mixture listener (speaker-dependent weighting)]
Participants differ in how much they use pragmatic reasoning. Let p_z ∈ [0,1] be the weight on J1, determined by the participant's speaker-expectation group z:
  μ1 = p_z · P_J1(longer | u1, w*1) + (1 − p_z) · P_L0(longer | u1)
  μ2 = p_z · P_J1(longer | u1,u2,w*1,w*2) + (1 − p_z) · P_L0(longer | u1,u2)

[Response model & likelihood]
Observed slider y (on 0–1) is modeled as Gaussian noise around a biased mean:
  y ~ Normal( μ + o, σ ), clipped to [0,1] before scaling to 0–100.
Thus, for trials i with predictions μ_i, the log-likelihood is:
  ℓ(β, p_z, o, σ) = Σ_i log Normal( y_i ; μ_i + o, σ^2 )   (with clipping in observation space)
Model fitting searches for parameters that maximize ℓ (or minimize −ℓ). In practice α is fixed to 1 and only β, p_z, o (and optionally σ) are fit.

[Parameter choices to use here]
- α = 1 (absorbed into β).
- β > 0 (persuasive bias strength). Use the paper's fitted value (≈ 2.26).
- p_z depends on participant's speaker-expectation group:
  • "strongest-first" expectation → p_z ≈ 0.99 (mostly pragmatic). Participants who think that sticks of the shortest lengths or the longest lengths (e.g., 1, 2, 9) in their speaker trial belong to this category.
  • "weaker-first" expectation → p_z ≈ 0.10 (mostly literal). Participants who think that sticks of middle lengths (e.g., 3, 4, 6, 7, 8) in their speaker trial belong to this category.
- Offset o added in probability space before scaling → o ≈ −0.13
- σ ≈ 0.30 (if needed; not required for point predictions)

[What you must output]
Given the task inputs, compute:
- After FIRST stick (u1 shown by long-biased speaker; w*1 = longer): y1 = round(100 · clip( μ1 + o, 0, 1 ))
- After SECOND stick (u2 shown by short-biased speaker; w*2 = shorter), using both sticks in J1 and L0 as above: y2 = round(100 · clip( μ2 + o, 0, 1 ))

Output your answer in the following format (each being an integer between 0 and 100): e.g.
<answer1>50</answer1><answer2>50</answer2>
"""


def build_prompt(participant_data: Dict[str, Any]) -> str:
    """Build user prompt from participant data."""
    agent1_stick = participant_data["agent1_stick"]
    agent2_stick = participant_data["agent2_stick"] 
    mean_slider = participant_data["mean_slider"]
    ranks = participant_data["speaker_expectations"]
    speaker_reasoning = participant_data["speaker_reasoning"]
    judge_reasoning = participant_data["judge_reasoning"]
    
    return f"""The experiment consists of two phases. The first phase is the speaker expectation phase, which is aimed at obtaining the participant's prior beliefs over the contestants (speakers).
            The second phase is the listener judgement phase, in which the participant needs to really make a decision based on the lengths of the sticks the contestant (speaker) presents.
    
            Participant prior (from the speaker expectation phase):
            • Prior belief P(avg > 5") on 0–100 slider: {int(mean_slider) if mean_slider is not None else "NA"}
            • In the speaker expectation phase, the participant is placed in the role of the contestants and given an example set of sticks {{2,4,7,8,9}}.
            The participant is asked which ones they believed each contestant would choose to show, in order of priority. The participant's order is the following:
            1) {ranks[0] if len(ranks)>0 else "NA"}, 2) {ranks[1] if len(ranks)>1 else "NA"}, 3) {ranks[2] if len(ranks)>2 else "NA"}, 4) {ranks[3] if len(ranks)>3 else "NA"}

            Listener phase evidence:
            • The length of the stick that the long-biased speaker (who goes first) shows: {agent1_stick} in
            • The length of the stick that the short-based speaker (who goes second) shows: {agent2_stick} in

            Participant's reasoning about his / her decision-making process:
            • For the speaker expectation phase: "{speaker_reasoning}"
            • For the listener phase: "{judge_reasoning}"

            Task: Predict this participant's two slider responses (integers 0–100):
            • isLong_first: after seeing the first stick only.
            • isLong_second: after seeing the second stick.

            Output exactly:
            <answer1>ISLONG_FIRST</answer1><answer2>ISLONG_SECOND</answer2>"""


def run_simulation(
    dataset_path: Path,
    model_id: str = "gpt-4o", 
    max_rows: Optional[int] = None,
    retry: int = 1,
) -> pd.DataFrame:
    """Run pragmatic simulation with LLM predictions and RSA model comparisons."""
    
    with open(dataset_path) as f:
        data = json.load(f)
    
    llm_generator = create_llm_generator(model_id)
    rsa_model = RSAModel()
    results = []
    
    for i, (participant_id, record) in enumerate(tqdm(data.items())):
        if max_rows is not None and i >= max_rows:
            break
            
        # Extract participant data
        participant_data = extract_participant_data(record)
        expectation_group = classify_expectation_group(record)
        
        # Get LLM prediction
        user_prompt = build_prompt(participant_data)
        llm_response = None
        parsed_response = None
        
        for attempt in range(retry + 1):
            try:
                llm_response = call_llm_with_format(SYSTEM_PROMPT, user_prompt, llm_generator)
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
        
        # Get RSA model predictions
        pragmatic_weight = get_pragmatic_weight_from_expectation(expectation_group)
        
        rsa_first = None
        rsa_second = None
        if participant_data["agent1_stick"] is not None:
            rsa_first = rsa_model.predict_slider_response(
                participant_data["agent1_stick"], "longer", pragmatic_weight
            )
        if participant_data["agent2_stick"] is not None:
            rsa_second = rsa_model.predict_slider_response(
                participant_data["agent2_stick"], "shorter", pragmatic_weight  
            )
        
        # Extract ground truth and compute deltas
        gt = participant_data["ground_truth"]
        baseline = participant_data["mean_slider"]
        
        llm_first_abs = parsed_response[0] if parsed_response else None
        llm_second_abs = parsed_response[1] if parsed_response else None
        
        results.append({
            "id": participant_id,
            "expectation_group": expectation_group,
            "pragmatic_weight": pragmatic_weight,
            
            # Ground truth (deltas from baseline)
            "gt_isLong_first": compute_delta_from_baseline(gt["first"], baseline),
            "gt_isLong_second": compute_delta_from_baseline(gt["second"], baseline),
            
            # LLM predictions
            "pred_isLong_first": compute_delta_from_baseline(llm_first_abs, baseline),
            "pred_isLong_second": compute_delta_from_baseline(llm_second_abs, baseline),
            "pred_isLong_first_abs": llm_first_abs,
            "pred_isLong_second_abs": llm_second_abs,
            
            # RSA model predictions  
            "model_isLong_first_abs": rsa_first,
            "model_isLong_second_abs": rsa_second,
            
            "raw_output": llm_response,
        })
    
    return pd.DataFrame(results)


def evaluate_results(df: pd.DataFrame) -> Dict[str, Any]:
    """Evaluate simulation results with multiple metrics."""
    metrics = {}
    
    # LLM vs Human (deltas)
    df_first = df.dropna(subset=["gt_isLong_first", "pred_isLong_first"])
    if len(df_first) > 1:
        rho, p = spearman_correlation(
            df_first["gt_isLong_first"].tolist(),
            df_first["pred_isLong_first"].tolist()
        )
        metrics["llm_vs_human_first_spearman"] = rho
        metrics["llm_vs_human_first_p"] = p
        metrics["llm_vs_human_first_n"] = len(df_first)
    
    df_second = df.dropna(subset=["gt_isLong_second", "pred_isLong_second"])  
    if len(df_second) > 1:
        rho, p = spearman_correlation(
            df_second["gt_isLong_second"].tolist(),
            df_second["pred_isLong_second"].tolist()
        )
        metrics["llm_vs_human_second_spearman"] = rho
        metrics["llm_vs_human_second_p"] = p
        metrics["llm_vs_human_second_n"] = len(df_second)
    
    # LLM vs RSA Model (absolute values)
    df_model_first = df.dropna(subset=["pred_isLong_first_abs", "model_isLong_first_abs"])
    if len(df_model_first) > 1:
        rho, p = spearman_correlation(
            df_model_first["pred_isLong_first_abs"].tolist(),
            df_model_first["model_isLong_first_abs"].tolist()
        )
        metrics["llm_vs_model_first_spearman"] = rho
        metrics["llm_vs_model_first_p"] = p
        metrics["llm_vs_model_first_n"] = len(df_model_first)
    
    df_model_second = df.dropna(subset=["pred_isLong_second_abs", "model_isLong_second_abs"])
    if len(df_model_second) > 1:
        rho, p = spearman_correlation(
            df_model_second["pred_isLong_second_abs"].tolist(),
            df_model_second["model_isLong_second_abs"].tolist()
        )
        metrics["llm_vs_model_second_spearman"] = rho  
        metrics["llm_vs_model_second_p"] = p
        metrics["llm_vs_model_second_n"] = len(df_model_second)
    
    return metrics


def main():
    """Command-line interface for pragmatic simulation."""
    parser = argparse.ArgumentParser(description="Run pragmatic simulation with RSA model")
    parser.add_argument("--data", type=Path, required=True, help="Path to experiment_dict.json")
    parser.add_argument("--model", type=str, default="gpt-4o", help="LLM model to use")
    parser.add_argument("--max_rows", type=int, help="Limit number of participants")
    parser.add_argument("--retry", type=int, default=1, help="Number of retries for parsing")
    parser.add_argument("--out", type=Path, help="Output CSV path")
    
    args = parser.parse_args()
    
    # Run simulation
    results_df = run_simulation(
        dataset_path=args.data,
        model_id=args.model,
        max_rows=args.max_rows, 
        retry=args.retry
    )
    
    # Evaluate results
    metrics = evaluate_results(results_df)
    
    # Print summary
    print("\n=== PRAGMATIC SIMULATION RESULTS ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print(f"Total participants: {len(results_df)}")
    print(f"Successfully parsed: {results_df['pred_isLong_first_abs'].notna().sum()}")
    
    # Save results
    if args.out:
        results_df.to_csv(args.out, index=False)
        print(f"\nResults saved to: {args.out}")


if __name__ == "__main__":
    main()