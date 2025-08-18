"""
Prediction processor - process and evaluate existing prediction CSVs.

Replaces pred_csv.py with clearer naming and modular structure.
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import pandas as pd

from common.data_utils import extract_participant_data, compute_delta_from_baseline, classify_expectation_group
from common.parsing import parse_slider_responses
from common.evaluation import spearman_correlation
from models.rsa_model import RSAModel, get_pragmatic_weight_from_expectation


def load_prediction_csvs(csv_paths: str) -> pd.DataFrame:
    """
    Load and consolidate multiple prediction CSV files.
    
    Args:
        csv_paths: Comma-separated paths to CSV files
        
    Returns:
        Consolidated DataFrame indexed by participant ID
    """
    paths = [p.strip() for p in csv_paths.split(",") if p.strip()]
    dataframes = []
    
    for path in paths:
        try:
            df = pd.read_csv(path)
        except Exception as e:
            raise RuntimeError(f"Failed to read CSV '{path}': {e}")
            
        if "id" not in df.columns:
            raise RuntimeError(f"CSV '{path}' missing required 'id' column")
            
        df["id"] = df["id"].astype(str)
        dataframes.append(df)
    
    if not dataframes:
        raise RuntimeError("No valid prediction CSVs provided")
    
    # Concatenate and keep latest duplicate
    combined_df = pd.concat(dataframes, ignore_index=True)
    combined_df = combined_df.drop_duplicates(subset=["id"], keep="last")
    
    return combined_df.set_index("id")


def extract_predictions_from_csv_row(
    row: Dict[str, Any], 
    baseline: Optional[float]
) -> Tuple[Optional[int], Optional[int], Optional[str]]:
    """
    Extract absolute predictions from CSV row.
    
    Tries multiple strategies:
    1. Direct absolute columns (pred_isLong_*_abs)
    2. Delta columns + baseline  
    3. Parse raw_output
    
    Returns:
        Tuple of (first_prediction, second_prediction, raw_output)
    """
    raw_output = row.get("raw_output")
    
    # Strategy 1: Direct absolute columns
    first_abs = row.get("pred_isLong_first_abs")
    second_abs = row.get("pred_isLong_second_abs")
    
    if first_abs is not None and second_abs is not None:
        try:
            first = max(0, min(100, int(round(float(first_abs)))))
            second = max(0, min(100, int(round(float(second_abs)))))
            return first, second, raw_output
        except (ValueError, TypeError):
            pass
    
    # Strategy 2: Delta columns + baseline
    first_delta = row.get("pred_isLong_first")
    second_delta = row.get("pred_isLong_second")
    
    if first_delta is not None and second_delta is not None and baseline is not None:
        try:
            first = max(0, min(100, int(round(float(first_delta) + float(baseline)))))
            second = max(0, min(100, int(round(float(second_delta) + float(baseline)))))
            return first, second, raw_output
        except (ValueError, TypeError):
            pass
    
    # Strategy 3: Parse raw output
    if raw_output:
        parsed = parse_slider_responses(str(raw_output))
        if parsed:
            return parsed[0], parsed[1], raw_output
    
    return None, None, raw_output


def process_predictions(
    dataset_path: Path,
    prediction_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    Process predictions and compute RSA model comparisons.
    
    Args:
        dataset_path: Path to experiment data
        prediction_df: DataFrame with predictions (if None, uses empty predictions)
        
    Returns:
        Processed results DataFrame
    """
    with open(dataset_path) as f:
        data = json.load(f)
    
    rsa_model = RSAModel()
    results = []
    
    for participant_id, record in data.items():
        # Extract participant data
        participant_data = extract_participant_data(record)
        expectation_group = classify_expectation_group(record)
        baseline = participant_data["mean_slider"]
        
        # Extract predictions from CSV if available
        pred_first_abs = None
        pred_second_abs = None
        raw_output = None
        
        if prediction_df is not None:
            csv_row = prediction_df.to_dict("index").get(str(participant_id), {})
            pred_first_abs, pred_second_abs, raw_output = extract_predictions_from_csv_row(csv_row, baseline)
        
        # Compute RSA model predictions
        pragmatic_weight = get_pragmatic_weight_from_expectation(expectation_group)
        
        rsa_first_abs = None
        rsa_second_abs = None
        
        if participant_data["agent1_stick"] is not None:
            rsa_first_abs = rsa_model.predict_slider_response(
                participant_data["agent1_stick"], "longer", pragmatic_weight
            )
            
        if participant_data["agent2_stick"] is not None:
            rsa_second_abs = rsa_model.predict_slider_response(
                participant_data["agent2_stick"], "shorter", pragmatic_weight
            )
        
        # Ground truth
        gt = participant_data["ground_truth"]
        
        results.append({
            "id": participant_id,
            "expectation_group": expectation_group,
            "pragmatic_weight": pragmatic_weight,
            
            # Ground truth (deltas from baseline)
            "gt_isLong_first": compute_delta_from_baseline(gt["first"], baseline),
            "gt_isLong_second": compute_delta_from_baseline(gt["second"], baseline),
            
            # Predictions (deltas and absolute)
            "pred_isLong_first": compute_delta_from_baseline(pred_first_abs, baseline),
            "pred_isLong_second": compute_delta_from_baseline(pred_second_abs, baseline),
            "pred_isLong_first_abs": pred_first_abs,
            "pred_isLong_second_abs": pred_second_abs,
            
            # RSA model predictions (absolute)
            "model_isLong_first_abs": rsa_first_abs,
            "model_isLong_second_abs": rsa_second_abs,
            
            "raw_output": raw_output,
        })
    
    return pd.DataFrame(results)


def evaluate_processed_results(df: pd.DataFrame) -> Dict[str, Any]:
    """Evaluate processed prediction results."""
    metrics = {}
    
    # LLM vs Human (deltas from baseline)
    df_first_human = df.dropna(subset=["gt_isLong_first", "pred_isLong_first"])
    if len(df_first_human) > 1:
        rho, p = spearman_correlation(
            df_first_human["gt_isLong_first"].tolist(),
            df_first_human["pred_isLong_first"].tolist()
        )
        metrics["llm_vs_human_first_spearman"] = rho
        metrics["llm_vs_human_first_p"] = p
        metrics["llm_vs_human_first_n"] = len(df_first_human)
    
    df_second_human = df.dropna(subset=["gt_isLong_second", "pred_isLong_second"])
    if len(df_second_human) > 1:
        rho, p = spearman_correlation(
            df_second_human["gt_isLong_second"].tolist(),
            df_second_human["pred_isLong_second"].tolist()
        )
        metrics["llm_vs_human_second_spearman"] = rho
        metrics["llm_vs_human_second_p"] = p
        metrics["llm_vs_human_second_n"] = len(df_second_human)
    
    # LLM vs RSA Model (absolute predictions)
    df_first_model = df.dropna(subset=["pred_isLong_first_abs", "model_isLong_first_abs"])
    if len(df_first_model) > 1:
        rho, p = spearman_correlation(
            df_first_model["pred_isLong_first_abs"].tolist(),
            df_first_model["model_isLong_first_abs"].tolist()
        )
        metrics["llm_vs_model_first_spearman"] = rho
        metrics["llm_vs_model_first_p"] = p
        metrics["llm_vs_model_first_n"] = len(df_first_model)
    
    df_second_model = df.dropna(subset=["pred_isLong_second_abs", "model_isLong_second_abs"])
    if len(df_second_model) > 1:
        rho, p = spearman_correlation(
            df_second_model["pred_isLong_second_abs"].tolist(),
            df_second_model["model_isLong_second_abs"].tolist()
        )
        metrics["llm_vs_model_second_spearman"] = rho
        metrics["llm_vs_model_second_p"] = p
        metrics["llm_vs_model_second_n"] = len(df_second_model)
    
    return metrics


def main():
    """Command-line interface for prediction processing."""
    parser = argparse.ArgumentParser(description="Process and evaluate prediction CSVs")
    parser.add_argument("--data", type=Path, required=True, help="Path to experiment_dict.json")
    parser.add_argument("--pred_csv", type=str, help="Comma-separated prediction CSV paths")
    parser.add_argument("--out", type=Path, help="Output CSV path")
    
    args = parser.parse_args()
    
    # Load prediction data if provided
    prediction_df = None
    if args.pred_csv:
        prediction_df = load_prediction_csvs(args.pred_csv)
    
    # Process results
    results_df = process_predictions(
        dataset_path=args.data,
        prediction_df=prediction_df
    )
    
    # Evaluate
    metrics = evaluate_processed_results(results_df)
    
    # Print summary
    print("\n=== PREDICTION PROCESSING RESULTS ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print(f"Total participants: {len(results_df)}")
    
    if prediction_df is not None:
        parsed_count = results_df["pred_isLong_first"].notna().sum()
        print(f"Successfully processed predictions: {parsed_count}")
    
    # Save results
    if args.out:
        results_df.to_csv(args.out, index=False)
        print(f"\nResults saved to: {args.out}")


if __name__ == "__main__":
    main()