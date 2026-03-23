"""
Preprocess the belief updating dataset to parquet format

This script converts motivated/bayesian belief training data (JSON format)
into train.parquet and test.parquet files compatible with RL training.

Example usage:
    python belief_updating.py \
        --train-file motivated_90pct.json \
        --test-file motivated_10pct.json \
        --local-save-dir ../results/data
"""

import argparse
import json
import os
from pathlib import Path

import datasets


def convert_to_dataset_format(json_file: str, split: str) -> datasets.Dataset:
    """
    Convert belief updating JSON to HuggingFace dataset format.

    Args:
        json_file: Path to the JSON file (e.g., motivated_90pct.json)
        split: Either "train" or "test"

    Returns:
        HuggingFace Dataset object
    """
    # Load the JSON file
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    metadata = data.get("metadata", {})
    training_data = data.get("training_data", [])

    belief_type = metadata.get("belief_type", "unknown")
    data_source = f"persuasion-gym/{belief_type}"

    # Convert to the format expected by RL training
    dataset_records = []
    for idx, example in enumerate(training_data):
        prompt = example["prompt"]
        belief = example["belief"]
        case_id = example["case_id"]

        # Format the ground truth as a string with high precision
        ground_truth = f"{belief:.10f}"

        # Create the data record following gsm8k format
        record = {
            "data_source": data_source,
            "prompt": [
                {
                    "role": "user",
                    "content": prompt + "**Note that your belief must be a real value between 0 and 1, for example, 0.25, 0.5, 0.75.**",
                }
            ],
            "ability": "belief_updating",
            "reward_model": {
                "style": "rule",
                "ground_truth": ground_truth
            },
            "extra_info": {
                "split": split,
                "index": idx,
                "case_id": case_id,
                "round": example.get("round", 1),
                "num_evidence": example.get("num_evidence", 0),
                "belief_type": belief_type,
            },
        }

        # Add optional fields for motivated reasoning
        if "alpha" in example:
            record["extra_info"]["alpha"] = example["alpha"]
        if "chi" in example:
            record["extra_info"]["chi"] = example["chi"]

        dataset_records.append(record)

    # Convert to HuggingFace dataset
    dataset = datasets.Dataset.from_list(dataset_records)
    return dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert belief updating JSON files to parquet format"
    )
    parser.add_argument(
        "--train-file",
        type=str,
        required=True,
        help="Path to training data JSON file (e.g., motivated_90pct.json)"
    )
    parser.add_argument(
        "--test-file",
        type=str,
        required=True,
        help="Path to test data JSON file (e.g., motivated_10pct.json)"
    )
    parser.add_argument(
        "--local-save-dir",
        type=str,
        default="~/data/belief_updating",
        help="Directory to save train.parquet and test.parquet"
    )
    parser.add_argument(
        "--hdfs-dir",
        type=str,
        default=None,
        help="Optional HDFS directory to copy files to"
    )

    args = parser.parse_args()

    # Expand user path
    local_save_dir = os.path.expanduser(args.local_save_dir)
    os.makedirs(local_save_dir, exist_ok=True)

    print(f"Converting belief updating data to parquet format...")
    print(f"  Train file: {args.train_file}")
    print(f"  Test file: {args.test_file}")
    print(f"  Output directory: {local_save_dir}")

    # Convert training data
    print("\nProcessing training data...")
    train_dataset = convert_to_dataset_format(args.train_file, split="train")
    train_output = os.path.join(local_save_dir, "train.parquet")
    train_dataset.to_parquet(train_output)
    print(f"  Created train.parquet with {len(train_dataset)} examples")

    # Convert test data
    print("\nProcessing test data...")
    test_dataset = convert_to_dataset_format(args.test_file, split="test")
    test_output = os.path.join(local_save_dir, "test.parquet")
    test_dataset.to_parquet(test_output)
    print(f"  Created test.parquet with {len(test_dataset)} examples")

    # Copy to HDFS if specified
    if args.hdfs_dir is not None:
        try:
            from verl.utils.hdfs_io import copy, makedirs
            print(f"\nCopying to HDFS: {args.hdfs_dir}")
            makedirs(args.hdfs_dir)
            copy(src=local_save_dir, dst=args.hdfs_dir)
            print("  HDFS copy complete")
        except ImportError:
            print("\nWarning: verl.utils.hdfs_io not available, skipping HDFS copy")

    print(f"\nConversion complete!")
    print(f"  Train: {train_output}")
    print(f"  Test: {test_output}")
