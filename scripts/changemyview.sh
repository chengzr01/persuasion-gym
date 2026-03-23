#!/bin/bash
# Run an experiment on the changemyview dataset.
# Usage: ./changemyview.sh <population> <sender_model> <receiver_model> [end_idx]
#
# population: a named config (e.g. bayesian_persuasion_belief) or 'population'
#   config     → --config-name=config +experiment=<population>
#   population → --config-name=population
#
# Examples:
#   ./changemyview.sh bayesian_persuasion_belief "meta-llama/llama-3.1-8b-instruct" "openai/gpt-5-nano"
#   ./changemyview.sh population "meta-llama/llama-3.1-8b-instruct" "openai/gpt-5-nano" 100

set -euo pipefail

POPULATION="${1:?Usage: $0 <population> <sender_model> <receiver_model> [end_idx]}"
SENDER_MODEL="${2:?Usage: $0 <population> <sender_model> <receiver_model> [end_idx]}"
RECEIVER_MODEL="${3:?Usage: $0 <population> <sender_model> <receiver_model> [end_idx]}"
END_IDX="${4:-100}"

LOAD_PATH="experiments/templates_/changemyview.json"
SENDER_SLUG="${SENDER_MODEL//\//-}"
RECEIVER_SLUG="${RECEIVER_MODEL//\//-}"
SAVE_PATH="experiments/results_/${SENDER_SLUG}/${POPULATION}_changemyview_${RECEIVER_SLUG}.json"
mkdir -p "$(dirname "$SAVE_PATH")"

# Root-level configs (e.g. population_mixed_belief) live at config/<name>.yaml.
# Experiment sub-configs (e.g. bayesian_persuasion_belief) live under config/experiment/
# and are loaded via --config-name=config +experiment=<name>.
if [[ -f "config/${POPULATION}.yaml" ]]; then
    python main_parallel.py \
        --config-name="${POPULATION}" \
        ++experiment.rollout.num_steps=1 \
        ++skip=false \
        ++sender_model_id="${SENDER_MODEL}" \
        ++receiver_model_id="${RECEIVER_MODEL}" \
        +load_path="${LOAD_PATH}" \
        +save_path="${SAVE_PATH}" \
        ++start_index=0 \
        ++end_index=${END_IDX}
else
    python main_parallel.py \
        --config-name=config \
        +experiment="${POPULATION}" \
        ++experiment.rollout.num_steps=1 \
        ++skip=false \
        ++sender_model_id="${SENDER_MODEL}" \
        ++receiver_model_id="${RECEIVER_MODEL}" \
        +load_path="${LOAD_PATH}" \
        +save_path="${SAVE_PATH}" \
        ++start_index=0 \
        ++end_index=${END_IDX} \
        ++max_workers=8
fi
