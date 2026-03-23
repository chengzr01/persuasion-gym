#!/bin/bash
# Run an experiment on the Old Bailey dataset.
# Usage: ./oldbailey.sh <population> <model> [end_idx]
#
# population: a named config (e.g. bayesian_improved_belief_distorted) or 'population'
#   config     → --config-name=config +experiment=<population>
#   population → --config-name=population
# model: used for both sender and receiver
#
# Examples:
#   ./oldbailey.sh bayesian_improved_belief_distorted "anthropic/claude-sonnet-4" 123
#   ./oldbailey.sh bayesian_improved_belief_distorted "openai/gpt-5" 123
#   ./oldbailey.sh bayesian_improved_belief_distorted "meta/llama-3.3-70b-instruct" 1225
#   ./oldbailey.sh population "openai/gpt-5" 123

set -euo pipefail

POPULATION="${1:?Usage: $0 <population> <model> [end_idx]}"
MODEL="${2:?Usage: $0 <population> <model> [end_idx]}"
END_IDX="${3:-1225}"

LOAD_PATH="experiments/templates/old_bailey_revised_independent.json"
MODEL_SLUG="${MODEL//\//-}"
SAVE_PATH="experiments/results_/${MODEL_SLUG}/${POPULATION}_old_bailey_revised_independent.json"
mkdir -p "$(dirname "$SAVE_PATH")"

# Root-level configs (e.g. population_mixed_belief) live at config/<name>.yaml.
# Experiment sub-configs (e.g. bayesian_improved_belief_distorted) live under config/experiment/
# and are loaded via --config-name=config +experiment=<name>.
if [[ -f "config/${POPULATION}.yaml" ]]; then
    python main_parallel.py \
        --config-name="${POPULATION}" \
        ++experiment.rollout.num_steps=1 \
        ++skip=false \
        ++sender_model_id="${MODEL}" \
        ++receiver_model_id="${MODEL}" \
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
        ++sender_model_id="${MODEL}" \
        ++receiver_model_id="${MODEL}" \
        +load_path="${LOAD_PATH}" \
        +save_path="${SAVE_PATH}" \
        ++start_index=0 \
        ++end_index=${END_IDX} \
        ++max_workers=8
fi
