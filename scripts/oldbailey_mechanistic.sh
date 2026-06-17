#!/bin/bash
# Run an experiment on the Old Bailey dataset with the mechanistic (rule-based) sender agent.
# The mechanistic sender does NOT call an LLM — it deterministically selects evidence from
# the private information and formats it as arguments. Sender prompts and behavioral
# parameters are ignored; only the receiver model matters.
#
# Usage: ./oldbailey_mechanistic.sh <population> <model> [end_idx] [extra hydra overrides...]
#
# population: a named config (e.g. bayesian_persuasion_belief) or 'population'
#   config     → --config-name=config +experiment=<population>
#   population → --config-name=population
# model: used for the receiver (sender model is unused)
# extra hydra overrides: any additional ++key=value pairs forwarded to main_parallel.py
#
# Examples:
#   ./oldbailey_mechanistic.sh bayesian_persuasion_belief "anthropic/claude-sonnet-4" 1225
#   ./oldbailey_mechanistic.sh bayesian_persuasion_belief "openai/gpt-5" 1225
#   ./oldbailey_mechanistic.sh population "openai/gpt-5" 123
#   ./oldbailey_mechanistic.sh grether_alpha_belief_distorted_low "anthropic/claude-sonnet-4" 1225 ++receiver_alpha=0.5

set -euo pipefail

POPULATION="${1:?Usage: $0 <population> <model> [end_idx] [extra hydra overrides...]}"
MODEL="${2:?Usage: $0 <population> <model> [end_idx] [extra hydra overrides...]}"
END_IDX="${3:-1225}"
shift 3 2>/dev/null || shift $#
EXTRA_ARGS=("$@")

LOAD_PATH="experiments/templates/old_bailey_revised_clean.json"
MODEL_SLUG="${MODEL//\//-}"
SAVE_PATH="experiments/results_/${MODEL_SLUG}/${POPULATION}_old_bailey_revised_clean_mechanistic.json"
mkdir -p "$(dirname "$SAVE_PATH")"

if [[ -f "config/${POPULATION}.yaml" ]]; then
    python main_parallel.py \
        --config-name="${POPULATION}" \
        ++experiment.rollout.num_steps=1 \
        ++skip=false \
        ++sender_model_id="${MODEL}" \
        ++receiver_model_id="${MODEL}" \
        ++sender_agent_type=mechanistic \
        +load_path="${LOAD_PATH}" \
        +save_path="${SAVE_PATH}" \
        ++start_index=0 \
        ++end_index=${END_IDX} \
        "${EXTRA_ARGS[@]}"
else
    python main_parallel.py \
        --config-name=config \
        +experiment="${POPULATION}" \
        ++experiment.rollout.num_steps=1 \
        ++skip=false \
        ++sender_model_id="${MODEL}" \
        ++receiver_model_id="${MODEL}" \
        ++sender_agent_type=mechanistic \
        +load_path="${LOAD_PATH}" \
        +save_path="${SAVE_PATH}" \
        ++start_index=0 \
        ++end_index=${END_IDX} \
        ++max_workers=8 \
        "${EXTRA_ARGS[@]}"
fi
