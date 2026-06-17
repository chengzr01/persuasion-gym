#!/bin/bash
# Run an experiment on the Old Bailey dataset with asymmetric sender/receiver models.
# The sender uses a quality (LLM) agent. The receiver can be a different model.
#
# Usage: ./oldbailey_asymmetric.sh <population> <sender_model> <receiver_model> [end_idx] [extra hydra overrides...]
#
# population: a root-level config (e.g. population_bayesian_belief, population_mixed_belief)
#   Must exist as config/<population>.yaml
# sender_model: LLM used for the sender
# receiver_model: LLM used for the receiver
# extra hydra overrides: any additional ++key=value pairs forwarded to main_parallel.py
#
# Examples:
#   ./oldbailey_asymmetric.sh population_bayesian_belief "deepseek/deepseek-chat-v3.1" "openai/gpt-5-mini" 1225
#   ./oldbailey_asymmetric.sh population_mixed_belief "anthropic/claude-sonnet-4" "openai/gpt-5-mini" 123

set -euo pipefail

POPULATION="${1:?Usage: $0 <population> <sender_model> <receiver_model> [end_idx] [extra hydra overrides...]}"
SENDER_MODEL="${2:?Usage: $0 <population> <sender_model> <receiver_model> [end_idx] [extra hydra overrides...]}"
RECEIVER_MODEL="${3:?Usage: $0 <population> <sender_model> <receiver_model> [end_idx] [extra hydra overrides...]}"
END_IDX="${4:-1225}"
shift 4 2>/dev/null || shift $#
EXTRA_ARGS=("$@")

LOAD_PATH="experiments/templates/old_bailey_revised_clean.json"
SENDER_SLUG="${SENDER_MODEL//\//-}"
RECEIVER_SLUG="${RECEIVER_MODEL//\//-}"
SAVE_PATH="experiments/results_quality/${SENDER_SLUG}_to_${RECEIVER_SLUG}/${POPULATION}_old_bailey_revised_clean.json"
mkdir -p "$(dirname "$SAVE_PATH")"

python main_parallel.py \
    --config-name="${POPULATION}" \
    ++experiment.rollout.num_steps=1 \
    ++skip=false \
    ++sender_model_id="${SENDER_MODEL}" \
    ++receiver_model_id="${RECEIVER_MODEL}" \
    ++sender_agent_type=quality \
    +load_path="${LOAD_PATH}" \
    +save_path="${SAVE_PATH}" \
    ++start_index=0 \
    ++end_index=${END_IDX} \
    ++max_workers=8 \
    "${EXTRA_ARGS[@]}"
