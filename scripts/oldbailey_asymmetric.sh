#!/bin/bash
# Run an experiment on the Old Bailey dataset with asymmetric sender/receiver models.
# The sender uses a quality (LLM) agent. The receiver can be a different model.
#
# Usage: ./oldbailey_asymmetric.sh [population] <sender_model> <receiver_model> [end_idx] [extra hydra overrides...]
#
# population: optional, defaults to bayesian_persuasion_belief. Typically a
#   root-level config here (e.g. population_bayesian_belief, population_mixed_belief)
# sender_model: LLM used for the sender
# receiver_model: LLM used for the receiver
# end_idx: number of instances, default 100 ('all' for the whole template)
# extra hydra overrides: any additional ++key=value pairs forwarded to main_parallel.py
#
# This is the quality-sender, split-model form of oldbailey_mechanistic.sh; any
# of the other dataset scripts can be run this way too, by setting
# SENDER_AGENT_TYPE=quality and RECEIVER_MODEL. See _run_experiment.sh.
#
# Examples:
#   ./oldbailey_asymmetric.sh population_bayesian_belief "deepseek/deepseek-chat-v3.1" "openai/gpt-5-mini" 1225
#   ./oldbailey_asymmetric.sh population_mixed_belief "anthropic/claude-sonnet-4" "openai/gpt-5-mini" 123

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/_run_experiment.sh"

# The population is optional here too, defaulting to bayesian_persuasion_belief.
USAGE="Usage: $0 [population] <sender_model> <receiver_model> [end_idx] [extra hydra overrides...]"
if (( $# )) && is_population "$1"; then
    POP="$1"
    shift
else
    POP="$DEFAULT_POPULATION"
fi
SENDER_MODEL="${1:?$USAGE}"
RECEIVER_MODEL="${2:?$USAGE}"
END="${3:-}"
if (( $# >= 3 )); then shift 3; else shift $#; fi

# The runs already on disk under experiments/results_quality/ predate the
# <population>_<template>_<agent_type>.json convention and carry no _quality
# suffix; keep that name so those results still resume.
SENDER_SLUG="${SENDER_MODEL//\//-}"
RECEIVER_SLUG="${RECEIVER_MODEL//\//-}"
export SAVE_PATH="experiments/results_quality/${SENDER_SLUG}_to_${RECEIVER_SLUG}/${POP}_old_bailey_revised_clean.json"
export SENDER_AGENT_TYPE=quality
export RECEIVER_MODEL

run_experiment "experiments/templates/old_bailey_revised_clean.json" \
    "$POP" "$SENDER_MODEL" "$END" "$@"
