#!/bin/bash
# Run an experiment on the Old Bailey dataset with the mechanistic (rule-based) sender agent.
# The mechanistic sender does NOT call an LLM — it deterministically selects evidence from
# the private information and formats it as arguments. Sender prompts and behavioral
# parameters are ignored; only the receiver model matters.
#
# State space  : binary — guilty / innocent
# Action space : binary — convict / acquit
# Template     : experiments/templates/old_bailey_revised_clean.json
#
# For the finer-grained variants of this game see oldbailey_multi_states.sh
# (four verdict states) and oldbailey_multi_actions.sh (seven sentences).
#
# Usage: ./oldbailey_mechanistic.sh [population] <model> [end_idx] [extra hydra overrides...]
#
# population: a named config, optional, defaults to bayesian_persuasion_belief
#   config/<population>.yaml             → --config-name=<population>
#   config/experiment/<population>.yaml  → --config-name=config +experiment=<population>
# model: used for the receiver (sender model is unused)
# end_idx: number of instances, default 100 ('all' for the whole template)
# extra hydra overrides: any additional ++key=value pairs forwarded to main_parallel.py
#
# See _run_experiment.sh for the POPULATION / SENDER_AGENT_TYPE / RECEIVER_MODEL /
# NUM_STEPS / MAX_WORKERS / SAVE_PATH / DRY_RUN environment variables.
#
# Examples:
#   ./oldbailey_mechanistic.sh "anthropic/claude-sonnet-4"
#   ./oldbailey_mechanistic.sh bayesian_persuasion_belief "openai/gpt-5" 1225
#   ./oldbailey_mechanistic.sh population_bayesian_belief "openai/gpt-5" 123
#   ./oldbailey_mechanistic.sh grether_alpha_belief_distorted_low "anthropic/claude-sonnet-4" 1225 ++receiver_alpha=0.5

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/_run_experiment.sh"

run_experiment "experiments/templates/old_bailey_revised_strong_parsed.json" "$@"
run_experiment "experiments/templates/old_bailey_revised_weak_parsed.json" "$@"
