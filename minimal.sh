#!/bin/bash
# Single-receiver-type experiment with fixed behavioral parameters.
# Uses config.yaml (use_population_distribution=false).
# The receiver type and any behavioral parameters are fixed for all games.

python main_parallel.py \
    --config-name=config \
    +experiment="bayesian_persuasion_belief" \
    ++experiment.rollout.num_steps=1 \
    ++skip=false \
    ++sender_model_id="mistralai/mistral-7b-instruct" \
    ++receiver_model_id="openai/gpt-5-nano" \
    +load_path="experiments/templates_/anthropic.json" \
    +save_path="experiments/results/example_single_type.json" \
    ++start_index=0 \
    ++end_index=100

# Population-based experiment that samples a receiver type and behavioral
# parameters independently for each game.
# Uses population.yaml, which defines all receiver types (bayesian,
# motivated_reasoning, grether_alpha, grether_beta) and their parameter
# distributions in one place — no +experiment flag needed.
#
# Each game draws:
#   1. A receiver type (uniform over the four types by default).
#   2. Behavioral parameters for that type (e.g. alpha ~ Uniform[0,1]).
# The sampled type and parameters are stored in game["population_params"]
# for downstream analysis.

python main_parallel.py \
    --config-name=population \
    ++experiment.rollout.num_steps=1 \
    ++skip=false \
    ++sender_model_id="meta-llama/llama-3.1-8b-instruct" \
    ++receiver_model_id="openai/gpt-5-nano" \
    +load_path="experiments/templates_/anthropic.json" \
    +save_path="experiments/results/example_population.json" \
    ++start_index=0 \
    ++end_index=100
