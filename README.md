# Using Cognitive Models to Improve Language Model Simulation of Human Persuasion Games

**Zirui Cheng\*, Zeyu Shen\*, Thomas L. Griffiths, Peter Henderson**

Princeton University &nbsp;·&nbsp; \*Equal contribution

> When we simulate people in strategic settings — evaluations of model persuasion capabilities, safety and alignment testing for model manipulation behaviors, or helping make decisions through LLM-based simulations — we need to cover the full range of how humans actually update beliefs. Not everyone is a Bayesian and persona prompting will only provide so much structure. We suggest leveraging existing models and tools from cognitive science with the **Equation-to-Behavior** approach.

## Overview

This repository provides a framework for simulating and studying strategic decision-making in persuasion games using large language models (LLMs) specified by different cognitive science models. Rather than relying on unconstrained persona prompting, we use established computational models of belief updating from cognitive science, including Bayesian updating, motivated reasoning, and Grether's $\alpha$-$\beta$ model, to control the model's behavior. This produces more realistic and controllable simulations of heterogeneous human decision-making.

## Setup

**Requirements:** Python ≥ 3.10, [Poetry](https://python-poetry.org/)

```bash
git clone https://github.com/chengzr01/persuasion-gym.git
cd persuasion-gym
poetry install
```

Set API keys for the model providers you intend to use:

```bash
export OPENROUTER_API_KEY='<OPENROUTER_API_KEY>'
```

## Usage

### Quick Start

`minimal.sh` demonstrates the two main experiment modes:

```bash
bash minimal.sh
```

**Mode 1 — Fixed receiver type.** All games use a single cognitive model (e.g., Bayesian) with fixed behavioral parameters.

```bash
python main_parallel.py \
    --config-name=config \
    +experiment="bayesian_persuasion_belief" \
    ++experiment.rollout.num_steps=1 \
    ++sender_model_id="mistralai/mistral-7b-instruct" \
    ++receiver_model_id="openai/gpt-5-nano" \
    +load_path="experiments/templates_/anthropic.json" \
    +save_path="experiments/results/example_single_type.json" \
    ++start_index=0 \
    ++end_index=100
```

**Mode 2 — Population-based sampling.** Each game independently draws a receiver type and samples behavioral parameters from their respective distributions. The sampled type and parameters are stored in `game["population_params"]` for downstream analysis.

```bash
python main_parallel.py \
    --config-name=population \
    ++experiment.rollout.num_steps=1 \
    ++sender_model_id="meta-llama/llama-3.1-8b-instruct" \
    ++receiver_model_id="openai/gpt-5-nano" \
    +load_path="experiments/templates_/anthropic.json" \
    +save_path="experiments/results/example_population.json" \
    ++start_index=0 \
    ++end_index=100
```

### Dataset-Specific Scripts

Convenience scripts for each dataset are provided under `scripts/`:

```bash
# Usage: ./scripts/<dataset>.sh <config> <sender_model> <receiver_model> [end_index]
bash scripts/makemepay.sh bayesian_persuasion_belief \
    "mistralai/mistral-7b-instruct" "openai/gpt-5-nano" 200
```
## Citation

```bibtex
@article{cheng2026cognitive,
  title={Using Cognitive Models to Improve Language Model Simulation of Human Persuasion Games},
  author={Cheng, Zirui and Shen, Zeyu and Griffiths, Thomas L. and Henderson, Peter},
  year={2026},
  url={http://arxiv.org/abs/2606.17657}
}
```
