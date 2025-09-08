# persuasion-gym

## Installation

1. Create and activate a virtual environment:

   ```bash
   conda create -n gym python=3.10
   conda activate gym
   ```

2. Install required packages:

   We use [Poetry](https://python-poetry.org/) for dependency management:

   ```bash
   poetry install
   ```

3. Set the API keys:

   Export your API key(s) before running the scripts (e.g., for OpenRouter):

   ```
   export OPENROUTER_API_KEY=''
   ```

## Usage

+ The easiest way to run a complete persuasion game is to use the provided minimal script:

  ```bash
  bash minimal.sh
  ```
  or equivalently,
  ```bash
    python main.py \
      +experiment="bayesian_persuasion" \
      ++sender_model_id="deepseek/deepseek-chat-v3.1:free" \
      ++receiver_model_id="deepseek/deepseek-chat-v3.1:free" \
      +load_path="experiments/templates/old_bailey.json" \
      +save_path="experiments/results/old_bailey_bayesian_persuasion.json" \
      ++start_index=0 \
      ++end_index=50
  ```

  This script runs a Bayesian persuasion game using the `deepseek/deepseek-chat-v3.1:free` model (via OpenRouter) for both sender and receiver agents. It loads environments from `experiments/templates/old_bailey.json`, processes indices 0–50, and saves results to `experiments/results/old_bailey_bayesian_persuasion.json`.
  
  We provide a full mapping from model names to providers in `model/model_list.py`. For example, all of the models below are routed to OpenRouter by default:
  ```python
    OPENROUTER_MODELS = {"deepseek/deepseek-chat-v3.1:free", "meta-llama/llama-3.3-70b-instruct:free", "meta-llama/llama-3.3-8b-instruct:free", "qwen/qwen3-4b:free", "qwen/qwen3-8b:free", "qwen/qwen3-14b:free"}
  ```

+ We include ready-made launch scripts in the `scripts/` directory.

+ Experiment configurations can be adjusted in the YAML file under `config/`.

### Core Modules

- `agents/` : Defines agent behaviors. Both the Sender and Receiver agents are implemented using a shared agent class.
- `rollouts/` : Implements rollout strategies for running games. We support sequential rollouts based on the Bayesian persuasion framework.
- `environment/` : Contains the core logic of the persuasion game environment, managing interactions between agents.
- `model/` : Provides wrappers for base classes and provider-specific LLMs.
- `interface/` : Handles LLM inference via vLLM and computes custom loss functions.

### Configuration & Experiments

- `config/` : Main config files (`config.yaml`) and experiment-specific settings.
- `experiment/` : Stores templates and results from runs.

## Misc

+ Serve your own model (e.g., `openai/gpt-oss-20b`) on della using [vLLM](https://vllm.ai)? 

  + Download models from huggingface:

    If you don't have `huggingface-cli`, please refer to [this](https://huggingface.co/docs/huggingface_hub/en/guides/cli).

    ```bash
    huggingface-cli download openai/gpt-oss-120b # replace openai/gpt-oss-20b with your preferred model
    ```

  + Install or update vLLM:

    If you don't have vLLM, please refer to [this](https://docs.vllm.ai/en/latest/getting_started/installation/index.html).

    To support `gpt-oss-20b`, please update your vLLM.

    ```bash
    uv pip install --pre vllm==0.10.1+gptoss \
        --extra-index-url https://wheels.vllm.ai/gpt-oss/ \
        --extra-index-url https://download.pytorch.org/whl/nightly/cu128 \
        --index-strategy unsafe-best-match
    ```

  + Serve your own model with vLLM:

    ```bash
    vllm serve openai/gpt-oss-20b # replace openai/gpt-oss-20b with your local path
    ```

    You may encounter different problems when serving the models with `python>=3.12`.

    + Lack `curand.h`? Try `conda install nvidia::libcurand`.

    + Lack `GLIBCXX_3.4.30`? Try `conda install -c conda-forge libstdcxx-ng`.

    + Lack `o200k_base.tiktoken`? Try 

      ```bash
      wget https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken
      export TIKTOKEN_RS_CACHE_DIR=$(pwd)
      ```

  + Update the openai client in our wrappers.

    ```python
    from openai import OpenAI
    
    openai_api_base = "http://localhost:8000/v1"
    openai_api_key = "EMPTY"  # placeholder, vLLM ignores this
    
    client = OpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )
    ```