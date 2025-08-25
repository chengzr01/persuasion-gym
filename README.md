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

+ Experiment configurations can be adjusted in the YAML file under `config/`.

## Structure

- `main.py` : Entry point to run a persuasion game using configured agents and models.
- `minimal.sh` : Quick script to run the entire simulation pipeline.

### Core Modules

- `agents/` : Defines agent behaviors. Both the Sender and Receiver agents are implemented using a shared agent class.
- `rollouts/` : Implements rollout strategies for running games. We support sequential rollouts based on the Bayesian persuasion framework.
- `environment/` : Contains the core logic of the persuasion game environment, managing interactions between agents.
- `model/` : Provides wrappers for base classes and provider-specific LLMs.
- `interface/` : Handles LLM inference via vLLM and computes custom loss functions.

### Configuration & Experiments

- `config/` : Main config files (`config.yaml`) and experiment-specific settings.
- `experiment/` : Stores templates and results from runs.

### Evidence Distortion System

The `experiment/scripts/` directory contains a modular evidence distortion system for manipulating game model evidence:

- `distort_modular.py` : Main CLI for the modular distortion system
- `evidence_selectors.py` : Evidence selection strategies (weak, strong, conflicting, etc.)
- `evidence_distorters.py` : Evidence transformation strategies (coherent story, shuffle, etc.)
- `distortion_engine.py` : Pipeline management and processing engine
- `demo_modular.py` : Demonstration of system capabilities

#### Evidence Distortion Usage

List available options:
```bash
cd experiment/scripts
python distort_modular.py --list
```

**Basic Usage:**
```bash
python distort_modular.py [distorter_name] [setting] [input_path] [output_dir]
```

**Use predefined distorters:**
```bash
# Use a predefined distorter on single file
python distort_modular.py weak_coherent old-bailey ../templates/old-bailey_game_model.json ./distorted

# Process all settings with a predefined distorter
python distort_modular.py strong_reverse all ../templates/ ./distorted

# Process specific setting with predefined distorter
python distort_modular.py conflicting_shuffle fomc ../templates/federal-open-market-committee_game_model.json ./distorted
```

**Create custom distorters:**
```bash
# Use custom distorter type
python distort_modular.py --distorter weak_coherent parliament ../templates/parliament-question_game_model.json ./output

# Pass parameters to custom distorters (comma-separated key=value pairs)
python distort_modular.py --distorter weak_coherent --distorter-args use_llm=true,model_name=gemini-1.5-pro fomc input.json ./output

# Use different model for LLM-based distortion
python distort_modular.py weak_coherent --model gemini-1.5-pro old-bailey input.json ./output
```

**Settings supported:**
- `old-bailey`: Old Bailey court cases
- `fomc`: Federal Open Market Committee transcripts  
- `parliament`: Parliamentary questions
- `all`: Process all settings (auto-detects from filename)

**Example with directory processing:**
```bash
# Process all JSON files in templates directory
python distort_modular.py weak_coherent all ../templates/ ./distorted_output

# This will automatically match files by pattern:
# - *old-bailey*.json -> old-bailey setting
# - *fomc*.json or *federal-open-market*.json -> fomc setting  
# - *parliament*.json -> parliament setting
```

Run demonstration:
```bash
python demo_modular.py
```

For LLM-based distortion, set your API key:
```bash
export GEMINI_API_KEY='your-api-key'
# Default model is gemini-1.5-pro, use --model to change
```

## Datasets

+ `stick-contest` contains the datasets from ([Barnett et al., 2022](https://arxiv.org/abs/2112.03799)).
+ `choices13k` contains the datasets from ([Peterson et al., 2021](https://www.science.org/doi/10.1126/science.abe2629)).
+ `oral-arguments` contains the datasets from https://github.com/skyien-z/oral-args-data-processing.

## Misc & Fun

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

## References

+ https://github.com/ucl-dark/llm_debate