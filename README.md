# persuasion-gym

## Installation

1. Create and activate a virtual environment:
   ```bash
   conda create -n gym python=3.10
   conda activate gym
   ```

2. Install required packages:
   ```bash
   poetry install
   ```

3. Set API keys:
   ```bash
   export OPENROUTER_API_KEY='your-key-here'
   ```

## Usage

### Basic Usage

Run with fixed parameters:
```bash
./minimal.sh
```

Or equivalently:
```bash
python main_parallel.py \
    --config-name=config \
    +experiment="bayesian_persuasion_belief" \
    ++sender_model_id="Llama3.1-8b-baseline" \
    ++receiver_model_id="gpt-5-nano" \
    +load_path="experiments/templates_/anthropic.json" \
    +save_path="experiments/results/example.json" \
    ++start_index=0 \
    ++end_index=100
```

### Population Distribution Mode

Run with heterogeneous agent populations (samples behavioral parameters from distributions):
```bash
./minimal_population.sh
```

Or equivalently:
```bash
python main_parallel.py \
    --config-name=population \
    +experiment="bayesian_persuasion_belief" \
    [other options...]
```

#### Distribution Types

Edit `config/population.yaml` to choose distribution type:

**Uniform** - Sample uniformly from ranges:
```yaml
use_population_distribution: true
population_distribution:
  type: uniform
  params:
    receiver_params:
      alpha: [0.0, 1.0]  # [min, max]
      beta: [0.5, 2.0]
    config:
      seed: 42
```

**Normal** - Sample from Gaussian with clipping:
```yaml
population_distribution:
  type: normal
  params:
    receiver_params:
      alpha: [0.5, 0.15]  # [mean, std]
    clip_bounds:
      alpha: [0.0, 1.0]
```

**Mixture** - Sample from discrete types:
```yaml
population_distribution:
  type: mixture
  params:
    receiver_types:
      - weight: 0.5
        params: {alpha: 0.0}
      - weight: 0.5
        params: {alpha: 1.0}
```

See `config/population_distribution_examples.yaml` for more examples.

#### Output Format

Population mode stores sampled parameters in results:
```json
{
  "population_params": {
    "sender": {"behavioral_parameters": {"alpha": 0.742}},
    "receiver": {"behavioral_parameters": {"alpha": 0.321, "beta": 1.456}}
  }
}
```

## Project Structure

- **`agents/`** - Agent behavior implementations (Sender/Receiver)
- **`rollouts/`** - Game rollout strategies (Bayesian persuasion)
- **`environment/`** - Core game environment logic
- **`model/`** - LLM wrappers and providers
- **`population.py`** - Population distribution generators (Uniform, Normal, Mixture)
- **`main_parallel.py`** - Parallel experiment runner
- **`config/`** - Configuration files
  - `config.yaml` - Base config (fixed parameters)
  - `population.yaml` - Config with population distribution enabled
  - `population_distribution_examples.yaml` - Distribution examples reference
  - `available_models.yaml` - Model provider routing configuration

## Model Providers

Models are automatically routed to appropriate providers based on `config/available_models.yaml`.

To add a new model, edit the YAML file and add it to the appropriate provider section.

Example OpenRouter models:
```python
OPENROUTER_MODELS = {
    "deepseek/deepseek-chat-v3.1:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "meta-llama/llama-3.3-8b-instruct:free"
}
```

## Serving Custom Models

### Using vLLM

1. Download model:
   ```bash
   huggingface-cli download openai/gpt-oss-120b
   ```

2. Install vLLM (for gpt-oss support):
   ```bash
   uv pip install --pre vllm==0.10.1+gptoss \
       --extra-index-url https://wheels.vllm.ai/gpt-oss/ \
       --extra-index-url https://download.pytorch.org/whl/nightly/cu128 \
       --index-strategy unsafe-best-match
   ```

3. Serve model:
   ```bash
   vllm serve openai/gpt-oss-120b
   ```

4. Common issues (`python>=3.12`):
   - Missing `curand.h`: `conda install nvidia::libcurand`
   - Missing `GLIBCXX_3.4.30`: `conda install -c conda-forge libstdcxx-ng`
   - Missing tiktoken:
     ```bash
     wget https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken
     export TIKTOKEN_RS_CACHE_DIR=$(pwd)
     ```

5. Update client in code:
   ```python
   from openai import OpenAI

   client = OpenAI(
       api_key="EMPTY",
       base_url="http://localhost:8000/v1"
   )
   ```
