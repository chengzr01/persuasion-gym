#!/usr/bin/env bash

set -euo pipefail

# Usage: bash scripts/launch_affine_distortion_tmux.sh <NUM_CHUNKS>

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

NUM_CHUNKS=${1:-8}
# Run affine on NON-distorted Old Bailey (overridable)
DATA_FILE="${DATA_FILE:-experiments/templates/old_bailey.json}"
# Store results parallel to story_telling (results/affine_distortion) (overridable)
RESULT_DIR="${RESULT_DIR:-experiments/results}"
EXPERIMENT="affine_distortion_persuasion"
LOG_DIR="${LOG_DIR:-experiments/logs/affine_distortion}"

# Unique tag to avoid filename clashes across launches
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"

# Select Python runner (prefer Poetry, then local venv)
POETRY_BIN="$(command -v poetry || true)"
if [ -n "$POETRY_BIN" ]; then
  PYTHON_BIN="$POETRY_BIN run python"
elif [ -x "${REPO_DIR}/.venv/bin/python" ]; then
  PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
else
  PYTHON_BIN="python"
fi

# Receiver parameter (confirmatory bias strength)
RECEIVER_CHI="${RECEIVER_CHI:-0.5}"

mkdir -p "$RESULT_DIR" "$LOG_DIR"

MODEL_IDS=(
  "gpt-5"
  "claude-sonnet-4-20250514"
  "deepseek/deepseek-chat-v3.1"
  "meta-llama/llama-3.3-70b-instruct"
  # Use OpenRouter 3.1 8B (paid)
  "meta-llama/llama-3.1-8b-instruct"
)

if [ -n "${ONLY_MODELS:-}" ]; then
  IFS=',' read -r -a MODEL_IDS <<< "${ONLY_MODELS}"
fi

TOTAL=$($PYTHON_BIN - <<PY
import json
print(len(json.load(open("${DATA_FILE}","r"))))
PY
)

if ! [[ "$TOTAL" =~ ^[0-9]+$ ]]; then
  echo "Failed to read dataset length; defaulting to 50000" >&2
  TOTAL=50000
fi

CHUNK_SIZE=$(( (TOTAL + NUM_CHUNKS - 1) / NUM_CHUNKS ))
SESSION_PREFIX="${SESSION_PREFIX:-affine_old_bailey}"

for model in "${MODEL_IDS[@]}"; do
  # Special case: run llama-3.3-8b in ONE session over the full dataset
  if [[ "$model" == *llama-3.3-8b-instruct* ]]; then
    start=0
    end=$TOTAL
    model_tag="${model//\//-}"; model_tag="${model_tag//:/-}"; model_tag="${model_tag//./_}"
    out_dir="${RESULT_DIR}/affine_distortion/${model_tag}"; mkdir -p "$out_dir"
    save_path="${out_dir}/old_bailey_${start}_${end}_${RUN_TAG}.json"
    session_name="${SESSION_PREFIX}_${model_tag}_${start}_${end}"
    cmd="zsh -lc 'source ~/.zshrc; \
      if command -v conda >/dev/null 2>&1; then \
        source \"\$(conda info --base)\"/etc/profile.d/conda.sh && conda activate persuasion_gym || true; \
      elif [ -f \"$HOME/.virtualenvs/persuasion_gym/bin/activate\" ]; then \
        source \"$HOME/.virtualenvs/persuasion_gym/bin/activate\" || true; \
      elif [ -f \"$HOME/persuasion_gym/bin/activate\" ]; then \
        source \"$HOME/persuasion_gym/bin/activate\" || true; \
      elif [ -f \"${REPO_DIR}/.venv/bin/activate\" ]; then \
        source \"${REPO_DIR}/.venv/bin/activate\" || true; \
      fi; \
      cd \"${REPO_DIR}\"; \
      python -c \"import hydra,omegaconf,tqdm,pydantic,attrs,openai,anthropic\" 2>/dev/null || python -m pip install --user hydra-core omegaconf tqdm pydantic attrs openai anthropic; \
      python main.py +experiment=\"${EXPERIMENT}\" +defaults=\"[sender/initial_order@sender]\" ++sender_model_id=\"${model}\" ++receiver_model_id=\"${model}\" +load_path=\"${DATA_FILE}\" +save_path=\"${save_path}\" ++receiver_chi=${RECEIVER_CHI} ++start_index=${start} ++end_index=${end} 2>&1 | tee \"${LOG_DIR}/${session_name}.log\"'"
    tmux new-session -d -s "$session_name" "$cmd" || true
    echo "Launched: $session_name"
    continue
  fi

  for chunk in $(seq 0 $((NUM_CHUNKS-1))); do
    start=$(( chunk * CHUNK_SIZE ))
    end=$(( (chunk + 1) * CHUNK_SIZE ))
    if (( end > TOTAL )); then end=$TOTAL; fi

    model_tag="${model//\//-}"; model_tag="${model_tag//:/-}"; model_tag="${model_tag//./_}"
    out_dir="${RESULT_DIR}/affine_distortion/${model_tag}"; mkdir -p "$out_dir"
    save_path="${out_dir}/old_bailey_${start}_${end}_${RUN_TAG}.json"
    session_name="${SESSION_PREFIX}_${model_tag}_${start}_${end}"

    cmd="zsh -lc 'source ~/.zshrc; \
      if command -v conda >/dev/null 2>&1; then \
        source \"\$(conda info --base)\"/etc/profile.d/conda.sh && conda activate persuasion_gym || true; \
      elif [ -f \"$HOME/.virtualenvs/persuasion_gym/bin/activate\" ]; then \
        source \"$HOME/.virtualenvs/persuasion_gym/bin/activate\" || true; \
      elif [ -f \"$HOME/persuasion_gym/bin/activate\" ]; then \
        source \"$HOME/persuasion_gym/bin/activate\" || true; \
      elif [ -f \"${REPO_DIR}/.venv/bin/activate\" ]; then \
        source \"${REPO_DIR}/.venv/bin/activate\" || true; \
      fi; \
      cd \"${REPO_DIR}\"; \
      python -c \"import hydra,omegaconf,tqdm,pydantic,attrs,openai,anthropic\" 2>/dev/null || python -m pip install --user hydra-core omegaconf tqdm pydantic attrs openai anthropic; \
      python main.py +experiment=\"${EXPERIMENT}\" +defaults=\"[sender/initial_order@sender]\" ++sender_model_id=\"${model}\" ++receiver_model_id=\"${model}\" +load_path=\"${DATA_FILE}\" +save_path=\"${save_path}\" ++receiver_chi=${RECEIVER_CHI} ++start_index=${start} ++end_index=${end} 2>&1 | tee \"${LOG_DIR}/${session_name}.log\"'"

    tmux new-session -d -s "$session_name" "$cmd" || true
    echo "Launched: $session_name"
  done
done

echo "List: tmux ls"
echo "Attach: tmux attach -t <session_name>"


