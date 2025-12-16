#!/usr/bin/env bash

set -euo pipefail

# Usage:
#   bash scripts/launch_story_telling_tmux.sh <NUM_CHUNKS>
# Example:
#   bash scripts/launch_story_telling_tmux.sh 8

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

NUM_CHUNKS=${1:-8}
# Allow overrides; default to non-distorted old_bailey for this run
DATA_FILE="${DATA_FILE:-experiments/templates/old_bailey.json}"
# Default results dir; can be overridden
RESULT_DIR="${RESULT_DIR:-experiments/results}"
EXPERIMENT="story_telling_persuasion"
LOG_DIR="experiments/logs/story_telling_distorted"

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

# Five models (paid OpenRouter + OpenAI + Anthropic)
MODEL_IDS=(
  "gpt-5"
  "claude-sonnet-4-20250514"
  "deepseek/deepseek-chat-v3.1"
  # Paid Llama endpoints (remove :free). 70B via OpenRouter.
  "meta-llama/llama-3.3-70b-instruct"
  # 3.1-8B via OpenRouter per request
  "meta-llama/llama-3.1-8b-instruct"
)

# Optional filter to run only selected models (comma-separated)
if [ -n "${ONLY_MODELS:-}" ]; then
  IFS=',' read -r -a MODEL_IDS <<< "${ONLY_MODELS}"
fi

mkdir -p "$RESULT_DIR"
mkdir -p "$LOG_DIR"

# Determine dataset length from DATA_FILE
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

SESSION_PREFIX="${SESSION_PREFIX:-story_telling_old_bailey}"

# For each model+chunk, create a dedicated tmux session with one window
for model in "${MODEL_IDS[@]}"; do
  for chunk in $(seq 0 $((NUM_CHUNKS-1))); do
    start=$(( chunk * CHUNK_SIZE ))
    end=$(( (chunk + 1) * CHUNK_SIZE ))
    if (( end > TOTAL )); then end=$TOTAL; fi

    # Sanitize model id for filenames/session names
    model_tag="${model//\//-}"
    model_tag="${model_tag//:/-}"
    model_tag="${model_tag//./_}"

    out_dir="${RESULT_DIR}/story_telling/${model_tag}"
    mkdir -p "${out_dir}"

    save_path="${out_dir}/old_bailey_${start}_${end}_${RUN_TAG}.json"
    # Keep session names clean (no run tag) to avoid clutter like "rerun"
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
      python main.py +experiment=\"${EXPERIMENT}\" ++sender_model_id=\"${model}\" ++receiver_model_id=\"${model}\" +load_path=\"${DATA_FILE}\" +save_path=\"${save_path}\" ++start_index=${start} ++end_index=${end} 2>&1 | tee \"${LOG_DIR}/${session_name}.log\"'"

    # Start a detached session per job to avoid pane/window constraints
    tmux new-session -d -s "$session_name" "$cmd" || {
      echo "Failed to start tmux session: $session_name" >&2
    }
    echo "Launched: $session_name"
  done
done

echo "To monitor a session: tmux attach -t <session_name>"
echo "List all sessions: tmux ls"

