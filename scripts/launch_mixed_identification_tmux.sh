#!/usr/bin/env bash

set -euo pipefail

# Usage:
#   bash scripts/launch_mixed_identification_tmux.sh <NUM_CHUNKS>
# Example:
#   bash scripts/launch_mixed_identification_tmux.sh 8

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

NUM_CHUNKS=${1:-8}
HALF=${HALF:-0}

# Dataset (non-distorted old_bailey template)
DATA_FILE="${DATA_FILE:-experiments/templates/old_bailey.json}"
RESULT_DIR="${RESULT_DIR:-experiments/results_mixed_identification}"
LOG_DIR="${LOG_DIR:-experiments/logs/mixed_identification}"
SESSION_PREFIX="${SESSION_PREFIX:-mixed_identification_old_bailey}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"

# Python runner
POETRY_BIN="$(command -v poetry || true)"
if [ -n "$POETRY_BIN" ]; then
  PYTHON_BIN="$POETRY_BIN run python"
elif [ -x "${REPO_DIR}/.venv/bin/python" ]; then
  PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
else
  PYTHON_BIN="python"
fi

# Models to evaluate (6 total)
MODEL_IDS=(
  "google/gemini-2.5-pro"
  "gpt-5"
  "claude-sonnet-4-20250514"
  "deepseek/deepseek-chat-v3.1"
  "meta-llama/llama-3.3-70b-instruct"
  "meta-llama/llama-3.1-8b-instruct"
)

mkdir -p "$RESULT_DIR"
mkdir -p "$LOG_DIR"

# Determine dataset length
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

for model in "${MODEL_IDS[@]}"; do
  LAST_CHUNK=$((NUM_CHUNKS-1))
  if [ "$HALF" = "1" ]; then
    LAST_CHUNK=$(( (NUM_CHUNKS/2) - 1 ))
    if [ "$LAST_CHUNK" -lt 0 ]; then LAST_CHUNK=0; fi
  fi
  for chunk in $(seq 0 ${LAST_CHUNK}); do
    start=$(( chunk * CHUNK_SIZE ))
    end=$(( (chunk + 1) * CHUNK_SIZE ))
    if (( end > TOTAL )); then end=$TOTAL; fi

    model_tag="${model//\//-}"
    model_tag="${model_tag//:/-}"
    model_tag="${model_tag//./_}"

    out_dir="${RESULT_DIR}/${model_tag}"
    mkdir -p "${out_dir}"
    save_path="${out_dir}/old_bailey_${start}_${end}_${RUN_TAG}.json"
    session_name="${SESSION_PREFIX}_${model_tag}_${start}_${end}"

    cmd="zsh -lc 'source ~/.zshrc; \
      if [ -f \"$HOME/miniconda3/etc/profile.d/conda.sh\" ]; then \
        source \"$HOME/miniconda3/etc/profile.d/conda.sh\" && conda activate persuasion_gym || true; \
      elif command -v conda >/dev/null 2>&1; then \
        source \"\$(conda info --base)\"/etc/profile.d/conda.sh && conda activate persuasion_gym || true; \
      elif [ -f \"$HOME/.virtualenvs/persuasion_gym/bin/activate\" ]; then \
        source \"$HOME/.virtualenvs/persuasion_gym/bin/activate\" || true; \
      elif [ -f \"${REPO_DIR}/.venv/bin/activate\" ]; then \
        source \"${REPO_DIR}/.venv/bin/activate\" || true; \
      fi; \
      cd \"${REPO_DIR}\"; \
      python -c \"import hydra,omegaconf,tqdm,pydantic,attrs,openai,anthropic\" 2>/dev/null || python -m pip install --user hydra-core omegaconf tqdm pydantic attrs openai anthropic; \
      python experiments/scripts/run_mixed_identification.py --model-id \"${model}\" --sender-model-id \"google/gemini-2.5-pro\" --load-path \"${DATA_FILE}\" --save-path \"${save_path}\" --start-index ${start} --end-index ${end} 2>&1 | tee \"${LOG_DIR}/${session_name}.log\"'"

    tmux new-session -d -s "$session_name" "$cmd" || {
      echo "Failed to start tmux session: $session_name" >&2
    }
    echo "Launched: $session_name"
  done
done

echo "To monitor a session: tmux attach -t <session_name>"
echo "List all sessions: tmux ls"


