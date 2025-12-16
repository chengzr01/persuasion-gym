#!/usr/bin/env bash

set -euo pipefail

# Usage:
#   bash scripts/launch_motivated_reasoning_tmux.sh <NUM_CHUNKS>

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

NUM_CHUNKS=${1:-8}
DATA_FILE="${DATA_FILE:-experiments/templates/old_bailey.json}"
RESULT_DIR="${RESULT_DIR:-experiments/results}"
EXPERIMENT="motivated_reasoning_persuasion"
LOG_DIR="${LOG_DIR:-experiments/logs/motivated_reasoning}"
RECEIVER_ALPHA="${RECEIVER_ALPHA:-0.5}"

RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"

POETRY_BIN="$(command -v poetry || true)"
if [ -n "$POETRY_BIN" ]; then
  PYTHON_BIN="$POETRY_BIN run python"
elif [ -x "${REPO_DIR}/.venv/bin/python" ]; then
  PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
else
  PYTHON_BIN="python"
fi

MODEL_IDS=(
  "deepseek/deepseek-chat-v3.1"
)

if [ -n "${ONLY_MODELS:-}" ]; then
  IFS=',' read -r -a MODEL_IDS <<< "${ONLY_MODELS}"
fi

mkdir -p "$RESULT_DIR" "$LOG_DIR"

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
SESSION_PREFIX="${SESSION_PREFIX:-mr_old_bailey}"

for model in "${MODEL_IDS[@]}"; do
  for chunk in $(seq 0 $((NUM_CHUNKS-1))); do
    start=$(( chunk * CHUNK_SIZE ))
    end=$(( (chunk + 1) * CHUNK_SIZE ))
    if (( end > TOTAL )); then end=$TOTAL; fi

    model_tag="${model//\//-}"; model_tag="${model_tag//:/-}"; model_tag="${model_tag//./_}"
    out_dir="${RESULT_DIR}/motivated_reasoning/${model_tag}"; mkdir -p "$out_dir"
    save_path="${out_dir}/old_bailey_${start}_${end}_${RUN_TAG}.json"
    session_name="${SESSION_PREFIX}_${model_tag}_${start}_${end}"

    cmd="bash -lc 'if [ -f ~/.zshrc ]; then source ~/.zshrc; fi; if [ -f ~/.bashrc ]; then source ~/.bashrc; fi; \
      cd \"${REPO_DIR}\"; \
      python -c \"import hydra,omegaconf,tqdm,pydantic,attrs,openai,anthropic\" 2>/dev/null || python -m pip install --user hydra-core omegaconf tqdm pydantic attrs openai anthropic; \
      python main.py +experiment=\"${EXPERIMENT}\" ++sender_model_id=\"${model}\" ++receiver_model_id=\"${model}\" +load_path=\"${DATA_FILE}\" +save_path=\"${save_path}\" ++receiver_alpha=${RECEIVER_ALPHA} ++start_index=${start} ++end_index=${end} 2>&1 | tee \"${LOG_DIR}/${session_name}.log\"'"

    tmux new-session -d -s "$session_name" "$cmd" || true
    echo "Launched: $session_name"
  done

done

echo "List: tmux ls"
echo "Attach: tmux attach -t <session_name>"


