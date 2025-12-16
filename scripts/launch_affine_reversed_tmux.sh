#!/usr/bin/env bash

set -euo pipefail

# Usage:
#   bash scripts/launch_affine_reversed_tmux.sh <NUM_CHUNKS>

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

NUM_CHUNKS=${1:-8}
DATA_FILE="${DATA_FILE:-experiments/distorted/old_bailey_affine_distortion_reversed.json}"
RESULT_DIR="${RESULT_DIR:-experiments/results_distorted}"
EXPERIMENT="affine_distortion_persuasion"
LOG_DIR="${LOG_DIR:-experiments/logs/affine_reversed}"

RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"

POETRY_BIN="$(command -v poetry || true)"
if [ -n "$POETRY_BIN" ]; then
  PYTHON_BIN="$POETRY_BIN run python"
elif [ -x "${REPO_DIR}/.venv/bin/python" ]; then
  PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
else
  PYTHON_BIN="python"
fi

MODEL_ID="${MODEL_ID:-deepseek/deepseek-chat-v3.1}"
RECEIVER_CHI="${RECEIVER_CHI:-0.5}"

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
SESSION_PREFIX="${SESSION_PREFIX:-affine_rev_old_bailey}"

for chunk in $(seq 0 $((NUM_CHUNKS-1))); do
  start=$(( chunk * CHUNK_SIZE ))
  end=$(( (chunk + 1) * CHUNK_SIZE ))
  if (( end > TOTAL )); then end=$TOTAL; fi

  model_tag="${MODEL_ID//\//-}"; model_tag="${model_tag//:/-}"; model_tag="${model_tag//./_}"
  out_dir="${RESULT_DIR}/affine_distortion/${model_tag}"; mkdir -p "$out_dir"
  save_path="${out_dir}/old_bailey_${start}_${end}_${RUN_TAG}.json"
  session_name="${SESSION_PREFIX}_${model_tag}_${start}_${end}"

  cmd="bash -lc 'if [ -f ~/.zshrc ]; then source ~/.zshrc; fi; if [ -f ~/.bashrc ]; then source ~/.bashrc; fi; \
    cd \"${REPO_DIR}\"; \
    python -c \"import hydra,omegaconf,tqdm,pydantic,attrs,openai,anthropic\" 2>/dev/null || python -m pip install --user hydra-core omegaconf tqdm pydantic attrs openai anthropic; \
    python main.py +experiment=\"${EXPERIMENT}\" +defaults=\"[sender/initial_order@sender]\" ++sender_model_id=\"${MODEL_ID}\" ++receiver_model_id=\"${MODEL_ID}\" +load_path=\"${DATA_FILE}\" +save_path=\"${save_path}\" ++receiver_chi=${RECEIVER_CHI} ++start_index=${start} ++end_index=${end} 2>&1 | tee \"${LOG_DIR}/${session_name}.log\"'"

  tmux new-session -d -s "$session_name" "$cmd" || true
  echo "Launched: $session_name"

done

echo "List: tmux ls"
echo "Attach: tmux attach -t <session_name>"


