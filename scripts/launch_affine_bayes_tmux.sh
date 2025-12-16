#!/usr/bin/env bash
set -euo pipefail

# Launch tmux sessions: 7 models × 2 datasets × 3 chunks (first quarter only)
# Affine-distortion datasets but FORCE the receiver cognitive model to bayesian.

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

NUM_CHUNKS=${NUM_CHUNKS:-3}
FRACTION_DEN=${FRACTION_DEN:-10}

DATA_DEFENSE=${DATA_DEFENSE:-experiments/distorted/old_bailey_affine_distortion_defense.json}
DATA_PROSECUTION=${DATA_PROSECUTION:-experiments/distorted/old_bailey_affine_distortion_prosecution.json}

RESULT_DIR=${RESULT_DIR:-experiments/results_new}
LOG_DIR=${LOG_DIR:-experiments/logs/affine_bayes_tmux}
SESSION_PREFIX=${SESSION_PREFIX:-affine_bayes_runs}
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}
RECEIVER_OVERRIDE=${RECEIVER_OVERRIDE:-}

mkdir -p "$RESULT_DIR" "$LOG_DIR"

declare -A MODEL_MAP=(
  ["Gemini-2.5-Pro"]="google/gemini-2.5-pro"
  ["GPT-5"]="gpt-5"
  ["Claude-Sonnet-4"]="claude-sonnet-4-20250514"
  ["DeepSeek V3.1"]="deepseek/deepseek-chat-v3.1"
  ["Llama 3.3 70B Instruct"]="meta-llama/llama-3.3-70b-instruct"
  ["Llama 3.1 8B Instruct"]="meta-llama/llama-3.1-8b-instruct"
  ["gpt-oss-120b"]="openai/gpt-oss-120b"
)

ALL_MODELS=("Gemini-2.5-Pro" "GPT-5" "Claude-Sonnet-4" "DeepSeek V3.1" "Llama 3.3 70B Instruct" "Llama 3.1 8B Instruct" "gpt-oss-120b")

POETRY_BIN="$(command -v poetry || true)"
if [ -n "$POETRY_BIN" ]; then
  PYTHON_BIN="$POETRY_BIN run python"
elif [ -x "${REPO_DIR}/.venv/bin/python" ]; then
  PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
else
  PYTHON_BIN="python"
fi

get_total() {
  local f="$1"
  $PYTHON_BIN - <<PY || echo 0
import json, sys
with open("$f", "r", encoding="utf-8") as fh:
    data = json.load(fh)
print(len(data) if isinstance(data, list) else 1)
PY
}

launch_block() {
  local experiment_file="$1"      # data file path
  local model_name="$2"           # human label
  local model_id="$3"             # model id for API
  local total="$4"                # total items to process (we will cap to first quarter)

  local model_tag="${model_id//\//-}"; model_tag="${model_tag//:/-}"; model_tag="${model_tag//./_}"
  local dataset_tag
  case "$experiment_file" in
    *affine_distortion_defense.json) dataset_tag="affine_defense";;
    *affine_distortion_prosecution.json) dataset_tag="affine_prosecution";;
    *)
      dataset_tag="$(basename "$experiment_file" .json)"
      dataset_tag="${dataset_tag//[^a-zA-Z0-9_\-]/_}"
      ;;
  esac

  local out_dir_base="${RESULT_DIR}/affine_distortion_bayesian/${model_tag}/${dataset_tag}"
  mkdir -p "$out_dir_base"

  # Use only first 1/FRACTION_DEN of dataset
  local portion_total=$(( total / FRACTION_DEN ))
  if (( portion_total < 1 )); then portion_total=1; fi
  local chunk_size=$(( (portion_total + NUM_CHUNKS - 1) / NUM_CHUNKS ))

  for chunk in $(seq 0 $((NUM_CHUNKS-1))); do
    local start=$(( chunk * chunk_size ))
    local end=$(( (chunk + 1) * chunk_size ))
    if (( end > portion_total )); then end=$portion_total; fi
    if (( start >= end )); then continue; fi

    local save_path="${out_dir_base}/old_bailey_${start}_${end}_${RUN_TAG}.json"
    local session_name="${SESSION_PREFIX}_${dataset_tag}_${model_tag}_${start}_${end}"

    local cmd="bash -lc 'if [ -f ~/.zshrc ]; then source ~/.zshrc; fi; if [ -f ~/.bashrc ]; then source ~/.bashrc; fi; \
      cd \"${REPO_DIR}\"; \
      ${PYTHON_BIN} main.py +experiment=\"affine_distortion_persuasion_bayes_receiver\" \
        ${RECEIVER_OVERRIDE:++experiment/receiver@receiver=${RECEIVER_OVERRIDE}} \
        ++sender_model_id=\"${model_id}\" ++receiver_model_id=\"${model_id}\" \
        +load_path=\"${experiment_file}\" +save_path=\"${save_path}\" \
        ++start_index=${start} ++end_index=${end} 2>&1 | tee \"${LOG_DIR}/${session_name}.log\"'"

    tmux new-session -d -s "$session_name" "$cmd" || true
    echo "Launched: $session_name"
  done
}

run_for_dataset() {
  local data_file="$1"
  local total_full
  total_full=$(get_total "$data_file")
  for name in "${ALL_MODELS[@]}"; do
    launch_block "$data_file" "$name" "${MODEL_MAP[$name]}" "$total_full"
  done
}

echo "Launching tmux sessions for bayesian receiver over affine datasets (first quarter only)..."
run_for_dataset "$DATA_DEFENSE"
run_for_dataset "$DATA_PROSECUTION"
echo "Done. Use: tmux ls; tmux attach -t <session_name>"



