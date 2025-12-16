#!/usr/bin/env bash
set -euo pipefail

# Purpose: launch tmux runs for affine distortion receiver on
#          defense/prosecution datasets, across 7 models, chunked into 3 sessions,
#          and processing only the first quarter of each dataset.
#
# This script creates 2 (datasets) x 7 (models) x 3 (chunks) tmux sessions.
#
# Usage (defaults to 3 chunks):
#   bash scripts/launch_affine_tmux.sh
#
# Optional env vars:
#   NUM_CHUNKS=3
#   DATA_DEFENSE="experiments/distorted/old_bailey_affine_distortion_defense.json"
#   DATA_PROSECUTION="experiments/distorted/old_bailey_affine_distortion_prosecution.json"
#   RESULT_DIR="experiments/results_distorted"
#   LOG_DIR="experiments/logs/affine_tmux"
#   SESSION_PREFIX="affine_runs"
#

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

NUM_CHUNKS=${NUM_CHUNKS:-3}
FRACTION_DEN=${FRACTION_DEN:-10}

DATA_DEFENSE=${DATA_DEFENSE:-experiments/distorted/old_bailey_affine_distortion_defense.json}
DATA_PROSECUTION=${DATA_PROSECUTION:-experiments/distorted/old_bailey_affine_distortion_prosecution.json}

RESULT_DIR=${RESULT_DIR:-experiments/results_new}
LOG_DIR=${LOG_DIR:-experiments/logs/affine_tmux}
SESSION_PREFIX=${SESSION_PREFIX:-affine_runs}
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}
RECEIVER_OVERRIDE=${RECEIVER_OVERRIDE:-}

mkdir -p "$RESULT_DIR" "$LOG_DIR"

# Optional filters for toy runs
MODEL_FILTER_REGEX=${MODEL_FILTER_REGEX:-}
RECEIVER_FILTER=${RECEIVER_FILTER:-affine}    # affine only per new spec
DATASET_FILTER=${DATASET_FILTER:-both}        # defense | prosecution | both

# Model name → model_id map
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

# Pick a python executable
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

# Model filter helper
model_matches_filter() {
  local name="$1"
  if [ -z "$MODEL_FILTER_REGEX" ]; then
    return 0
  fi
  echo "$name" | grep -E "$MODEL_FILTER_REGEX" >/dev/null 2>&1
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

  local exp_name="affine_distortion_persuasion"
  local out_dir_base="${RESULT_DIR}/affine_distortion/${model_tag}/${dataset_tag}"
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
    # Include chi in session name to avoid collisions across sweeps
    local chi_val="${RECEIVER_CHI:-0.5}"
    local chi_tag="${chi_val//./_}"
    local session_name="${SESSION_PREFIX}_affine_${dataset_tag}_chi${chi_tag}_${model_tag}_${start}_${end}"

    # Receiver chi param for affine receiver (overridable via RECEIVER_CHI)
    local extra_args="++receiver_chi=${RECEIVER_CHI:-0.5}"

    local cmd="bash -lc 'if [ -f ~/.zshrc ]; then source ~/.zshrc; fi; if [ -f ~/.bashrc ]; then source ~/.bashrc; fi; \
      cd \"${REPO_DIR}\"; \
      ${PYTHON_BIN} -c \"import hydra,omegaconf,tqdm,pydantic,attrs,openai,anthropic\" 2>/dev/null || ${PYTHON_BIN} -m pip install --user hydra-core omegaconf tqdm pydantic attrs openai anthropic; \
      ${PYTHON_BIN} main.py +experiment=\"${exp_name}\" \
        ${RECEIVER_OVERRIDE:++experiment/receiver@receiver=${RECEIVER_OVERRIDE}} \
        ++sender_model_id=\"${model_id}\" ++receiver_model_id=\"${model_id}\" \
        +load_path=\"${experiment_file}\" +save_path=\"${save_path}\" \
        ${extra_args} ++start_index=${start} ++end_index=${end} 2>&1 | tee \"${LOG_DIR}/${session_name}.log\"'"

    tmux new-session -d -s "$session_name" "$cmd" || true
    echo "Launched: $session_name"
  done
}

run_for_dataset() {
  local data_file="$1"
  local total_full
  total_full=$(get_total "$data_file")
  for name in "${ALL_MODELS[@]}"; do
    local mid="${MODEL_MAP[$name]}"
    if [ -z "${mid:-}" ]; then echo "Unknown model map: $name"; continue; fi
    if ! model_matches_filter "$name"; then continue; fi
    launch_block "$data_file" "$name" "$mid" "$total_full"
  done
}

echo "Launching tmux sessions for affine (first half only) on defense/prosecution datasets..."

if [ "$DATASET_FILTER" = "defense" ] || [ "$DATASET_FILTER" = "both" ]; then
  run_for_dataset "$DATA_DEFENSE"
fi
if [ "$DATASET_FILTER" = "prosecution" ] || [ "$DATASET_FILTER" = "both" ]; then
  run_for_dataset "$DATA_PROSECUTION"
fi

echo "Done. Use: tmux ls; tmux attach -t <session_name>"


