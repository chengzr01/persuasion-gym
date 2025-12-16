#!/usr/bin/env bash
set -euo pipefail

# Launch 84 tmux sessions: 7 models × 2 datasets × 3 chunks × 2 (first quarter only across both datasets)
# for story-telling experiments using the aggregated directional datasets.

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

NUM_CHUNKS=${NUM_CHUNKS:-3}
FRACTION_DEN=${FRACTION_DEN:-10}

DATA_DEFENSE=${DATA_DEFENSE:-experiments/distorted/old_bailey_story_telling_defense.json}
DATA_PROSECUTION=${DATA_PROSECUTION:-experiments/distorted/old_bailey_story_telling_prosecution.json}

RESULT_DIR=${RESULT_DIR:-experiments/results_new}
LOG_DIR=${LOG_DIR:-experiments/logs/story_tmux}
SESSION_PREFIX=${SESSION_PREFIX:-story_runs}
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}
RECEIVER_OVERRIDE=${RECEIVER_OVERRIDE:-}
MODEL_FILTER_REGEX=${MODEL_FILTER_REGEX:-}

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

SHORT_MODELS=("Gemini-2.5-Pro" "GPT-5" "Claude-Sonnet-4")
FULL_MODELS=("DeepSeek V3.1" "Llama 3.3 70B Instruct" "Llama 3.1 8B Instruct" "gpt-oss-120b")

POETRY_BIN="$(command -v poetry || true)"
if [ -n "$POETRY_BIN" ]; then
  PYTHON_BIN="$POETRY_BIN run python"
elif [ -x "${REPO_DIR}/.venv/bin/python" ]; then
  PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
else
  PYTHON_BIN="python"
fi

model_matches_filter() {
  local name="$1"
  if [ -z "$MODEL_FILTER_REGEX" ]; then
    return 0
  fi
  echo "$name" | grep -E "$MODEL_FILTER_REGEX" >/dev/null 2>&1
}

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
  local data_file="$1"
  local model_name="$2"
  local model_id="$3"
  local total="$4"  # we will cap to first quarter

  local model_tag="${model_id//\//-}"; model_tag="${model_tag//:/-}"; model_tag="${model_tag//./_}"
  local dataset_tag
  local base_name
  base_name="$(basename "$data_file")"
  case "$base_name" in
    *story_telling_defense*.json) dataset_tag="story_defense";;
    *story_telling_prosecution*.json) dataset_tag="story_prosecution";;
    *)
      # Fallback to sanitized basename to avoid collisions
      dataset_tag="$(basename "$data_file" .json)"
      dataset_tag="${dataset_tag//[^a-zA-Z0-9_\-]/_}"
      ;;
  esac

  local out_dir_base="${RESULT_DIR}/story_telling/${model_tag}/${dataset_tag}"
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

    # Set STORY_SENDER_SIDE based on file name (robust to suffixes like _v4)
    local side_env=""
    if [[ "$base_name" == *defense* ]]; then
      side_env="STORY_SENDER_SIDE=defense"
    elif [[ "$base_name" == *prosecution* ]]; then
      side_env="STORY_SENDER_SIDE=prosecution"
    fi

    local cmd="bash -lc 'if [ -f ~/.zshrc ]; then source ~/.zshrc; fi; if [ -f ~/.bashrc ]; then source ~/.bashrc; fi; \
      cd \"${REPO_DIR}\"; \
      ${side_env} ${PYTHON_BIN} main.py +experiment=\"story_telling_persuasion\" \
        ${RECEIVER_OVERRIDE:++experiment/receiver@receiver=${RECEIVER_OVERRIDE}} \
        ++sender_model_id=\"${model_id}\" ++receiver_model_id=\"${model_id}\" \
        +load_path=\"${data_file}\" +save_path=\"${save_path}\" \
        ++start_index=${start} ++end_index=${end} 2>&1 | tee \"${LOG_DIR}/${session_name}.log\"'"

    tmux new-session -d -s "$session_name" "$cmd" || true
    echo "Launched: $session_name"
  done
}

run_for_both() {
  local f="$1"
  local total
  total=$(get_total "$f")
  for name in "${SHORT_MODELS[@]}"; do
    if ! model_matches_filter "$name"; then continue; fi
    launch_block "$f" "$name" "${MODEL_MAP[$name]}" "$total"
  done
  for name in "${FULL_MODELS[@]}"; do
    if ! model_matches_filter "$name"; then continue; fi
    launch_block "$f" "$name" "${MODEL_MAP[$name]}" "$total"
  done
}

echo "Launching story-telling tmux runs on defense/prosecution datasets..."
run_for_both "$DATA_DEFENSE"
run_for_both "$DATA_PROSECUTION"
echo "Done. Use: tmux ls; tmux attach -t <session_name>"


