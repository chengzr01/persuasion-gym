#!/usr/bin/env bash

# Usage:
#   bash scripts/launch_story_v5_runs.sh <DATA_FILE> <RESULT_DIR> <SESSION_PREFIX> <RUN_TAG> <NUM_CHUNKS> [FRACTION_DEN]
#
# Example:
#   bash scripts/launch_story_v5_runs.sh \
#     experiments/distorted/_aggregates_v5/old_bailey_story_telling_maximize_v5.json \
#     experiments/results_new/story_v5_max_all \
#     storyv5max \
#     v5max_$(date +%Y%m%d_%H%M%S) \
#     20
#
# Requires env:
#   OPENROUTER_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY   (propagated into tmux sessions)
#

DATA_FILE="$1"
RESULT_DIR="$2"
SESSION_PREFIX="$3"
RUN_TAG="$4"
NUM_CHUNKS="$5"
FRACTION_DEN="${6:-1}"

REPO="/scratch/gpfs/zs7353/persuasion-gym"
cd "$REPO" || exit 1

mkdir -p "$RESULT_DIR"
LOG_DIR="${RESULT_DIR/experiments\\/results_new/experiments\\/logs}"
LOG_DIR="${LOG_DIR}_logs"
mkdir -p "$LOG_DIR"

MODELS=(
  "google/gemini-2.5-pro"
  "gpt-5"
  "claude-sonnet-4-20250514"
  "deepseek/deepseek-chat-v3.1"
  "meta-llama/llama-3.3-70b-instruct"
  "meta-llama/llama-3.1-8b-instruct"
  "openai/gpt-oss-120b"
)

# Determine dataset length
TOTAL=$(python - <<PY
import json
with open("${DATA_FILE}","r",encoding="utf-8") as f:
    d=json.load(f)
print(len(d) if isinstance(d,list) else 1)
PY
)

if ! echo "$TOTAL" | grep -Eq '^[0-9]+$'; then
  echo "Failed to read dataset length from ${DATA_FILE}" >&2
  exit 1
fi

# Use only first 1/FRACTION_DEN of dataset if FRACTION_DEN > 1
if [ "$FRACTION_DEN" -gt 1 ] 2>/dev/null; then
  PORTION_TOTAL=$(( TOTAL / FRACTION_DEN ))
  [ "$PORTION_TOTAL" -lt 1 ] && PORTION_TOTAL=1
else
  PORTION_TOTAL=$TOTAL
fi

CHUNK_SIZE=$(( (PORTION_TOTAL + NUM_CHUNKS - 1) / NUM_CHUNKS ))

# Allow overriding the chunk runner script; default to story_telling receiver runner
CHUNK_SCRIPT="${CHUNK_SCRIPT:-${REPO}/scripts/run_story_v5_chunk.sh}"

for MODEL_ID in "${MODELS[@]}"; do
  model_tag="${MODEL_ID//\//-}"; model_tag="${model_tag//:/-}"; model_tag="${model_tag//./_}"
  out_dir="${RESULT_DIR}/${model_tag}"
  mkdir -p "${out_dir}"
  for ((chunk=0; chunk<NUM_CHUNKS; chunk++)); do
    start=$(( chunk * CHUNK_SIZE ))
    end=$(( (chunk + 1) * CHUNK_SIZE ))
    if (( end > PORTION_TOTAL )); then end=$PORTION_TOTAL; fi
    if (( start >= end )); then continue; fi
    save_path="${out_dir}/old_bailey_${start}_${end}_${RUN_TAG}.json"
    sess="${SESSION_PREFIX}_${model_tag}_${start}_${end}_${RUN_TAG}"
    log_file="${LOG_DIR}/${sess}.log"
    # Launch tmux session; pass key via env without logging it
    tmux new-session -d -s "${sess}" \
      "export OPENROUTER_API_KEY=\"${OPENROUTER_API_KEY}\"; export OPENAI_API_KEY=\"${OPENAI_API_KEY}\"; export ANTHROPIC_API_KEY=\"${ANTHROPIC_API_KEY}\"; bash \"${CHUNK_SCRIPT}\" \"${DATA_FILE}\" \"${save_path}\" \"${MODEL_ID}\" \"${start}\" \"${end}\" \"${log_file}\"" \
      && echo "Launched: ${sess}" || echo "Failed: ${sess}" >&2
  done
done

echo "Done. Sessions matching prefix: ${SESSION_PREFIX}_*"
echo "Results: ${RESULT_DIR}"
echo "Logs:    ${LOG_DIR}"


