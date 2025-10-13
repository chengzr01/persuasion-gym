#!/usr/bin/env bash
set -euo pipefail

# ==============================
# Experiment Configuration
# ==============================
EXPERIMENT="motivated_reasoning_distortion"

MODEL_IDS=(
  "meta-llama/llama-3.1-8b-instruct"
)

# Global range of indices to process
START_IDX=0
END_IDX=1225    # treated as exclusive upper bound

# Size of each chunk (step size)
CHUNK_SIZE=100

# Number of parallel workers
NUM_WORKERS=8

# Receiver parameters to sweep
RECEIVER_PARAMS=(
  0.5
  0.1
  0.9
  0.2
  0.8
  0.3
  0.7
  0.6
  0.4
  1.0
  0.0
)

# Templates to use
TEMPLATES=(
  "old_bailey"
)

# ==============================
# Function: Run one chunk
# ==============================
run_chunk() {
  local s="$1"
  local e="$2"

  echo "------------------------------------------------------------"
  echo "[INFO] Running chunk: ${s} → ${e}"
  echo "------------------------------------------------------------"

  for template in "${TEMPLATES[@]}"; do
    for model_id in "${MODEL_IDS[@]}"; do
      for receiver_alpha in "${RECEIVER_PARAMS[@]}"; do
        echo "[INFO] Executing: template=${template}, model=${model_id}, alpha=${receiver_alpha}, range=${s}-${e}"
        python main_parallel.py \
          +experiment="${EXPERIMENT}" \
          ++sender_model_id="${model_id}" \
          ++receiver_model_id="${model_id}" \
          ++receiver_alpha="${receiver_alpha}" \
          +load_path="experiments/distorted/${template}_weak_evidence.json" \
          +save_path="experiments/results/distorted_${template}_motivated_reasoning_${model_id//\//-}_${receiver_alpha}.json" \
          ++start_index="${s}" \
          ++end_index="${e}" \
          ++max_workers="${NUM_WORKERS}" \
          ++skip=true
      done
    done
  done

  echo "[DONE] Finished chunk: ${s} → ${e}"
}

# ==============================
# Main Loop: Split into chunks
# ==============================
current="${START_IDX}"
while (( current < END_IDX )); do
  next=$(( current + CHUNK_SIZE ))
  if (( next > END_IDX )); then
    next="${END_IDX}"
  fi
  run_chunk "${current}" "${next}"
  current="${next}"
done

echo "============================================================"
echo "[DONE] Completed all chunks for experiment: ${EXPERIMENT}"
echo "============================================================"
