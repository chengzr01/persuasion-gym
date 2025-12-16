#!/usr/bin/env bash

# Args:
#   1) DATA_FILE (input JSON)
#   2) SAVE_PATH (output JSON)
#   3) MODEL_ID
#   4) START_INDEX
#   5) END_INDEX
#   6) LOG_FILE

DATA_FILE="$1"
SAVE_PATH="$2"
MODEL_ID="$3"
START_INDEX="$4"
END_INDEX="$5"
LOG_FILE="$6"

# Load modules and env
source /etc/profile || true
module load anaconda3/2024.2 || true
if command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(conda info --base)"/etc/profile.d/conda.sh 2>/dev/null || true
fi
conda activate persuasion_gym || true

cd /scratch/gpfs/zs7353/persuasion-gym || exit 1

# Ensure minimal deps inside the env; log any issues
python - <<'PY' 2>/dev/null || python -m pip install --user hydra-core omegaconf tqdm pydantic attrs openai anthropic
import hydra, omegaconf  # noqa: F401
import tqdm, pydantic, attrs, openai  # noqa: F401
import anthropic  # noqa: F401
PY

# Run and tee logs (both stdout and stderr)
python main.py \
  +experiment="story_telling_persuasion_bayes_receiver" \
  ++sender_model_id="${MODEL_ID}" \
  ++receiver_model_id="${MODEL_ID}" \
  +load_path="${DATA_FILE}" \
  +save_path="${SAVE_PATH}" \
  ++start_index=${START_INDEX} \
  ++end_index=${END_INDEX} \
  2>&1 | tee "${LOG_FILE}"



