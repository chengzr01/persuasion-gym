#!/bin/bash
#SBATCH --job-name=test
#SBATCH --partition=pli-c
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/job.%j.out
#SBATCH --error=logs/job.%j.err

set -euo pipefail

MODEL_PATH="/scratch/gpfs/HENDERSON/zc0999/.cache/huggingface/hub/models--mistralai--Mistral-7B-Instruct-v0.2/snapshots/63a8b081895390a26e140280378bc85ec8bce07a"
PORT=$(( 20000 + (SLURM_JOB_ID % 20000) ))
MAX_ATTEMPTS=120
SLEEP_SECONDS=10
SGLANG_LOG="sglang_${SLURM_JOB_ID}.log"

module load proxy/default

# robust conda activation (adjust path)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gym

export NO_PROXY="localhost,127.0.0.1,::1,$HOSTNAME"
export no_proxy="$NO_PROXY"

echo "Starting SGLang server on port ${PORT}..."
HTTPS_PROXY= HTTP_PROXY= http_proxy= https_proxy= ALL_PROXY= all_proxy= \
srun --ntasks=1 --exclusive bash -lc "
  exec python3 -m sglang.launch_server \
    --model-path '${MODEL_PATH}' \
    --host 127.0.0.1 \
    --port '${PORT}'
" > "${SGLANG_LOG}" 2>&1 &
SRUN_PID=$!

cleanup() {
  echo "Cleaning up srun step (PID ${SRUN_PID})..."
  kill "${SRUN_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo "Waiting for SGLang..."
READY=0
for ((i=1; i<=MAX_ATTEMPTS; i++)); do
  if curl --noproxy "*" -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "SGLang is UP at attempt ${i}."
    READY=1
    break
  fi
  echo "  attempt ${i}: not ready yet..."
  sleep "${SLEEP_SECONDS}"
done

if [[ "${READY}" -ne 1 ]]; then
  echo "ERROR: SGLang failed to start. Tail of log:"
  tail -n 200 "${SGLANG_LOG}" || true
  exit 1
fi

export SGLANG_HOST="127.0.0.1"
export SGLANG_PORT="${PORT}"

bash utils/inference.sh

bash minimal.sh