#!/bin/bash
#SBATCH --job-name=sglang_openai
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=job.%j.out
#SBATCH --error=job.%j.err

set -euo pipefail

echo "===== SLURM JOB START ====="
date
echo "NODE: $HOSTNAME"
echo "JOB ID: ${SLURM_JOB_ID:-unknown}"

###########################
# 0. Configurable settings
###########################

MODEL_PATH="/scratch/gpfs/HENDERSON/zs7353/legacy/persuasion-gym/verl_training/checkpoints/sender_llama3.1-8b/global_step_100_hf"
PORT=30000
MAX_ATTEMPTS=30      # 30 * 10s = 5 minutes max wait
SLEEP_SECONDS=10
SGLANG_LOG="sglang_${SLURM_JOB_ID:-noid}.log"

###########################
# 1. Modules & environment
###########################

module load proxy/default      # proxy for OpenAI requests

# If your conda needs initialization, uncomment:
# source ~/.bashrc
conda activate gym

# Ensure local traffic to this node does NOT go through the proxy
export NO_PROXY="localhost,127.0.0.1,::1,$HOSTNAME"
export no_proxy="$NO_PROXY"

echo "HOSTNAME = $HOSTNAME"
echo "NO_PROXY = $NO_PROXY"
echo "=== proxy env ==="
env | grep -i proxy || echo "no proxy env found"

###########################
# 2. Start SGLang server
###########################

echo "Starting SGLang server on port ${PORT}..."
echo "Model path: ${MODEL_PATH}"
echo "Log file:   ${SGLANG_LOG}"

# Important:
# - Use host 127.0.0.1 so warmup requests stay local and respect NO_PROXY
# - Clear proxy vars ONLY for the SGLang process to avoid 403 from cluster proxy
HTTPS_PROXY= HTTP_PROXY= http_proxy= https_proxy= ALL_PROXY= all_proxy= \
srun --ntasks=1 --exclusive \
  python3 -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    > "${SGLANG_LOG}" 2>&1 &

SGLANG_PID=$!
echo "SGLang PID = ${SGLANG_PID}"

# Make sure we always clean up the server on exit
cleanup() {
    echo "Cleaning up SGLang (PID ${SGLANG_PID})..."
    kill "${SGLANG_PID}" 2>/dev/null || true
}
trap cleanup EXIT

###########################
# 3. Wait for SGLang to be ready
###########################

echo "Waiting for SGLang to be ready on 127.0.0.1:${PORT}..."

READY=0
for ((i=1; i<=MAX_ATTEMPTS; i++)); do
    if curl -s "http://127.0.0.1:${PORT}/v1/chat/completions" \
         -H 'Content-Type: application/json' \
         --data '{"model": "dummy", "messages": [{"role":"user","content":"ping"}]}' \
         >/dev/null 2>&1; then
        echo "SGLang is UP at attempt ${i}."
        READY=1
        break
    fi
    echo "  attempt ${i}: SGLang not ready yet..."
    sleep "${SLEEP_SECONDS}"
done

if [[ "${READY}" -ne 1 ]]; then
    echo "ERROR: SGLang failed to start on port ${PORT}."
    echo "Check ${SGLANG_LOG} for details."
    exit 1
fi

###########################
# 4. Run your main program
###########################

echo "===== RUNNING minimal.sh ====="

# Pass SGLang connection info to the script, in case you want to read it in Python
export SGLANG_HOST="127.0.0.1"
export SGLANG_PORT="${PORT}"

bash minimal.sh
CODE=$?
echo "minimal.sh exit code: ${CODE}"

###########################
# 5. Done
###########################

echo "===== SLURM JOB END ====="
date
exit "${CODE}"
