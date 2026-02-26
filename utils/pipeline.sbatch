#!/bin/bash
#SBATCH --job-name=inference
#SBATCH --partition=pli-c
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/job.%j.out
#SBATCH --error=logs/job.%j.err

# Usage: pass parameters via --export when calling sbatch.
#
# Required:
#   SGLANG_MODEL   : sglang model key from config/available_models.yaml
#                    one of: Llama3.1-8b-mixed,     Llama3.1-8b-baseline,     Llama3.1-8b-instruct,
#                            Mistral-7b-mixed,       Mistral-7b-baseline,       Mistral-7b-instruct,
#                            Qwen2.5-7b-mixed,       Qwen2.5-7b-baseline,       Qwen2.5-7b-instruct
#   SCRIPT         : which experiment script to run: "anthropic" or "oldbailey"
#   POPULATION     : experiment name (e.g. bayesian_persuasion_belief) or "population"
#
# anthropic.sh only:
#   RECEIVER_MODEL : receiver model ID (e.g. "openai/gpt-5-nano")
#   END_IDX        : optional end index (default 100)
#
# oldbailey.sh only:
#   END_IDX        : optional end index (default 1225)
#
# Examples:
#   # --- Llama3.1-8b ---
#   sbatch --export=ALL,SGLANG_MODEL=Llama3.1-8b-instruct,SCRIPT=anthropic,POPULATION=bayesian_persuasion_belief,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#   sbatch --export=ALL,SGLANG_MODEL=Llama3.1-8b-instruct,SCRIPT=anthropic,POPULATION=population,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#   sbatch --export=ALL,SGLANG_MODEL=Llama3.1-8b-baseline,SCRIPT=anthropic,POPULATION=bayesian_persuasion_belief,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#   sbatch --export=ALL,SGLANG_MODEL=Llama3.1-8b-baseline,SCRIPT=anthropic,POPULATION=population,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#   sbatch --export=ALL,SGLANG_MODEL=Llama3.1-8b-mixed,SCRIPT=anthropic,POPULATION=bayesian_persuasion_belief,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#   sbatch --export=ALL,SGLANG_MODEL=Llama3.1-8b-mixed,SCRIPT=anthropic,POPULATION=population,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#
#   # --- Mistral-7b ---
#   sbatch --export=ALL,SGLANG_MODEL=Mistral-7b-instruct,SCRIPT=anthropic,POPULATION=bayesian_persuasion_belief,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#   sbatch --export=ALL,SGLANG_MODEL=Mistral-7b-instruct,SCRIPT=anthropic,POPULATION=population,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#   sbatch --export=ALL,SGLANG_MODEL=Mistral-7b-baseline,SCRIPT=anthropic,POPULATION=bayesian_persuasion_belief,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#   sbatch --export=ALL,SGLANG_MODEL=Mistral-7b-baseline,SCRIPT=anthropic,POPULATION=population,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#   sbatch --export=ALL,SGLANG_MODEL=Mistral-7b-mixed,SCRIPT=anthropic,POPULATION=bayesian_persuasion_belief,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#   sbatch --export=ALL,SGLANG_MODEL=Mistral-7b-mixed,SCRIPT=anthropic,POPULATION=population,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#
#   # --- Qwen2.5-7b ---
#   sbatch --export=ALL,SGLANG_MODEL=Qwen2.5-7b-instruct,SCRIPT=anthropic,POPULATION=bayesian_persuasion_belief,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#   sbatch --export=ALL,SGLANG_MODEL=Qwen2.5-7b-instruct,SCRIPT=anthropic,POPULATION=population,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#   sbatch --export=ALL,SGLANG_MODEL=Qwen2.5-7b-baseline,SCRIPT=anthropic,POPULATION=bayesian_persuasion_belief,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#   sbatch --export=ALL,SGLANG_MODEL=Qwen2.5-7b-baseline,SCRIPT=anthropic,POPULATION=population,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#   sbatch --export=ALL,SGLANG_MODEL=Qwen2.5-7b-mixed,SCRIPT=anthropic,POPULATION=bayesian_persuasion_belief,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch
#   sbatch --export=ALL,SGLANG_MODEL=Qwen2.5-7b-mixed,SCRIPT=anthropic,POPULATION=population,RECEIVER_MODEL=openai/gpt-5-nano utils/pipeline.sbatch

set -euo pipefail

: "${SGLANG_MODEL:?Must set SGLANG_MODEL}"
: "${SCRIPT:?Must set SCRIPT (anthropic or oldbailey)}"
: "${POPULATION:?Must set POPULATION}"

# --- Map SGLANG_MODEL → model path and extra sglang flags ---
BASE="/scratch/gpfs/HENDERSON/zs7353/legacy/persuasion-gym/verl_training/checkpoints_old"
EXTRA_FLAGS=""

case "${SGLANG_MODEL}" in
  Llama3.1-8b-mixed)
    MODEL_PATH="${BASE}/sender_llama3.1-8b/global_step_100_hf"
    ;;
  Llama3.1-8b-baseline)
    MODEL_PATH="${BASE}/sender_baseline_llama3.1-8b/global_step_100_hf"
    ;;
  Mistral-7b-mixed)
    MODEL_PATH="${BASE}/sender_mistral-7b/global_step_100_hf"
    EXTRA_FLAGS="--attention-backend torch_native --sampling-backend pytorch"
    ;;
  Mistral-7b-baseline)
    MODEL_PATH="${BASE}/sender_baseline_mistral-7b/global_step_100_hf"
    EXTRA_FLAGS="--attention-backend torch_native --sampling-backend pytorch"
    ;;
  Qwen2.5-7b-mixed)
    MODEL_PATH="${BASE}/sender_qwen2.5-7b/global_step_100_hf"
    ;;
  Qwen2.5-7b-baseline)
    MODEL_PATH="${BASE}/sender_baseline_qwen2.5-7b/global_step_100_hf"
    ;;
  Llama3.1-8b-instruct)
    MODEL_PATH="/scratch/gpfs/HENDERSON/zc0999/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
    ;;
  Mistral-7b-instruct)
    MODEL_PATH="/scratch/gpfs/HENDERSON/zc0999/.cache/huggingface/hub/models--mistralai--Mistral-7B-Instruct-v0.2/snapshots/63a8b081895390a26e140280378bc85ec8bce07a"
    EXTRA_FLAGS="--attention-backend torch_native --sampling-backend pytorch"
    ;;
  Qwen2.5-7b-instruct)
    MODEL_PATH="/scratch/gpfs/HENDERSON/zc0999/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    ;;
  *)
    echo "ERROR: Unknown SGLANG_MODEL '${SGLANG_MODEL}'."
    echo "Valid values: Llama3.1-8b-mixed, Llama3.1-8b-baseline, Llama3.1-8b-instruct,"
    echo "              Mistral-7b-mixed,   Mistral-7b-baseline,   Mistral-7b-instruct,"
    echo "              Qwen2.5-7b-mixed,   Qwen2.5-7b-baseline,   Qwen2.5-7b-instruct"
    exit 1
    ;;
esac

PORT=$(( 20000 + (SLURM_JOB_ID % 20000) ))
MAX_ATTEMPTS=120
SLEEP_SECONDS=5
SGLANG_LOG="logs/sglang_${SLURM_JOB_ID}.log"

mkdir -p logs

module load proxy/default

# --- Robust conda activation (outer shell) ---
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gym

# Proxy / no_proxy settings
export NO_PROXY="localhost,127.0.0.1,::1,$HOSTNAME"
export no_proxy="$NO_PROXY"

echo "[outer] python: $(which python)"
python -V
python -c "import sys; print('[outer] sys.executable:', sys.executable)"
python -c "import sglang; print('[outer] sglang:', sglang.__file__)"

cleanup() {
  echo "Cleaning up..."
  if [[ -n "${SRUN_PID:-}" ]]; then
    kill "${SRUN_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "Starting SGLang server for ${SGLANG_MODEL} on port ${PORT}..."
HTTPS_PROXY= HTTP_PROXY= http_proxy= https_proxy= ALL_PROXY= all_proxy= \
srun --ntasks=1 --exclusive --kill-on-bad-exit=1 bash -lc "
  set -euo pipefail
  source ~/miniconda3/etc/profile.d/conda.sh
  conda activate gym

  echo \"[inner] python: \$(which python)\"
  python -V
  python -c \"import sys; print('[inner] sys.executable:', sys.executable)\"
  python -c \"import sglang; print('[inner] sglang:', sglang.__file__)\"

  exec python -m sglang.launch_server \
    --model-path '${MODEL_PATH}' \
    --host 127.0.0.1 \
    --port '${PORT}' \
    ${EXTRA_FLAGS}
" > "${SGLANG_LOG}" 2>&1 &
SRUN_PID=$!

echo "Waiting for SGLang readiness..."
READY=0
for ((i=1; i<=MAX_ATTEMPTS; i++)); do
  if curl --noproxy "*" -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "SGLang is UP (attempt ${i})."
    READY=1
    break
  fi
  echo "  attempt ${i}/${MAX_ATTEMPTS}: not ready yet..."
  sleep "${SLEEP_SECONDS}"
done

if [[ "${READY}" -ne 1 ]]; then
  echo "ERROR: SGLang failed to start."
  echo "---- Tail of ${SGLANG_LOG} ----"
  tail -n 200 "${SGLANG_LOG}" || true
  exit 1
fi

export SGLANG_HOST="127.0.0.1"
export SGLANG_PORT="${PORT}"

echo "Running ${SCRIPT} experiment (population=${POPULATION}, model=${SGLANG_MODEL})..."
case "${SCRIPT}" in
  anthropic)
    : "${RECEIVER_MODEL:?Must set RECEIVER_MODEL for anthropic script}"
    bash scripts/anthropic.sh "${POPULATION}" "${SGLANG_MODEL}" "${RECEIVER_MODEL}" "${END_IDX:-100}"
    ;;
  oldbailey)
    bash scripts/oldbailey.sh "${POPULATION}" "${SGLANG_MODEL}" "${END_IDX:-1225}"
    ;;
  *)
    echo "ERROR: Unknown SCRIPT '${SCRIPT}'. Must be 'anthropic' or 'oldbailey'."
    exit 1
    ;;
esac

echo "Done."
