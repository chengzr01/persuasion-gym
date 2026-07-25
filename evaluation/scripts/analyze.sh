# Mechanistic results (oldbailey_mechanistic.sh → experiments/results_/<model>/)
MECHANISTIC_INPUT_DIR="../../experiments/results_/"
MECHANISTIC_OUTPUT_DIR="../../experiments/analysis_mechanistic/"

MECHANISTIC_MODELS=(
    "openai-gpt-5"
    "anthropic-claude-sonnet-4"
    "deepseek-deepseek-chat-v3.1"
    "openai-gpt-oss-120b"
    "meta-llama-llama-3.3-70b-instruct"
    "meta-llama-llama-3.1-8b-instruct"
)

for model in "${MECHANISTIC_MODELS[@]}"; do
    python ../analysis/analyze.py --input-dir "${MECHANISTIC_INPUT_DIR}" --output-dir "${MECHANISTIC_OUTPUT_DIR}" --model "${model}"
done