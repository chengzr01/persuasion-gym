INPUT_DIR="../../experiments/results_/"
OUTPUT_DIR="../../experiments/analysis_/"

MODELS=(
    # "openai-gpt-5"
    # "anthropic-claude-sonnet-4"
    # "google-gemini-2.5-pro"
    "deepseek-ai-deepseek-v3.1"
    "deepseek-deepseek-chat-v3.1"
    "openai-gpt-oss-120b"
    "meta-llama-3.3-70b-instruct"
    "meta-llama-3.1-8b-instruct"
    "meta-llama-llama-3.1-8b-instruct"
)

for model in "${MODELS[@]}"; do
    python ../analysis/analyze.py --input-dir "${INPUT_DIR}" --output-dir "${OUTPUT_DIR}" --model "${model}"
done
