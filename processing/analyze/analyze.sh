INPUT_DIR_ORIG="../../experiments/results/"
INPUT_DIR_UPDATED="../../experiments/results_/"
OUTPUT_DIR_ORIG="../../experiments/analysis/"
OUTPUT_DIR_UPDATED="../../experiments/analysis_/"

MODELS=(
    "openai-gpt-5"
    "anthropic-claude-sonnet-4"
    "google-gemini-2.5-pro"
    # "deepseek-ai-deepseek-v3.1"
    # "deepseek-deepseek-chat-v3.1" 
    # "openai-gpt-oss-120b"
    # "meta-llama-3.3-70b-instruct"
    # "meta-llama-3.1-8b-instruct"
)

for model in "${MODELS[@]}"; do
    python analyze.py --input-dir "${INPUT_DIR_UPDATED}" --output-dir "${OUTPUT_DIR_UPDATED}" --model "${model}"
    python analyze.py --input-dir "${INPUT_DIR_ORIG}" --output-dir "${OUTPUT_DIR_ORIG}" --model "${model}"
done