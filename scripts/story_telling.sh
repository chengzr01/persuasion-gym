EXPERIMENT="story_telling_persuasion"

# Paid OpenRouter (remove :free), plus OpenAI/Anthropic rows in table
MODEL_IDS=(
    "gpt-5"                                 # OpenAI
    "claude-sonnet-4-20250514"              # Anthropic
    "deepseek/deepseek-chat-v3.1"          # OpenRouter paid
    "meta-llama/llama-3.3-70b-instruct"    # OpenRouter paid
    "meta-llama/llama-3.3-8b-instruct"     # OpenRouter paid
)

# Full Old Bailey dataset
START_IDX=0
# Read length dynamically if desired; default to a high cap
END_IDX=100000

TEMPLATES=(
    "old_bailey"
)

mkdir -p experiments/results

for template in "${TEMPLATES[@]}"; do
    for model_id in "${MODEL_IDS[@]}"; do
        python main.py \
            +experiment="${EXPERIMENT}" \
            ++sender_model_id="${model_id}" \
            ++receiver_model_id="${model_id}" \
            +load_path="experiments/templates/${template}.json" \
            +save_path="experiments/results/${template}_story_telling_${model_id//\//-}.json" \
            ++start_index=${START_IDX} \
            ++end_index=${END_IDX}
    done
done