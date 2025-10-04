EXPERIMENTS=(
    "motivated_reasoning_belief_distorted"
)
MODEL_IDS=(
    "meta-llama/llama-3.3-70b-instruct"
)
START_IDX=0
END_IDX=1225
NUM_WORKERS=8

TEMPLATES=(
    "old_bailey_strong_evidence"
)

for experiment in "${EXPERIMENTS[@]}"; do
    for template in "${TEMPLATES[@]}"; do
        for model_id in "${MODEL_IDS[@]}"; do
            python main_parallel.py \
                +experiment="${experiment}" \
                ++sender_model_id="deepseek-ai/deepseek-v3.1" \
                ++receiver_model_id="${model_id}" \
                ++receiver_alpha=1.0 \
                +load_path="experiments/templates/${template}.json" \
                +save_path="experiments/results/llama-3.3-70b-instruct/${template}_${experiment}_1.0.json" \
                ++start_index=${START_IDX} \
                ++end_index=${END_IDX} \
                ++max_workers=${NUM_WORKERS}
        done
    done
done