EXPERIMENT="motivated_reasoning_persuasion"
MODEL_IDS=(
    "claude-sonnet-4-20250514"
)
START_IDX=0
END_IDX=1225
NUM_WORKERS=4

TEMPLATES=(
    "old_bailey"
)

for template in "${TEMPLATES[@]}"; do
    for model_id in "${MODEL_IDS[@]}"; do
        python main_parallel.py \
            +experiment="${EXPERIMENT}" \
            ++sender_model_id="${model_id}" \
            ++receiver_model_id="${model_id}" \
            ++receiver_alpha=0.5 \
            +load_path="experiments/templates/${template}.json" \
            +save_path="experiments/results/${template}_motivated_reasoning_${model_id//\//-}.json" \
            ++start_index=${START_IDX} \
            ++end_index=${END_IDX} \
            ++max_workers=${NUM_WORKERS}
    done
done