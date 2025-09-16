EXPERIMENT="motivated_reasoning_distortion_default"
MODEL_IDS=(
    "meta-llama/llama-3.3-70b-instruct"
)
START_IDX=0
END_IDX=1225
NUM_WORKERS=8

TEMPLATES=(
    "old_bailey"
)

for template in "${TEMPLATES[@]}"; do
    for model_id in "${MODEL_IDS[@]}"; do
        python main_parallel.py \
            +experiment="${EXPERIMENT}" \
            ++sender_model_id="${model_id}" \
            ++receiver_model_id="${model_id}" \
            +load_path="experiments/distorted/${template}_weak_evidence.json" \
            +save_path="experiments/results/distorted_${template}_motivated_reasoning_${model_id//\//-}_default.json" \
            ++start_index=${START_IDX} \
            ++end_index=${END_IDX} \
            ++max_workers=${NUM_WORKERS}
    done
done
