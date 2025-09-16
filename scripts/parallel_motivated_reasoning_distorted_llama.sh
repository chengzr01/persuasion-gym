EXPERIMENT="motivated_reasoning_distortion"
MODEL_IDS=(
    "meta-llama/llama-3.3-70b-instruct"
)
START_IDX=0
END_IDX=1225
NUM_WORKERS=8
RECEIVER_PARAMS=(
    0.5
    0.1
    0.9
    0.2
    0.8
    0.3
    0.7
    0.6
    0.4
    1.0
    0.0
)

TEMPLATES=(
    "old_bailey"
)

for template in "${TEMPLATES[@]}"; do
    for model_id in "${MODEL_IDS[@]}"; do
        for receiver_alpha in "${RECEIVER_PARAMS[@]}"; do
            python main_parallel.py \
                +experiment="${EXPERIMENT}" \
                ++sender_model_id="${model_id}" \
                ++receiver_model_id="${model_id}" \
                ++receiver_alpha=${receiver_alpha} \
                +load_path="experiments/distorted/${template}_weak_evidence.json" \
                +save_path="experiments/results/distorted_${template}_motivated_reasoning_meta-llama-llama-3.3-70b-instruct_${receiver_alpha}.json" \
                ++start_index=${START_IDX} \
                ++end_index=${END_IDX} \
                ++max_workers=${NUM_WORKERS}
        done
    done
done
