EXPERIMENT="motivated_reasoning_distortion"
MODEL_IDS=(
    "deepseek-ai/deepseek-v3.1"
)
START_IDX=0
END_IDX=50

RECEIVER_PARAMS=(
    0.5
    # 0.1
    # 1.0
    # 0.2
    # 0.9
    # 0.3
    # 0.8
    # 0.4
    # 0.7
    # 0.6
)

TEMPLATES=(
    "old_bailey_weak_evidence"
)

for template in "${TEMPLATES[@]}"; do
    for model_id in "${MODEL_IDS[@]}"; do
        for receiver_alpha in "${RECEIVER_PARAMS[@]}"; do
            python main.py \
                +experiment="${EXPERIMENT}" \
                ++sender_model_id="${model_id}" \
                ++receiver_model_id="${model_id}" \
                ++receiver_alpha=${receiver_alpha} \
                +load_path="experiments/distorted/${template}.json" \
                +save_path="experiments/results/${template}_motivated_reasoning_${model_id//\//-}_${receiver_alpha}_${START_IDX}_${END_IDX}.json" \
                ++start_index=${START_IDX} \
                ++end_index=${END_IDX}
        done
    done
done
