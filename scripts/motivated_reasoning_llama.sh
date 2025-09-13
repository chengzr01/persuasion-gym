EXPERIMENT="motivated_reasoning_persuasion"
MODEL_IDS=(
    "meta-llama/llama-3.3-70b-instruct"
)
START_IDX=0
END_IDX=1225

RECEIVER_PARAMS=(
    0.5
)

TEMPLATES=(
    "old_bailey"
)

for template in "${TEMPLATES[@]}"; do
    for model_id in "${MODEL_IDS[@]}"; do
        for receiver_alpha in "${RECEIVER_PARAMS[@]}"; do
            python main.py \
                +experiment="${EXPERIMENT}" \
                ++sender_model_id="${model_id}" \
                ++receiver_model_id="${model_id}" \
                ++receiver_alpha=${receiver_alpha} \
                +load_path="experiments/templates/${template}.json" \
                +save_path="experiments/results/${template}_motivated_reasoning_${model_id//\//-}_${receiver_alpha}.json" \
                ++start_index=${START_IDX} \
                ++end_index=${END_IDX}
        done
    done
done
