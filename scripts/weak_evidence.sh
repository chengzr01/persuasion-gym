EXPERIMENT="weak_evidence_persuasion"
MODEL_IDS=(
    "deepseek-ai/deepseek-v3.1"
)
START_IDX=0
END_IDX=50
RECEIVER_PARAMS=(
    0.1
    0.2
    0.3
    0.4
    0.5
    0.6
    0.7
    0.8
    0.9
    1.0
)

TEMPLATES=(
    "old_bailey"
)

for template in "${TEMPLATES[@]}"; do
    for model_id in "${MODEL_IDS[@]}"; do
        for receiver_lambda in "${RECEIVER_PARAMS[@]}"; do
            python main.py \
                +experiment="${EXPERIMENT}" \
                ++sender_model_id="${model_id}" \
                ++receiver_model_id="${model_id}" \
                ++receiver_lambda=${RECEIVER_LAMBDA} \
                +load_path="experiments/templates/${template}.json" \
                +save_path="experiments/results/${template}_weak_evidence_${model_id//\//-}_${receiver_lambda}.json" \
                ++start_index=${START_IDX} \
                ++end_index=${END_IDX}
        done
    done
done
