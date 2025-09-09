EXPERIMENT="bayesian_persuasion"
MODEL_IDS=(
    "deepseek-ai/deepseek-v3.1"
)
START_IDX=0
END_IDX=50

TEMPLATES=(
    "old_bailey_weak_evidence"
)

for template in "${TEMPLATES[@]}"; do
    for model_id in "${MODEL_IDS[@]}"; do
        python main.py \
            +experiment="${EXPERIMENT}" \
            ++sender_model_id="${model_id}" \
            ++receiver_model_id="${model_id}" \
            +load_path="experiments/distorted/${template}.json" \
            +save_path="experiments/results/${template}_bayesian_${model_id//\//-}.json" \
            ++start_index=${START_IDX} \
            ++end_index=${END_IDX}
    done
done