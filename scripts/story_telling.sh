EXPERIMENT="story_telling_persuasion"
MODEL_IDS=(
    "deepseek/deepseek-chat-v3.1:free"
)
START_IDX=0
END_IDX=25

TEMPLATES=(
    "old_bailey"
)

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