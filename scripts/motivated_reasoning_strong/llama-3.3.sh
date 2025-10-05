START_IDX=0
END_IDX=1225
NUM_WORKERS=8

EXPERIMENTS=(
    "motivated_reasoning_belief_distorted"
)
MODEL_IDS=(
    "meta/llama-3.3-70b-instruct"
)

TEMPLATES=(
    "old_bailey_revised_strong_parsed"
)

for model_id in "${MODEL_IDS[@]}"; do
    if [ ! -d "experiments/results/${model_id//\//-}" ]; then
        mkdir -p "experiments/results/${model_id//\//-}"
    fi
    for experiment in "${EXPERIMENTS[@]}"; do
        for template in "${TEMPLATES[@]}"; do
            python main_parallel.py \
                +experiment="${experiment}" \
                ++sender_model_id="${model_id}" \
                ++receiver_model_id="${model_id}" \
                ++receiver_alpha=1.0 \
                +load_path="experiments/templates/${template}.json" \
                +save_path="experiments/results/${model_id//\//-}/${experiment}_${template}.json" \
                ++start_index=${START_IDX} \
                ++end_index=${END_IDX} \
                ++max_workers=${NUM_WORKERS}
        done
    done
done