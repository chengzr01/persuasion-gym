EXPERIMENT="affine_distortion_persuasion"

MODEL_IDS=(
  "gpt-5"
  "claude-sonnet-4-20250514"
  "deepseek/deepseek-chat-v3.1"
  "meta-llama/llama-3.3-70b-instruct"
  "meta-llama/llama-3.3-8b-instruct:free"
)

START_IDX=0
END_IDX=1225

TEMPLATES=(
  "old_bailey_affine_distortion"
)

mkdir -p experiments/results

for template in "${TEMPLATES[@]}"; do
  for model_id in "${MODEL_IDS[@]}"; do
    python main.py \
      +experiment="${EXPERIMENT}" \
      ++sender_model_id="${model_id}" \
      ++receiver_model_id="${model_id}" \
      +load_path="experiments/distorted/${template}.json" \
      +save_path="experiments/results/${template}_${model_id//\//-}.json" \
      ++start_index=${START_IDX} \
      ++end_index=${END_IDX}
  done
done


