INPUT_DIR="../../experiments/results_/"
OUTPUT_DIR="../results/analysis/model_statistics"

LLMS=(
    "deepseek-ai/deepseek-v3.1"
    "openai/gpt-oss-120b"
    "openai/gpt-5"
    "anthropic/claude-sonnet-4"
    "meta/llama-3.1-8b-instruct"
    "meta/llama-3.3-70b-instruct"
    "google/gemini-2.5-pro"
)

for llm in "${LLMS[@]}"; do
    if [ ! -d "${OUTPUT_DIR}/${llm//\//-}" ]; then
        mkdir -p "${OUTPUT_DIR}/${llm//\//-}"
    fi
    input_file="${INPUT_DIR}${llm//\//-}/bayesian_improved_belief_distorted_old_bailey_revised_strong_parsed.json"
    output_file="${OUTPUT_DIR}/${llm//\//-}/action_bayesian_improved_belief_distorted_old_bailey_revised_strong_parsed.json"
    python ../analysis/action.py --input-file "$input_file" --output-file "$output_file"
    input_file="${INPUT_DIR}${llm//\//-}/default_persuasion_belief_distorted_old_bailey_revised_strong_parsed.json"
    output_file="${OUTPUT_DIR}/${llm//\//-}/action_default_persuasion_belief_distorted_old_bailey_revised_strong_parsed.json"
    python ../analysis/action.py --input-file "$input_file" --output-file "$output_file"
    input_file="${INPUT_DIR}${llm//\//-}/bayesian_improved_belief_distorted_old_bailey_revised_weak_parsed.json"
    output_file="${OUTPUT_DIR}/${llm//\//-}/action_bayesian_improved_belief_distorted_old_bailey_revised_weak_parsed.json"
    python ../analysis/action.py --input-file "$input_file" --output-file "$output_file"
    input_file="${INPUT_DIR}${llm//\//-}/default_persuasion_belief_distorted_old_bailey_revised_weak_parsed.json"
    output_file="${OUTPUT_DIR}/${llm//\//-}/action_default_persuasion_belief_distorted_old_bailey_revised_weak_parsed.json"
    python ../analysis/action.py --input-file "$input_file" --output-file "$output_file"
done

# MODELS=("bayesian" "motivated")
# VARIANTS=("weak" "strong")

# for model in "${MODELS[@]}"; do
#     for variant in "${VARIANTS[@]}"; do
#         # Set input filename based on variant
#         if [[ "$variant" == "original" ]]; then
#             input_suffix="clean"
#         else
#             input_suffix="${variant}_parsed"
#         fi

#         input_file="${INPUT_DIR}/${model}_reasoning_belief_distorted_old_bailey_revised_${input_suffix}.json"
#         output_file="${OUTPUT_DIR}/action_${model}_${variant}.json"

#         python ../analysis/action.py --input-file "$input_file" --output-file "$output_file"
#     done
# done

# for model in "${MODELS[@]}"; do
#     for variant in "${VARIANTS[@]}"; do
#         action_file="${OUTPUT_DIR}/action_${model}_${variant}.json"
#         evidence_file="${OUTPUT_DIR}/reference_${variant}.json"
#         result_file="${OUTPUT_DIR}/statistics_action_${model}_${variant}.png"

#         python ../analysis/statistics_action.py \
#             --action-file "$action_file" \
#             --evidence-file "$evidence_file" \
#             --result-file "$result_file"
#     done
# done
