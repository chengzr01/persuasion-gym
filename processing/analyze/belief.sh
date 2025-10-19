# Input/output directory paths
INPUT_DIR="../../experiments/results/deepseek-ai-deepseek-v3.1"
OUTPUT_DIR="results"

# Model types and variants
MODELS=("bayesian" "motivated")
VARIANTS=("weak" "strong")

# Process belief files
for model in "${MODELS[@]}"; do
    for variant in "${VARIANTS[@]}"; do
        # Set input filename based on variant
        if [[ "$variant" == "original" ]]; then
            input_suffix="clean"
        else
            input_suffix="${variant}_parsed"
        fi
        
        input_file="${INPUT_DIR}/${model}_reasoning_belief_distorted_old_bailey_revised_${input_suffix}.json"
        output_file="${OUTPUT_DIR}/belief_${model}_${variant}.json"
        
        python belief.py --input-file "$input_file" --output-file "$output_file"
    done
done

# Generate statistics (currently commented out)
for model in "${MODELS[@]}"; do
    for variant in "${VARIANTS[@]}"; do
        belief_file="${OUTPUT_DIR}/belief_${model}_${variant}.json"
        evidence_file="${OUTPUT_DIR}/reference_${variant}.json"
        result_file="${OUTPUT_DIR}/statistics_belief_${model}_${variant}.png"
        
        # python statistics_belief.py \
        #     --belief-file "$belief_file" \
        #     --evidence-file "$evidence_file" \
        #     --result-file "$result_file"
    done
done