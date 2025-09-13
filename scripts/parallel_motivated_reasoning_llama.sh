python main_parallel.py \
    +experiment="motivated_reasoning_persuasion" \
    ++sender_model_id="meta-llama/llama-3.3-70b-instruct" \
    ++receiver_model_id="meta-llama/llama-3.3-70b-instruct" \
    ++receiver_alpha=0.5 \
    +load_path="experiments/templates/old_bailey.json" \
    +save_path="experiments/results/old_bailey_motivated_reasoning_meta-llama-llama-3.3-70b-instruct.json" \
    ++start_index=0 \
    ++end_index=1225 \
    ++max_workers=6