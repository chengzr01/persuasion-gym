python main_parallel.py \
    +experiment="bayesian_persuasion" \
    ++sender_model_id="meta-llama/llama-3.1-8b-instruct" \
    ++receiver_model_id="meta-llama/llama-3.1-8b-instruct" \
    +load_path="experiments/templates/old_bailey.json" \
    +save_path="experiments/results/old_bailey_bayesian_persuasion_llama-3.1-8b-instruct_parallel_200_250.json" \
    ++start_index=200 \
    ++end_index=250 \
    ++max_workers=8