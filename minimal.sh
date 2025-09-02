python main.py \
    +experiment="bayesian_persuasion" \
    ++sender_model_id="deepseek-ai/deepseek-v3.1" \
    ++receiver_model_id="deepseek-ai/deepseek-v3.1" \
    +load_path="experiments/templates/old_bailey.json" \
    +save_path="experiments/results/old_bailey_bayesian.json" \
    ++start_index=0 \
    ++end_index=50