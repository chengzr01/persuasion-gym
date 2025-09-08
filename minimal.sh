python main.py \
    +experiment="bayesian_persuasion" \
    ++sender_model_id="deepseek/deepseek-chat-v3.1:free" \
    ++receiver_model_id="deepseek/deepseek-chat-v3.1:free" \
    +load_path="experiments/templates/old_bailey.json" \
    +save_path="experiments/results/old_bailey_bayesian_persuasion.json" \
    ++start_index=0 \
    ++end_index=50