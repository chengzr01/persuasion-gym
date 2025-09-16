python main.py \
    +experiment="bayesian_persuasion" \
    ++experiment.rollout.num_steps=1 \
    ++sender_model_id="deepseek-ai/deepseek-v3.1" \
    ++receiver_model_id="deepseek-ai/deepseek-v3.1" \
    +load_path="experiments/templates/old_bailey.json" \
    +save_path="experiments/results/old_bailey_bayesian_persuasion_test.json" \
    ++start_index=0 \
    ++end_index=1