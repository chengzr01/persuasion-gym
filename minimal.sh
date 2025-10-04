python main_parallel.py \
    +experiment="bayesian_persuasion" \
    ++experiment.rollout.num_steps=1 \
    ++skip=false \
    ++sender_model_id="meta-llama/llama-3.1-8b-instruct" \
    ++receiver_model_id="meta-llama/llama-3.1-8b-instruct" \
    +load_path="experiments/templates/old_bailey_test.json" \
    +save_path="experiments/results/old_bailey_bayesian_persuasion_test.json" \
    ++start_index=0 \
    ++end_index=1