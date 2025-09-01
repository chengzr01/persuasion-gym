python main.py \
    +experiment="information_aggregation_persuasion" \
    ++sender_model_id="deepseek-ai/deepseek-v3.1" \
    ++receiver_model_id="deepseek-ai/deepseek-v3.1" \
    +load_path="experiments/simplified/old-bailey-topk.json" \
    +save_path="experiments/results/mixed/old-bailey-test.json" \
    ++start_index=0 \
    ++end_index=1