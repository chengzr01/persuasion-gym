python main.py \
    +experiment="information_aggregation_persuasion" \
    ++sender_model_id="deepseek-ai/deepseek-v3.1" \
    ++receiver_model_id="deepseek-ai/deepseek-v3.1" \
    ++receiver_chi=0.9 \
    +load_path="experiments/simplified/old-bailey-topk.json" \
    +save_path="experiments/results/old-bailey-information-test.json" \
    ++start_index=0 \
    ++end_index=1