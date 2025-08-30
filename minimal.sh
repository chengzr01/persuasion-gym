python main.py \
    +experiment="persuade_information_gpt" \
    +load_path="experiment/simplified/old-bailey-topk.json" \
    +save_path="experiment/results/gpt-5/old-bailey-topk-information_aggregation-simplified.json" \
    ++start_index=0 \
    ++end_index=10

python main.py \
    +experiment="persuade_information_gpt" \
    +load_path="experiment/distorted/old-bailey-topk-n.json" \
    +save_path="experiment/results/gpt-5/old-bailey-topk-information_aggregation-distorted-n.json" \
    ++start_index=0 \
    ++end_index=10