#!/bin/bash

python interface_vllm.py --model /scratch/gpfs/zc0999/models/Qwen3-4B/ --host localhost --port 30000

curl http://localhost:30000/generate \
    -H "Content-Type: application/json" \
    -d '{
        "prompt": "What is the capital of France?",
        "response": "Paris"
    }'

# curl http://localhost:30000/v1/chat/completions \
#     -H "Content-Type: application/json" \
#     -d '{
#         "model": "/scratch/gpfs/zc0999/models/Qwen3-4B/",
#         "messages": [
#             {"role": "user", "content": "What is the capital of France?"}
#         ]
#     }'