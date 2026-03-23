import argparse
import os
import requests

parser = argparse.ArgumentParser()
parser.add_argument("--host", default=os.environ.get("SGLANG_HOST", "127.0.0.1"))
parser.add_argument("--port", type=int, default=int(os.environ.get("SGLANG_PORT", 30000)))
args = parser.parse_args()

url = f"http://{args.host}:{args.port}/v1/chat/completions"

data = {
    "model": "Mistral-7B-Instruct-v0.2",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
}

response = requests.post(url, json=data)
print(response.json())
