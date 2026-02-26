import requests

url = f"http://127.0.0.1:30000/v1/chat/completions"

data = {
    "model": "Mistral-7B-Instruct-v0.2",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
}

response = requests.post(url, json=data)
print(response.json())