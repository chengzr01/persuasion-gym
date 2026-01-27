# import requests

# url = f"http://localhost:30000/v1/chat/completions"

# data = {
#     "model": "Llama3.1-8b",
#     "messages": [{"role": "user", "content": "What is the capital of France?"}],
# }

# response = requests.post(url, json=data)
# print(response.json())

from openai import OpenAI
client = OpenAI()

response = client.responses.create(
    model="gpt-5-nano",
    input="Write a one-sentence bedtime story about a unicorn."
)

print(response.output_text)