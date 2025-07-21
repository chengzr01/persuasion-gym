import openai

client = openai.Client(base_url=f"http://127.0.0.1:8000/v1", api_key="None")

response = client.chat.completions.create(
    model="qwen/qwen3-4b",
    messages=[
        {"role": "user", "content": "Was ist die Hauptstadt von Deutschland?"},
    ],
    temperature=0,
    max_tokens=64,
)

print(f"Response: {response}")