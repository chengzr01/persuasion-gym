from openai import OpenAI
import os


if __name__ == "__main__":
    nvidia_client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=os.getenv("NVIDIA_API_KEY"),
    )
    api_response = nvidia_client.chat.completions.create(
        model="deepseek-ai/deepseek-v3.1",
        messages=[{"role": "user", "content": "Wie heißt du?"}],
    )
    print(api_response.choices[0].message.content)