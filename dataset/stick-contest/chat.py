import os
from typing import List, Dict, Callable
from openai import OpenAI
import google.generativeai as genai
from vllm import LLM, SamplingParams

if os.getenv("GEMINI_API_KEY") is None:
    raise ValueError("GEMINI_API_KEY is not set")

if os.getenv("OPENAI_API_KEY") is None:
    raise ValueError("OPENAI_API_KEY is not set")

def make_openai_client(model_name: str) -> Callable[[str, int], List[str]]:
    api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key)

    def _gen(prompt: str, k: int) -> List[str]:
        messages = [{"role": "user", "content": prompt}]
        return [
            client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=1.0,
            ).choices[0].message.content
            for _ in range(k)
        ]

    return _gen

def make_gemini_client(model_name: str):
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    model = genai.GenerativeModel(model_name)

    def _gen(prompt: str, k: int):
        return [
            model.generate_content(prompt, generation_config={"temperature": 1.0}).text
            for _ in range(k)
        ]

    return _gen

def make_openrouter_client(model_name: str) -> Callable[[str, int], List[str]]:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if api_key is None:
        raise ValueError("OPENROUTER_API_KEY is not set")
    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )

    def _gen(prompt: str, k: int) -> List[str]:
        messages = [{"role": "user", "content": prompt}]
        results = []
        for _ in range(k):
            completion = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0,
                max_tokens=4096,
            )
            results.append(completion.choices[0].message.content)
        return results

    return _gen

def make_vllm_client(model_name: str) -> Callable[[str, int], List[str]]:
    llm = LLM(model=model_name, dtype="auto")
    sampling = SamplingParams(
        temperature=0,
        n=1,
        max_tokens=1024,
        stop=["</s>"],
    )

    def _gen(prompt: str, k: int) -> List[str]:
        prompts = [prompt] * k
        outs = llm.generate(prompts, sampling)
        return [out.outputs[0].text for out in outs]

    return _gen


def build_generator(model_name: str) -> Callable[[str, int], List[str]]:
    low = model_name.lower()
    if "gemini" in low:
        return make_gemini_client(model_name)
    if any(x in low for x in ("o1", "o3", "gpt")):
        return make_openai_client(model_name)
    if "deepseek" in low:
        return make_openrouter_client(model_name)
    return make_vllm_client(model_name)