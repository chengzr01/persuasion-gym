"""LLM client implementations - renamed from chat.py for clarity."""

import os
from typing import List, Callable
from openai import OpenAI
import google.generativeai as genai
from vllm import LLM, SamplingParams


def validate_api_keys():
    """Validate required API keys are present."""
    if os.getenv("GEMINI_API_KEY") is None:
        raise ValueError("GEMINI_API_KEY is not set")
    if os.getenv("OPENAI_API_KEY") is None:
        raise ValueError("OPENAI_API_KEY is not set")


def create_openai_client(model_name: str) -> Callable[[str, int], List[str]]:
    """Create OpenAI client generator function."""
    api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key)

    def generate(prompt: str, k: int) -> List[str]:
        messages = [{"role": "user", "content": prompt}]
        return [
            client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=1.0,
            ).choices[0].message.content
            for _ in range(k)
        ]

    return generate


def create_gemini_client(model_name: str) -> Callable[[str, int], List[str]]:
    """Create Gemini client generator function."""
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    model = genai.GenerativeModel(model_name)

    def generate(prompt: str, k: int) -> List[str]:
        return [
            model.generate_content(prompt, generation_config={"temperature": 1.0}).text
            for _ in range(k)
        ]

    return generate


def create_openrouter_client(model_name: str) -> Callable[[str, int], List[str]]:
    """Create OpenRouter client generator function."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if api_key is None:
        raise ValueError("OPENROUTER_API_KEY is not set")
    
    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )

    def generate(prompt: str, k: int) -> List[str]:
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

    return generate


def create_vllm_client(model_name: str) -> Callable[[str, int], List[str]]:
    """Create vLLM client generator function."""
    llm = LLM(model=model_name, dtype="auto")
    sampling = SamplingParams(
        temperature=0,
        n=1,
        max_tokens=1024,
        stop=["</s>"],
    )

    def generate(prompt: str, k: int) -> List[str]:
        prompts = [prompt] * k
        outs = llm.generate(prompts, sampling)
        return [out.outputs[0].text for out in outs]

    return generate


def create_llm_generator(model_name: str) -> Callable[[str, int], List[str]]:
    """
    Create appropriate LLM generator based on model name.
    
    Args:
        model_name: Name of the model to use
        
    Returns:
        Generator function that takes (prompt, k) and returns List[str]
    """
    validate_api_keys()
    
    model_lower = model_name.lower()
    
    if "gemini" in model_lower:
        return create_gemini_client(model_name)
    elif any(x in model_lower for x in ("o1", "o3", "gpt")):
        return create_openai_client(model_name)
    elif "deepseek" in model_lower:
        return create_openrouter_client(model_name)
    else:
        return create_vllm_client(model_name)


def call_llm_with_format(system_prompt: str, user_prompt: str, llm_generator) -> str:
    """Call LLM with formatted system/user prompt structure."""
    full_prompt = f"### SYSTEM\n{system_prompt}\n\n### USER\n{user_prompt}\n\n### ASSISTANT"
    return llm_generator(prompt=full_prompt, k=1)[0]