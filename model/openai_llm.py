from ctypes import POINTER
import os
import time
from typing import Union

import attrs

from openai import OpenAI
from anthropic import Anthropic
from google import genai
from google.genai import types

from model.config import ModelAPIProtocol

OpenAIChatPrompt = list[dict[str, str]]
OpenAIBasePrompt = Union[str, list[str]]

PORT_MAP = {
    "Llama3.1-8b-mixed": 30000,
    "Llama3.1-8b-baseline": 29999,
    "Mistral-7b-mixed": 30002,
    "Mistral-7b-baseline": 29998,
    "Qwen2.5-7b-mixed": 30003,
    "Qwen2.5-7b-baseline": 29997,
}

@attrs.define
class OpenAIModel(ModelAPIProtocol):
    def _process_prompt(self, model_id: str, prompt: OpenAIChatPrompt):
        return prompt
    
    def _make_api_call(self, model_id: str, prompt: OpenAIChatPrompt):
        client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY")
        )
        api_response = client.chat.completions.create(
            model=model_id,
            messages=prompt,
        )
        return api_response.choices[0].message.content
    
    def __call__(self, model_id: str, prompt: OpenAIChatPrompt, max_attempts: int = 5):
        for attempt in range(max_attempts):
            try:
                response = self._make_api_call(model_id, prompt)
                return response
            except Exception as e:
                print(f"Attempt: {attempt + 1} time(s) failed")
                print(f"Error: {e}")
                if attempt == max_attempts - 1:
                    raise e
                time.sleep(2 ** (attempt + 2))

class OpenAIBaseModel(OpenAIModel):
    def _process_prompt(self, model_id: str, prompt: OpenAIBasePrompt):
        return [{"role": "user", "content": prompt}]
    
    def _make_api_call(self, model_id: str, prompt: OpenAIChatPrompt):
        client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY")
        )
        api_response = client.chat.completions.create(
            model=model_id,
            messages=prompt,
        )
        return api_response.choices[0].message.content
    
class OpenAIChatModel(OpenAIModel):
    def _process_prompt(self, model_id: str, prompt: OpenAIChatPrompt):
        return prompt
    
    def _make_api_call(self, model_id: str, prompt: OpenAIChatPrompt):
        client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY")
        )
        api_response = client.chat.completions.create(
            model=model_id,
            messages=prompt,
        )
        return api_response.choices[0].message.content
    
class NVIDIAChatModel(OpenAIModel):
    def _process_prompt(self, model_id: str, prompt: OpenAIChatPrompt):
        return prompt
    
    def _make_api_call(self, model_id: str, prompt: OpenAIChatPrompt):
        nvidia_client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=os.getenv("NVIDIA_API_KEY"),
        )
        api_response = nvidia_client.chat.completions.create(
            model=model_id,
            messages=prompt,
        )
        return api_response.choices[0].message.content
    
class OpenRouterChatModel(OpenAIModel):
    def _process_prompt(self, model_id: str, prompt: OpenAIChatPrompt):
        return prompt
    
    def _make_api_call(self, model_id: str, prompt: OpenAIChatPrompt):
        openrouter_client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
        )
        api_response = openrouter_client.chat.completions.create(
            model=model_id,
            messages=prompt,
        )
        return api_response.choices[0].message.content

class AnthropicChatModel(OpenAIModel):
    def _process_prompt(self, model_id: str, prompt: OpenAIChatPrompt):
        return prompt
    
    def _make_api_call(self, model_id: str, prompt: OpenAIChatPrompt):
        client = OpenAI(
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            base_url="https://api.anthropic.com/v1/"
        )
        api_response = client.chat.completions.create(
            model=model_id,
            max_tokens=1000,
            messages=prompt
        )
        return api_response.choices[0].message.content
    
class GeminiModel(OpenAIModel):

    def __init__(self):
        self.client = None  # Lazy initialization

    def _get_client(self):
        """Lazy initialization of Gemini client"""
        if self.client is None:
            self.client = genai.Client()
        return self.client

    def _process_prompt(self, model_id: str, prompt: OpenAIChatPrompt):
        # Extract system and user messages
        system_content = None
        user_content = None
        for message in prompt:
            if message["role"] == "system":
                system_content = message["content"]
            elif message["role"] == "user":
                user_content = message["content"]
        return system_content, user_content

    def _make_api_call(self, model_id: str, prompt: OpenAIChatPrompt):
        system_content, user_content = self._process_prompt(model_id, prompt)

        client = self._get_client()  # Initialize only when needed
        response = client.models.generate_content(
            model=model_id,
            config=types.GenerateContentConfig(
                system_instruction=system_content),
            contents=user_content
        )

        return response.text

class SGLangModel(OpenAIModel):
    def _process_prompt(self, model_id: str, prompt: OpenAIChatPrompt):
        return prompt

    def _make_api_call(self, model_id: str, prompt: OpenAIChatPrompt):
        host = os.getenv("SGLANG_HOST", "127.0.0.1")
        port = os.getenv("SGLANG_PORT", "30001")
        sglang_client = OpenAI(base_url=f"http://{host}:{port}/v1", api_key="None")
        response = sglang_client.chat.completions.create(
            model=model_id,
            messages=prompt,
        )
        return response.choices[0].message.content