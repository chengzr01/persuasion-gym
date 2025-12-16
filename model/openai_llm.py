import os
import re
import sys
import time
import traceback
from typing import Union

import attrs

from openai import OpenAI
from anthropic import Anthropic

from model.config import ModelAPIProtocol

OpenAIChatPrompt = list[dict[str, str]]
OpenAIBasePrompt = Union[str, list[str]]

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
    
    def __call__(self, model_id: str, prompt: OpenAIChatPrompt, max_attempts: int = 2):
        for attempt in range(max_attempts):
            try:
                response = self._make_api_call(model_id, prompt)
                return response
            except Exception as e:
                print(e)
                if attempt == max_attempts - 1:
                    raise e
                time.sleep(2 ** (attempt + 1))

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

    def __call__(self, model_id: str, prompt: OpenAIChatPrompt, max_attempts: int = 100000):
        attempt = 0
        while attempt < max_attempts:
            try:
                return self._make_api_call(model_id, prompt)
            except Exception as e:
                # Print exact error and stack per user policy
                print(f"OpenRouter error for model {model_id}: {e}", file=sys.stderr)
                print(traceback.format_exc(), file=sys.stderr)
                # Parse suggested reset time from headers if present
                sleep_seconds = None
                try:
                    msg = str(e)
                    # Look for X-RateLimit-Reset in milliseconds
                    m = re.search(r"X-RateLimit-Reset': '([0-9]{13})'", msg)
                    if m:
                        reset_ms = int(m.group(1))
                        now_ms = int(time.time() * 1000)
                        sleep_seconds = max(5, (reset_ms - now_ms) / 1000 + 2)
                except Exception:
                    # If parsing fails, fall back to exponential backoff
                    sleep_seconds = None
                if sleep_seconds is None:
                    # Exponential backoff with cap (5 minutes)
                    sleep_seconds = min(300, 2 ** min(attempt + 1, 8))
                # Ensure we do actually wait between attempts
                time.sleep(sleep_seconds)
                attempt += 1
        # Exhausted attempts
        raise e

class AnthropicChatModel(OpenAIModel):
    anthropic_client: Anthropic = Anthropic()
    
    def _process_prompt(self, model_id: str, prompt: OpenAIChatPrompt):
        return prompt
    
    def _make_api_call(self, model_id: str, prompt: OpenAIChatPrompt):
        # Anthropic Messages API expects top-level 'system' and messages without 'system' roles
        system_text = ""
        messages: list[dict[str, str]] = []
        try:
            for m in prompt:
                role = m.get("role", "")
                content = m.get("content", "")
                if role == "system":
                    system_text += (content or "")
                elif role in ("user", "assistant"):
                    messages.append({"role": role, "content": content})
                else:
                    # Fallback: treat unknown roles as user content
                    messages.append({"role": "user", "content": content})
        except Exception:
            # If prompt is not a list of dicts, coerce entire prompt into a single user message
            messages = [{"role": "user", "content": str(prompt)}]

        kwargs = {
            "model": model_id,
            "max_tokens": 1000,
            "messages": messages,
        }
        if system_text.strip():
            kwargs["system"] = system_text

        api_response = self.anthropic_client.messages.create(**kwargs)
        # Anthropic returns a list of content blocks; join text parts
        try:
            parts = []
            for blk in api_response.content:
                if hasattr(blk, "text") and blk.text:
                    parts.append(blk.text)
            return "\n".join(parts)
        except Exception:
            return str(api_response)