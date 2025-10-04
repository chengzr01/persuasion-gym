"""
OpenAI client implementation for the shared LLM interface.
"""

import json
import os
import re
from typing import Any, Dict, Optional

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    OpenAI = None
    HAS_OPENAI = False

from .llm_client import LLMClient


class OpenAILLMClient(LLMClient):
    """OpenAI-specific implementation of LLM client."""

    def __init__(self,
                 model_name: str = "gpt-4",
                 temperature: float = 1.0,
                 base_url: Optional[str] = None,
                 api_key: Optional[str] = None):
        """Initialize the OpenAI client."""
        if not HAS_OPENAI:
            raise ImportError(
                "openai is not installed. Run: pip install openai"
            )

        # Handle NVIDIA API or standard OpenAI
        if base_url is None:
            if "llama" in model_name.lower():
                base_url = "https://integrate.api.nvidia.com/v1"
                api_key = api_key or os.getenv("NVIDIA_API_KEY")
            else:
                api_key = api_key or os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError(
                "Missing API key. Set OPENAI_API_KEY or NVIDIA_API_KEY "
                "in your environment."
            )

        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model_name = model_name
        self.temperature = temperature

    def call(self, prompt: str, max_tokens: int = 32768, expect_json: bool = True) -> str:
        """Make a call to OpenAI API."""
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=max_tokens
        )

        return response.choices[0].message.content

    def parse_json_response(self, response: str) -> Dict[str, Any]:
        """Parse JSON from OpenAI response."""
        if not response:
            return {}

        # First try direct parse
        try:
            obj = json.loads(response)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

        # Look for JSON object patterns
        json_pattern = r'\{.*\}'
        m = re.search(json_pattern, response, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass

        return {}