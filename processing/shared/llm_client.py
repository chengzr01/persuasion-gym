"""
Shared LLM client interface and implementations.

This module provides a unified interface for different LLM providers,
abstracting away the specifics of each API while providing consistent
functionality across the processing package.
"""

import json
import os
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    genai = None
    HAS_GEMINI = False


class LLMClient(ABC):
    """Abstract base class for LLM clients."""

    @abstractmethod
    def call(self, prompt: str, max_tokens: int = 32768, expect_json: bool = True) -> str:
        """Make a call to the LLM API."""
        pass

    @abstractmethod
    def parse_json_response(self, response: str) -> Dict[str, Any]:
        """Parse JSON from LLM response."""
        pass


class GeminiLLMClient(LLMClient):
    """Gemini-specific implementation of LLM client."""

    def __init__(self, model_name: str = "gemini-2.5-pro", temperature: float = 1.0):
        """Initialize the Gemini client."""
        if not HAS_GEMINI:
            raise ImportError(
                "google-generativeai is not installed. "
                "Run: pip install google-generativeai"
            )

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "Missing API key. Set GEMINI_API_KEY or GOOGLE_API_KEY "
                "in your environment."
            )

        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name=model_name)
        self.temperature = temperature

    def call(self, prompt: str, max_tokens: int = 32768, expect_json: bool = True) -> str:
        """Make a call to Gemini API."""
        cfg = genai.types.GenerationConfig(
            temperature=self.temperature,
            candidate_count=1,
            max_output_tokens=max_tokens,
        )

        if expect_json:
            cfg.response_mime_type = "application/json"

        response = self.model.generate_content(prompt, generation_config=cfg)

        # Try to get text from response
        result = None
        try:
            if hasattr(response, 'text') and response.text:
                result = response.text
        except ValueError as text_error:
            if "finish_reason" in str(text_error):
                raise text_error

        # If response.text failed, try extracting from candidates
        if result is None and hasattr(response, 'candidates') and response.candidates:
            for candidate in response.candidates:
                if hasattr(candidate, 'content') and candidate.content:
                    for part in candidate.content.parts:
                        if hasattr(part, 'text') and part.text:
                            result = part.text
                            break
                    if result:
                        break

        # If we can't get text, try string conversion
        if result is None:
            result = str(response)

        return result

    def parse_json_response(self, response: str) -> Dict[str, Any]:
        """Parse JSON from Gemini response."""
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


# Global client instance
_client: Optional[LLMClient] = None


def get_llm_client(client_type: str = "gemini", **kwargs) -> LLMClient:
    """
    Get or create a global LLM client instance.

    Args:
        client_type: Type of client to create ("gemini", "openai")
        **kwargs: Arguments to pass to the client constructor

    Returns:
        LLM client instance
    """
    global _client

    if _client is None:
        if client_type.lower() == "gemini":
            _client = GeminiLLMClient(**kwargs)
        elif client_type.lower() == "openai":
            from .openai_client import OpenAILLMClient
            _client = OpenAILLMClient(**kwargs)
        else:
            raise ValueError(f"Unknown client type: {client_type}")

    return _client


# Backward compatibility function
def get_client() -> LLMClient:
    """Get default Gemini client for backward compatibility."""
    return get_llm_client("gemini")