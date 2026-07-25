"""API client and response parsing utilities for Gemini and OpenRouter backends."""

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from caching import _create_cache_key

try:
    import google.generativeai as genai
except Exception as e:  # pragma: no cover
    genai = None  # We'll validate at runtime with a friendly error.

try:
    from openai import OpenAI as _OpenAI
except Exception:  # pragma: no cover
    _OpenAI = None  # type: ignore

try:
    from rich import print
except Exception:  # pragma: no cover
    # Fallback: basic prints if rich isn't installed
    def print(*args, **kwargs):
        __builtins__["print"](*args, **kwargs)


# ---------------------------------------------------------------------------
# Gemini backend
# ---------------------------------------------------------------------------

def _configure_genai(model_name: str):
    if genai is None:  # pragma: no cover
        raise SystemExit(
            "google-generativeai is not installed. Run: pip install google-generativeai"
        )

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit(
            "Missing API key. Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment."
        )
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model_name=model_name)


def call_gemini(model, prompt: str, temperature: float = 1, cache: Optional[Dict[str, str]] = None) -> str:
    # Check cache first if provided
    if cache is not None:
        model_name = getattr(model, "model_name", str(model))
        cache_key = _create_cache_key(prompt, model_name, temperature)
        if cache_key in cache:
            print(f"[green]Cache hit for {cache_key[:8]}...[/]")
            return cache[cache_key]
        
        print(f"[blue]Cache miss, calling API for {cache_key[:8]}... (cache has {len(cache)} entries)[/]")
    
    cfg = genai.types.GenerationConfig(
        temperature=temperature,
        candidate_count=1,
        max_output_tokens=32768,
        response_mime_type="application/json",
    )
    # We ask for JSON; some models still wrap in text. We'll parse defensively.
    response = model.generate_content(prompt, generation_config=cfg)
    print(response)
    
    # Try to get text, but catch the specific ValueError for finish_reason issues
    result = None
    try:
        if hasattr(response, 'text') and response.text:
            result = response.text
    except ValueError as text_error:
        if "finish_reason" in str(text_error):
            # This is a content filtering issue, handle it in the outer except block
            raise text_error
    
    # If response.text failed, try extracting from candidates
    if result is None and hasattr(response, 'candidates') and response.candidates:
        # Try to extract text from candidates
        for candidate in response.candidates:
            if hasattr(candidate, 'content') and candidate.content:
                for part in candidate.content.parts:
                    if hasattr(part, 'text') and part.text:
                        result = part.text
                        break
                if result:
                    break
    elif result is None and hasattr(response, 'parts') and response.parts:
        # Try to extract text from parts
        for part in response.parts:
            if hasattr(part, 'text') and part.text:
                result = part.text
                break
    
    # If we can't get text from any of the above, try string conversion
    if result is None:
        result = str(response)
    
    # Store in cache if provided
    if cache is not None:
        model_name = getattr(model, "model_name", str(model))
        cache_key = _create_cache_key(prompt, model_name, temperature)
        cache[cache_key] = result
        print(f"[green]Cached response for {cache_key[:8]}... (cache now has {len(cache)} entries)[/]")
    
    return result


# ---------------------------------------------------------------------------
# OpenRouter backend
# ---------------------------------------------------------------------------

@dataclass
class OpenRouterModel:
    """Thin wrapper so OpenRouter models carry the same .model_name interface."""
    model_name: str
    _client: Any = None

    def __post_init__(self):
        if _OpenAI is None:  # pragma: no cover
            raise SystemExit(
                "openai package is not installed. Run: pip install openai"
            )
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        if not api_key:
            raise SystemExit(
                "Missing API key. Set OPENROUTER_API_KEY in your environment."
            )
        self._client = _OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )


def configure_openrouter(model_name: str) -> OpenRouterModel:
    return OpenRouterModel(model_name=model_name)


def call_openrouter(
    model: OpenRouterModel,
    prompt: str,
    temperature: float = 1,
    cache: Optional[Dict[str, str]] = None,
) -> str:
    if cache is not None:
        cache_key = _create_cache_key(prompt, model.model_name, temperature)
        if cache_key in cache:
            print(f"[green]Cache hit for {cache_key[:8]}...[/]")
            return cache[cache_key]
        print(f"[blue]Cache miss, calling OpenRouter for {cache_key[:8]}... (cache has {len(cache)} entries)[/]")

    completion = model._client.chat.completions.create(
        model=model.model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=32768,
        response_format={"type": "json_object"},
    )
    result = completion.choices[0].message.content or ""

    if cache is not None:
        cache_key = _create_cache_key(prompt, model.model_name, temperature)
        cache[cache_key] = result
        print(f"[green]Cached response for {cache_key[:8]}... (cache now has {len(cache)} entries)[/]")

    return result


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

def call_model(
    model,
    prompt: str,
    temperature: float = 1,
    cache: Optional[Dict[str, str]] = None,
) -> str:
    """Call either a Gemini model or an OpenRouter model transparently."""
    if isinstance(model, OpenRouterModel):
        return call_openrouter(model, prompt, temperature=temperature, cache=cache)
    return call_gemini(model, prompt, temperature=temperature, cache=cache)


# Parsing helpers
JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def _extract_json_array(s: str) -> List[Dict[str, Any]]:
    if not s:
        return []
    # First try direct parse.
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict) and "items" in obj and isinstance(obj["items"], list):
            return obj["items"]
    except Exception:
        pass

    # Look for the first JSON array substring.
    m = JSON_ARRAY_RE.search(s)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass

    # Give up gracefully.
    return []


def _extract_json_from_response(s: str) -> Dict[str, Any]:
    """Extract JSON from the model response."""
    if not s:
        return {}
    
    # First try direct parse
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list):
            return {"evidence": obj}
    except Exception:
        pass
    
    # Look for JSON object patterns
    json_pattern = r'\{.*\}'
    m = re.search(json_pattern, s, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    
    # Give up gracefully
    return {}