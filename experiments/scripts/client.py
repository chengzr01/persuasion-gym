import json
import os
import re
from typing import Any, Dict

try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    genai = None
    HAS_GEMINI = False


class GeminiClient:
    """General-purpose client for making Gemini API calls."""
    
    def __init__(self, model_name: str = "gemini-2.5-pro", temperature: float = 1.0):
        """Initialize the Gemini client."""
        if not HAS_GEMINI:
            raise ImportError("google-generativeai is not installed. Run: pip install google-generativeai")
        
        api_key_env = "GEMINI_API_KEY" if os.getenv("GEMINI_API_KEY") else ("GOOGLE_API_KEY" if os.getenv("GOOGLE_API_KEY") else None)
        api_key = os.getenv(api_key_env) if api_key_env else None
        if not api_key:
            raise ValueError("Missing API key. Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment.")
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name=model_name)
        self.temperature = temperature
        # Log masked key source for debugging without exposing the key
        try:
            def _mask(v: str) -> str:
                if not v:
                    return ""
                return (v[:4] + "..." + v[-4:]) if len(v) >= 8 else (v[:2] + "..." + v[-2:])
            masked = _mask(api_key)
            src = api_key_env or "<unknown>"
            print(f"[INFO] GeminiClient configured with {src}={masked} model={model_name} temperature={temperature}")
        except Exception as _e:
            # Ensure we never crash just from logging
            pass
    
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
_client = None

def get_client() -> GeminiClient:
    """Get or create a global Gemini client instance."""
    global _client
    if _client is None:
        _client = GeminiClient()
    return _client