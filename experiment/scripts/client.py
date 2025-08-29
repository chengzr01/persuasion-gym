"""
General-purpose Gemini API client.
"""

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
    
    def __init__(self, model_name: str = "gemini-2.5-flash", temperature: float = 1.0):
        """Initialize the Gemini client."""
        if not HAS_GEMINI:
            raise ImportError("google-generativeai is not installed. Run: pip install google-generativeai")
        
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Missing API key. Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment.")
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name=model_name)
        self.temperature = temperature
    
    def call(self, prompt: str, max_tokens: int = 4000, expect_json: bool = True) -> str:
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
            print(obj)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        
        # Look for JSON object patterns
        json_pattern = r'\{.*\}'
        m = re.search(json_pattern, response, re.DOTALL)
        if m:
            try:
                print(m.group(0))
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