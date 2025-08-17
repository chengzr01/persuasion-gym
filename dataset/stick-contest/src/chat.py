"""
Legacy compatibility module for chat.py

This module maintains backwards compatibility with the old chat.py interface
while delegating to the new modular llm_clients module.
"""

# Import everything from the new module for backwards compatibility
from common.llm_clients import (
    create_openai_client as make_openai_client,
    create_gemini_client as make_gemini_client, 
    create_openrouter_client as make_openrouter_client,
    create_vllm_client as make_vllm_client,
    create_llm_generator as build_generator,
    validate_api_keys,
)

# Validate API keys on import for backwards compatibility
validate_api_keys()