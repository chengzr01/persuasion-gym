OPENAI_BASE_MODELS = {}

OPENAI_CHAT_MODELS = {"gpt-5"}

ANTHROPIC_MODELS = {"claude-sonnet-4-20250514"}

NVIDIA_MODELS = {
    "deepseek-ai/deepseek-v3.1",
    # NVIDIA llama endpoints
    "meta/llama-3.1-8b-instruct",
    "meta/llama-3.3-8b-instruct",
    "meta/llama-3.3-70b-instruct",
}

OPENROUTER_MODELS = {
    # Paid (non-":free") OpenRouter endpoints
    "google/gemini-2.5-pro",
    "deepseek/deepseek-chat-v3.1",
    "meta-llama/llama-3.3-70b-instruct",
    "meta-llama/llama-3.3-8b-instruct",
    "meta-llama/llama-3.1-8b-instruct",
    "openai/gpt-oss-120b",
    # Free OpenRouter endpoints (kept for convenience)
    "deepseek/deepseek-chat-v3.1:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "meta-llama/llama-3.3-8b-instruct:free",
    "qwen/qwen3-4b:free",
    "qwen/qwen3-8b:free",
    "qwen/qwen3-14b:free",
}