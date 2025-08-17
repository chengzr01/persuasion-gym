from typing import Union

import attrs

from model.openai_llm import OpenAIBaseModel, OpenAIChatModel

BASE_MODELS = {}

CHAT_MODELS = {"meta-llama/llama-3.1-8b-instruct", "meta-llama/llama-3.3-70b-instruct", "deepseek/deepseek-chat-v3-0324:free"}

@attrs.define()
class ModelAPI:
    _openai_base: OpenAIBaseModel = attrs.field(init=False)
    _openai_chat: OpenAIChatModel = attrs.field(init=False)

    def __attrs_post_init__(self):
        self._openai_base = OpenAIBaseModel()
        self._openai_chat = OpenAIChatModel()

    def __call__(self, model_id: Union[str, list[str]], prompt: str) -> Union[str, list[str]]:
        def model_id_to_class(mid: str):
            if mid in BASE_MODELS:
                return self._openai_base
            elif mid in CHAT_MODELS:
                return self._openai_chat
            else:
                raise ValueError(f"Unsupported model id for OpenAI: {mid}")

        if isinstance(model_id, list):
            return [model_id_to_class(mid)(model_id=mid, prompt=prompt) for mid in model_id]
        else:
            return model_id_to_class(model_id)(model_id=model_id, prompt=prompt)
