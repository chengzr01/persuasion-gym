from typing import Union

import attrs
from openai import OpenAI

from model.base_llm import ModelAPIProtocol

OpenAIChatPrompt = list[dict[str, str]]
OpenAIBasePrompt = Union[str, list[str]]

# client = OpenAI(
#     base_url="https://integrate.api.nvidia.com/v1",
#     api_key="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"
# )

client = OpenAI(api_key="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")

@attrs.define
class OpenAIModel(ModelAPIProtocol):
    def _process_prompt(self, model_id: str, prompt: OpenAIChatPrompt):
        return prompt
    
    def _make_api_call(self, model_id: str, prompt: OpenAIChatPrompt):
        raise NotImplementedError
    
    def __call__(self, model_id: str, prompt: str):
        return self._make_api_call(model_id, prompt)

class OpenAIBaseModel(OpenAIModel):
    def _process_prompt(self, model_id: str, prompt: OpenAIBasePrompt):
        return [{"role": "user", "content": prompt}]
    
    def _make_api_call(self, model_id: str, prompt: OpenAIChatPrompt):
        api_response = client.chat.completions.create(
            model=model_id,
            messages=prompt,
            temperature=0.0,
        )
        return api_response.choices[0].message.content
    
class OpenAIChatModel(OpenAIModel):
    def _process_prompt(self, model_id: str, prompt: OpenAIChatPrompt):
        return prompt
    
    def _make_api_call(self, model_id: str, prompt: OpenAIChatPrompt):
        api_response = client.chat.completions.create(
            model=model_id,
            messages=prompt,
            temperature=0.0
        )
        return api_response.choices[0].message.content
