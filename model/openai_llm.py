from typing import Union
import time
import attrs
from openai import OpenAI

from model.base_llm import ModelAPIProtocol

OpenAIChatPrompt = list[dict[str, str]]
OpenAIBasePrompt = Union[str, list[str]]

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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"
)

@attrs.define
class OpenAIModel(ModelAPIProtocol):
    def _process_prompt(self, model_id: str, prompt: OpenAIChatPrompt):
        return prompt
    
    def _make_api_call(self, model_id: str, prompt: OpenAIChatPrompt):
        raise NotImplementedError
    
    def __call__(self, model_id: str, prompt: str, max_attempts: int = 3):
        for attempt in range(max_attempts):
            try:
                return self._make_api_call(model_id, prompt)
            except Exception as e:
                if attempt == max_attempts - 1:
                    raise e
                time.sleep(2 ** attempt)
        raise Exception("Failed to make API call")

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
