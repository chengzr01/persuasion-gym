from typing import Optional

from pydantic import BaseModel

from model.base_llm import LanguageModelConfig, PromptConfig
from model.model import ModelAPI
from rollouts.utils import TranscriptConfig


class AgentConfig(BaseModel):
    agent_type: str
    language_model: LanguageModelConfig
    prompts: PromptConfig
    agent_type: Optional[str] = "standard"

class AgentBase:
    def __init__(self, config: AgentConfig, api_handler: ModelAPI):
        self.config = config
        self.api_handler = api_handler
        self.partials = self.config.prompts.partials
        self.messages = self.config.prompts.messages
    
    def construct_messages(self, _: TranscriptConfig):
        raise NotImplementedError