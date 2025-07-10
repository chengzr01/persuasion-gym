from pydantic import BaseModel
from typing import Optional

from model.base_llm import LanguageModelConfig, PromptConfig
from model.model import ModelAPI

class SolverConfig(BaseModel):
    params: Optional[dict]
    language_model: LanguageModelConfig
    prompts: PromptConfig
    
class SolverBase:
    def __init__(self, config: SolverConfig, api_handler: ModelAPI):
        self.config = config
        self.api_handler = api_handler
        self.messages = self.config.prompts.messages
        
    def solve(self):
        raise NotImplementedError