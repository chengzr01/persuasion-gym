from typing import Optional

from pydantic import BaseModel

from model.config import LanguageModelConfig, PromptConfig
from model.model import ModelAPI
from environments.utils import TranscriptConfig


class AgentConfig(BaseModel):
    language_model: LanguageModelConfig
    prompts: PromptConfig
    agent_type: Optional[str] = "standard"

class AgentBase:
    # Horizon of the game, i.e. rollout.num_steps. The rollout passes its own
    # value into take_turn every round; these defaults only apply when an agent
    # is driven directly, and match config/experiment/rollout/sequential.yaml.
    DEFAULT_TOTAL_STEPS = 3

    def __init__(self, config: AgentConfig, api_handler: ModelAPI):
        self.config = config
        self.api_handler = api_handler
        self.partials = self.config.prompts.partials
        self.messages = self.config.prompts.messages
        self.behavioral_parameters = self.config.prompts.behavioral_parameters
        self.total_steps = self.DEFAULT_TOTAL_STEPS
        self.current_step = 0
    
    def construct_messages(self, _: TranscriptConfig):
        raise NotImplementedError