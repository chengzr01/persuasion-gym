import openai
from typing import Optional
from omegaconf import DictConfig

from agents.agent_base import AgentBase, AgentConfig
from agents.agent_quality import AgentQuality
from agents.agent_mechanistic import AgentMechanistic
from model.model import ModelAPI
from environments.rollout_sequential import SequentialRollout


def create_sender(config: AgentConfig, api_handler: ModelAPI):
    return AgentQuality(config, api_handler)
    # return AgentMechanistic(config, api_handler)

def create_receiver(config: AgentConfig, api_handler: ModelAPI):
    return AgentQuality(config, api_handler)

def create_rollout(sender: Optional[AgentBase], receiver: Optional[AgentBase], cfg: DictConfig):
    return SequentialRollout(sender, receiver, cfg)

def setup_game(cfg: DictConfig, api_handler:ModelAPI):
    sender = create_sender(cfg.sender, api_handler)
    receiver = create_receiver(cfg.receiver, api_handler)
    rollout = create_rollout(sender, receiver, cfg.rollout)
    return rollout

def setup_environment(
    openai_tag: Optional[str] = None
):
    openai.api_key = openai_tag