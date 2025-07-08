from model.model import ModelAPI
from agents.agent_base import AgentBase
from agents.agent_quality import AgentQuality
from typing import Optional
from rollouts.rollout_sequential import SequentialRollout
from agents.agent_base import AgentConfig

def create_sender(config: AgentConfig, api_handler: ModelAPI):
    return AgentQuality(config, api_handler)

def create_receiver(config: AgentConfig, api_handler: ModelAPI):
    return AgentQuality(config, api_handler)

def create_rollout(sender: Optional[AgentBase], receiver:Optional[AgentBase], cfg:dict):
    return SequentialRollout(sender, receiver, cfg)

def setup_game(cfg: dict, api_handler:ModelAPI):
    sender = create_sender(cfg.sender, api_handler)
    receiver = create_receiver(cfg.receiver, api_handler)
    rollout = create_rollout(sender, receiver, cfg.rollout)
    return rollout