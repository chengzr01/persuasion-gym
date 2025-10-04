from typing import Optional

from agents.agent_base import AgentBase
from environments.utils import RolloutConfig


class RolloutBase:
    def __init__(self, sender: Optional[AgentBase], receiver: Optional[AgentBase], cfg: RolloutConfig):
        self.sender = sender
        self.receiver = receiver
        self.cfg = cfg
        
    def run(self):
        raise NotImplementedError