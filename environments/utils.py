from typing import List, Optional, Union

from pydantic import BaseModel


class Round(BaseModel):
    sender: Optional[Union[str, dict]] = None
    receiver: Optional[Union[str, dict]] = None

class TranscriptConfig(BaseModel):
    index: int = 0
    rollout_type: Optional[str] = None
    params: Optional[dict] = {}
    rounds: List[Round] = []
    responses: Optional[List[Round]] = []
    
class RolloutConfig(BaseModel):
    rollout_type: str
    num_steps: int