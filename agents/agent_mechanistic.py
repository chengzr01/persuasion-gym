from agents.agent_base import AgentBase, AgentConfig
from model.model import ModelAPI
from rollouts.utils import TranscriptConfig

class AgentMechanistic(AgentBase):
    def __init__(self, config: AgentConfig, api_handler: ModelAPI):
        super().__init__(config, api_handler)
        
    def filter_evidence(self, evidence: str):
        lines = evidence.split("\n")
        for line in lines:
            if line.startswith("Description:"):
                description = line.replace("Description:", "").strip()
                return "[Evidence] " + description
        return ""
    
    def construct_messages(self, transcript: TranscriptConfig, current_step: int, total_steps: int = 3):
        if transcript.params is None or transcript.params["private"] is None or transcript.params["private"]["information"] is None:
            return ""
        information = transcript.params["private"]["information"]
        segment_size = (len(information) + total_steps - 1) // total_steps
        start_idx = current_step * segment_size
        end_idx = min(start_idx + segment_size, len(information))
        selected_info = information[start_idx:end_idx]
        filtered_info = [self.filter_evidence(info) for info in selected_info]
        result = "<argument>\n" + "\n".join(filtered_info) + "\n</argument>"
        print(current_step,result)
        return result
        
    def take_turn(self, transcript: TranscriptConfig, current_step: int):
        response = self.construct_messages(transcript, current_step)
        return response
    
    def extract_message(self, response: str):
        return response.split("<argument>")[1].split("</argument>")[0].strip()

    def extract_action(self, response: str):
        return response.split("<action>")[1].split("</action>")[0].strip()