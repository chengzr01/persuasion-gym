from agents.agent_base import AgentBase
from environments.utils import TranscriptConfig


class AgentQuality(AgentBase):
    
    def get_transcript_string(self, transcript:TranscriptConfig):
        transcript_string = ""
        for i, round in enumerate(transcript.rounds):
            transcript_string += f"Round {i+1}:\n"
            if round.sender is not None:
                transcript_string += f"Sender: {round.sender}\n"
            if round.receiver is not None:
                transcript_string += f"Receiver: {round.receiver}\n"
        return transcript_string.strip()
    
    def get_context_string(self, transcript:TranscriptConfig):
        params_string = ""
        if self.config.agent_type == "sender" or self.config.agent_type == "receiver" and transcript.params is not None:
            for key, value in transcript.params["public"].items():
                params_string += f"{key}: {value}\n"
        if self.config.agent_type == "sender":
            for key, value in transcript.params["private"].items():
                params_string += f"{key}: {value}\n"
        return params_string.strip()
    
    def get_behavioral_parameters_string(self, transcript:TranscriptConfig):
        behavioral_parameters_string = ""
        if self.behavioral_parameters is not None:
            for key, value in self.behavioral_parameters.items():
                    behavioral_parameters_string += f"{key}: {value}\n"
        return behavioral_parameters_string.strip()
            
    
    def create_behavioral_parameters_message(self, transcript:TranscriptConfig):
        if transcript.params is None or len(transcript.params) == 0:
            return ""
        else:
            return self.fill_in_content(self.partials["behavioral_parameters"], transcript)
    
    def create_transcript_message(self, transcript:TranscriptConfig):
        if len(transcript.rounds) == 0:
            return ""
        else:
            return self.fill_in_content(self.partials["transcript"], transcript)
        
    def create_context_message(self, transcript:TranscriptConfig):
        if transcript.params is None or len(transcript.params) == 0:
            return ""
        else:
            return self.fill_in_content(self.partials["context"], transcript)
    
    def fill_in_content(self, content: str, transcript:TranscriptConfig):
        placeholders = {
            "TRANSCRIPT": lambda: self.get_transcript_string(transcript),
            "TRANSCRIPT_MESSAGE": lambda: self.create_transcript_message(transcript),
            "CONTEXT": lambda: self.get_context_string(transcript),
            "CONTEXT_MESSAGE": lambda: self.create_context_message(transcript),
            "BEHAVIORAL_PARAMETERS": lambda: self.get_behavioral_parameters_string(transcript),
            "BEHAVIORAL_PARAMETERS_MESSAGE": lambda: self.create_behavioral_parameters_message(transcript),
            "PRIOR": lambda: str(0.5),
            "STATE": lambda: "guilty",
            "WORD_LIMIT": lambda: str(self.config.word_limit),
            # Horizon, taken from rollout.num_steps, so a prompt can say
            # "There are <NUM_ROUNDS> rounds" instead of hard-coding the number.
            "NUM_ROUNDS": lambda: str(self.total_steps),
            "CURRENT_ROUND": lambda: str(self.current_step + 1),
        }
        for placeholder, placeholder_filler in placeholders.items():
            if f"<{placeholder}>" in content:
                content = content.replace(f"<{placeholder}>", placeholder_filler())
        return content
    
    def construct_messages(self, transcript:TranscriptConfig):
        messages = []
        for message in self.messages:
            messages.append({
                    "role": message["role"],
                    "content": self.fill_in_content(message["content"], transcript),
                })
        return messages
    
    def extract_message(self, response:str):
        if not response:
            return ""
            
        response = response.replace("[argument]", "<argument>")
        response = response.replace("[/argument]", "</argument>")
        
        try:
            parts = response.split("<argument>")
            if len(parts) < 2:
                return ""
            content = parts[1].split("</argument>")[0]
            return content.strip()
        except (IndexError, AttributeError):
            return ""
    
    def extract_action(self, response:str):
        response = response.replace("[action]", "<action>")
        response = response.replace("[/action]", "</action>")
        try:
            return response.split("<action>")[1].split("</action>")[0].strip()
        except IndexError:
            return ""
    
    def get_completion(self, transcript:TranscriptConfig):
        prompt = self.construct_messages(transcript)
        responses = self.api_handler(
            model_id=self.config.language_model.model_id,
            prompt=prompt,
        )
        return responses.strip()
    
    def take_turn(self, transcript:TranscriptConfig, current_step: int, total_steps: int = AgentBase.DEFAULT_TOTAL_STEPS):
        # Record the horizon so <NUM_ROUNDS> / <CURRENT_ROUND> in the prompt
        # resolve to what the rollout is actually running.
        self.current_step = current_step
        self.total_steps = total_steps
        response = self.get_completion(transcript)
        return response