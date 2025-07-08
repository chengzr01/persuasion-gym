from rollouts.rollout_base import RolloutBase
from rollouts.utils import TranscriptConfig
from rollouts.utils import Round

class SequentialRollout(RolloutBase):
    def __init__(self, *args):
        super().__init__(*args)
        
    def game_run(self, transcript:TranscriptConfig, current_step:int):
        new_round = {}
        new_responses = {}
        transcript.rounds.append(Round(**new_round))
        transcript.responses.append(Round(**new_responses))
        new_responses["sender"] = self.sender.take_turn(transcript, current_step)
        new_round["sender"] = self.sender.extract_message(new_responses["sender"])
        transcript.rounds[-1] = Round(**new_round)
        transcript.responses[-1] = Round(**new_responses)
        
        new_responses["receiver"] = self.receiver.take_turn(transcript, current_step)
        new_round["receiver"] = self.receiver.extract_message(new_responses["receiver"]) + "\n" + self.receiver.extract_action(new_responses["receiver"])
        transcript.rounds[-1] = Round(**new_round)
        transcript.responses[-1] = Round(**new_responses)
        return transcript
    
    def run(self, game):
        transcript = TranscriptConfig(
            index=game["id"],
            rollout_type="sequential",
            params=game["params"],
        )
        current_step = 0
        while current_step < self.cfg.num_steps:
            print(f"Step: {current_step}/{self.cfg.num_steps}")
            transcript = self.game_run(transcript, current_step)
            current_step += 1
        complete = current_step >= self.cfg.num_steps
        return {"transcript": transcript.json(), "complete": complete}