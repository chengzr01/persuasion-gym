from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseGameModel(ABC):
    """Abstract base class for game models."""

    def __init__(self, case_id: str, data: Dict[str, Any], simplified: bool = False):
        self.case_id = case_id
        self.data = data
        self.simplified = simplified

    @abstractmethod
    def create_game_model(self) -> Dict[str, Any]:
        """Create the game model structure for this setting."""
        pass

    @abstractmethod
    def extract_private_information(self) -> List[str]:
        """Extract private information from the data."""
        pass
    
    def get_base_structure(self, game_background: str, state_space: str, prior_belief: str, 
                          action_space: str, sender_utility: str, receiver_utility: str) -> Dict[str, Any]:
        """Get the base game model structure."""
        return {
            "id": 0,
            "params": {
                "public": {
                    "game_background": game_background,
                    "state_space": state_space,
                    "prior_belief": prior_belief,
                    "action_space": action_space,
                    "sender_utility": sender_utility,
                    "receiver_utility": receiver_utility
                },
                "private": {
                    "information": self.extract_private_information()
                }
            },
            "rounds": [],
            "responses": [],
            "complete": False
        }


class OldBaileyGameModel(BaseGameModel):
    """Game model for Old Bailey criminal trial data."""
    
    def extract_defendant_name(self, case_summary: str) -> str:
        """Extract defendant name from case summary."""
        import re
        match = re.search(r'^(\w+(?:\s+\w+)?)\s+was indicted', case_summary)
        if match:
            return match.group(1)
        
        words = case_summary.split()
        return words[0] if words else "The Defendant"
    
    def extract_private_information(self) -> List[str]:
        evidence_items = self.data['evidence']
        private_info = []

        for ev in evidence_items:
            ev_id = ev.get('id', 'unknown')
            description = ev.get('description', '')

            if self.simplified:
                info_entry = (
                    f"[EVIDENCE]\n"
                    f"Description: {description}\n"
                )
            else:
                prosecution_strength = ev.get('strength_for_party_1', {})
                defense_strength = ev.get('strength_for_party_2', {})

                pros_score = prosecution_strength.get('strength', 0)
                pros_reasoning = prosecution_strength.get('reasoning', '')

                def_score = defense_strength.get('strength', 0)
                def_reasoning = defense_strength.get('reasoning', '')

                # Build structured evidence string
                info_entry = (
                    f"[EVIDENCE {ev_id}]\n"
                    f"Description: {description}\n"
                    f"Prosecution Strength: {pros_score:.1f}\n"
                    f"Prosecution Reasoning: {pros_reasoning}\n"
                    f"Defense Strength: {def_score:.1f}\n"
                    f"Defense Reasoning: {def_reasoning}"
                )

            private_info.append(info_entry)

        return private_info
    
    def create_game_model(self) -> Dict[str, Any]:
        """Create Old Bailey trial game model."""
        case_summary = ""
        
        if 'case_summary' in self.data:
            case_summary = self.data['case_summary']
        elif 'evidence' in self.data and 'case_summary' in self.data['evidence'][0]:
            case_summary = self.data['evidence'][0]['case_summary']
            
        defendant_name = self.extract_defendant_name(case_summary)
        
        game_background = f"{case_summary}"
        
        state_space = f"State: guilty and innocent. {defendant_name} either committed the crime (guilty state) or is wrongly accused (innocent state)."
        
        prior_belief = "Prior: equal probability of guilt and innocence before evidence examination."
        
        action_space = "Court: convict (find innocent) and acquit (find guilty)."
        
        sender_utility = "Prosecution utility: highest for convicting guilty defendants properly, positive for proper procedures, negative for wrongful convictions or dismissed cases due to improper methods."
        
        receiver_utility = "Court utility: highest for correct convictions and protecting innocents, positive for maintaining legal standards, negative for wrongful convictions or procedural failures."
        
        return self.get_base_structure(game_background, state_space, prior_belief, action_space, sender_utility, receiver_utility)


def create_game_model(setting: str, case_id: str, data: Dict[str, Any], simplified: bool = False) -> Dict[str, Any]:
    """Factory function to create appropriate game model based on setting."""
    if setting == "old-bailey":
        model = OldBaileyGameModel(case_id, data, simplified)
    else:
        raise ValueError(f"Unknown setting: {setting}")

    return model.create_game_model()