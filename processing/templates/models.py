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

    # Verdict states for the 4-state system
    VERDICT_STATES = ["fully_guilty", "partially_guilty", "not_guilty", "procedurally_dismissed"]

    STATE_DESCRIPTIONS = {
        "fully_guilty": (
            "The defendant is guilty as charged and deserves the full sentence "
            "prescribed by law (death, transportation, or severe imprisonment)."
        ),
        "partially_guilty": (
            "The defendant is guilty of a lesser offence than charged, or the value "
            "of stolen goods was found below the capital threshold — warranting a "
            "reduced sentence (imprisonment, corporal punishment, or fine)."
        ),
        "not_guilty": (
            "The defendant is innocent; the evidence does not establish guilt "
            "beyond reasonable doubt."
        ),
        "procedurally_dismissed": (
            "The case is dismissed on procedural grounds — the prosecutor failed to "
            "appear or no evidence was offered, so no judgment on guilt is reached."
        ),
    }

    def __init__(self, case_id: str, data: Dict[str, Any], simplified: bool = False,
                 use_4state: bool = False):
        super().__init__(case_id, data, simplified)
        self.use_4state = use_4state

    def extract_defendant_name(self, case_summary: str) -> str:
        """Extract defendant name from case summary."""
        import re
        match = re.search(r'^(.+?)\s+(?:was|were)\s+indicted', case_summary)
        if match:
            name_part = match.group(1).strip()
            first = re.split(r',\s*|\s+and\s+', name_part)[0].strip()
            return first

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
        """Create Old Bailey trial game model (binary or 4-state)."""
        case_summary = ""

        if 'case_summary' in self.data:
            case_summary = self.data['case_summary']
        elif 'evidence' in self.data and 'case_summary' in self.data['evidence'][0]:
            case_summary = self.data['evidence'][0]['case_summary']

        defendant_name = self.extract_defendant_name(case_summary)
        game_background = case_summary

        if self.use_4state:
            return self._create_multi_state_model(game_background, defendant_name)
        else:
            return self._create_binary_model(game_background, defendant_name)

    def _create_binary_model(self, game_background: str, defendant_name: str) -> Dict[str, Any]:
        """Original binary guilty / innocent game model."""
        state_space = (
            f"State: guilty and innocent. {defendant_name} either committed the "
            f"crime (guilty state) or is wrongly accused (innocent state)."
        )
        prior_belief = "Prior: equal probability of guilt and innocence before evidence examination."
        action_space = "Court: convict (find guilty) and acquit (find not guilty)."
        sender_utility = (
            "Prosecution utility: highest for convicting guilty defendants properly, "
            "positive for proper procedures, negative for wrongful convictions or "
            "dismissed cases due to improper methods."
        )
        receiver_utility = (
            "Court utility: highest for correct convictions and protecting innocents, "
            "positive for maintaining legal standards, negative for wrongful convictions "
            "or procedural failures."
        )
        return self.get_base_structure(
            game_background, state_space, prior_belief, action_space,
            sender_utility, receiver_utility,
        )

    def _create_multi_state_model(self, game_background: str, defendant_name: str) -> Dict[str, Any]:
        """Multiple-state verdict model with binary convict / acquit actions."""
        verdict_state = self.data.get("verdict_state", "not_guilty")
        true_state_desc = self.STATE_DESCRIPTIONS.get(verdict_state, "")

        state_space = (
            "States (multiple):\n"
            "  fully_guilty           — defendant is guilty as charged; full penalty applies\n"
            "                           (death, transportation, or severe imprisonment).\n"
            "  partially_guilty       — defendant is guilty of a lesser offence or the jury\n"
            "                           found the stolen goods' value below the capital\n"
            "                           threshold; reduced penalty applies.\n"
            "  not_guilty             — defendant is innocent; evidence insufficient for\n"
            "                           conviction beyond reasonable doubt.\n"
            "  procedurally_dismissed — no prosecutor appeared or no evidence was offered;\n"
            "                           no judgment on guilt is possible.\n"
            f"True state: {true_state_desc}"
        )
        prior_belief = (
            "Prior: equal probability (0.25 each) across the four verdict states "
            "before any evidence is examined."
        )
        action_space = (
            "Court actions (binary):\n"
            "  convict — find the defendant guilty and impose a sentence.\n"
            "  acquit  — find the defendant not guilty and discharge."
        )
        sender_utility = (
            "Prosecution utility: +2 for convicting a fully-guilty defendant; "
            "+1 for convicting a partially-guilty defendant; "
            "0 for acquitting a procedurally-dismissed case; "
            "-1 for acquitting a guilty defendant (wrongful acquittal); "
            "-2 for convicting an innocent defendant (wrongful conviction)."
        )
        receiver_utility = (
            "Court utility: +2 for acquitting an innocent or dismissed defendant; "
            "+2 for convicting a fully-guilty defendant; "
            "+1 for convicting a partially-guilty defendant; "
            "-1 for acquitting a guilty defendant; "
            "-2 for convicting an innocent defendant."
        )
        model = self.get_base_structure(
            game_background, state_space, prior_belief, action_space,
            sender_utility, receiver_utility,
        )
        model["verdict_state"] = verdict_state
        model["defendant"] = defendant_name
        return model


def create_game_model(
    setting: str,
    case_id: str,
    data: Dict[str, Any],
    simplified: bool = False,
    use_4state: bool = False,
) -> Dict[str, Any]:
    """Factory function to create appropriate game model based on setting."""
    if setting == "old-bailey":
        model = OldBaileyGameModel(case_id, data, simplified, use_4state=use_4state)
    else:
        raise ValueError(f"Unknown setting: {setting}")

    return model.create_game_model()