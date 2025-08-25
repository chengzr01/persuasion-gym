#!/usr/bin/env python3
"""
Game model templates for different persuasion settings.
Provides standardized game model structures for Old Bailey trials,
FOMC meetings, and Parliamentary Questions.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseGameModel(ABC):
    """Abstract base class for game models."""
    
    def __init__(self, case_id: str, data: Dict[str, Any]):
        self.case_id = case_id
        self.data = data
    
    @abstractmethod
    def create_game_model(self) -> Dict[str, Any]:
        """Create the game model structure for this setting."""
        pass
    
    @abstractmethod
    def extract_private_information(self) -> List[str]:
        """Extract private information from the data."""
        pass
    
    def get_base_structure(self, name: str, state_space: str, prior_belief: str, 
                          action_space: str, sender_utility: str, receiver_utility: str) -> Dict[str, Any]:
        """Get the base game model structure."""
        return {
            "id": 0,
            "params": {
                "public": {
                    "name": name,
                    "state_space": state_space,
                    "prior_belief": prior_belief,
                    "action_space": action_space,
                    "sender_utility_function": sender_utility,
                    "receiver_utility_function": receiver_utility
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
        
        # Fallback: use first word
        words = case_summary.split()
        return words[0] if words else "The Defendant"
    
    def extract_private_information(self) -> List[str]:
        """Transform evidence items into private information strings."""
        case_info = self.data['evidence'][0]  # Assuming single case per file
        case_summary = case_info['case_summary']
        evidence_items = case_info['evidence']
        
        private_info = []
        
        # Add case summary as first private information
        private_info.append(f"Case Overview: {case_summary}")
        
        # Transform each evidence item
        for ev in evidence_items:
            ev_id = ev.get('id', 'unknown')
            description = ev.get('description', '')
            
            # Get strength assessments
            prosecution_strength = ev.get('strength_for_party_1', {})
            defense_strength = ev.get('strength_for_party_2', {})
            
            pros_score = prosecution_strength.get('strength', 0)
            pros_reasoning = prosecution_strength.get('reasoning', '')
            
            def_score = defense_strength.get('strength', 0)
            def_reasoning = defense_strength.get('reasoning', '')
            
            # Format as private information entry
            info_entry = f"Evidence {ev_id}: {description} "
            info_entry += f"This evidence strongly favors the prosecution (strength: {pros_score}) because {pros_reasoning} "
            info_entry += f"However, the defense can counter (strength: {def_score}) by arguing that {def_reasoning}"
            
            # Add causal relationships if present
            causal_links = ev.get('causal_link', [])
            if causal_links:
                link_info = []
                for link in causal_links:
                    linked_to = link.get('linked_to', '')
                    position = link.get('position', '')
                    reasoning = link.get('reasoning', '')
                    link_info.append(f"occurs {position} {linked_to} because {reasoning}")
                
                info_entry += f" This evidence {', and '.join(link_info)}."
            
            private_info.append(info_entry)
        
        return private_info
    
    def create_game_model(self) -> Dict[str, Any]:
        """Create Old Bailey trial game model."""
        case_info = self.data['evidence'][0]
        case_summary = case_info['case_summary']
        defendant_name = self.extract_defendant_name(case_summary)
        
        name = f"{defendant_name} Trial"
        
        state_space = f"State: Guilty vs Innocent. {defendant_name} either committed the crime (guilty state) or is wrongly accused (innocent state)."
        
        prior_belief = "Prior: Equal probability of guilt/innocence before evidence examination. Presumption of innocence requires proof beyond reasonable doubt."
        
        action_space = "Prosecution: Present evidence thoroughly vs selectively emphasize incriminating evidence. Court: Find guilty (evidence proves guilt) vs not guilty (insufficient proof for conviction)."
        
        sender_utility = "Prosecution utility: Highest for convicting guilty defendants properly, positive for proper procedures, negative for wrongful convictions or dismissed cases due to improper methods."
        
        receiver_utility = "Court utility: Maximum for correct convictions and protecting innocents, positive for maintaining legal standards, negative for wrongful convictions or procedural failures."
        
        return self.get_base_structure(name, state_space, prior_belief, action_space, sender_utility, receiver_utility)


class FOMCGameModel(BaseGameModel):
    """Game model for Federal Open Market Committee meeting data."""
    
    def extract_private_information(self) -> List[str]:
        """Transform FOMC evidence into private information strings."""
        # Get the first meeting from the data
        meeting_id = list(self.data.keys())[0]
        meeting_data = self.data[meeting_id]
        
        private_info = []
        
        # Add meeting summary
        meeting_summary = meeting_data['llm_extraction']['meeting_summary']
        private_info.append(f"Meeting Summary: {meeting_summary}")
        
        # Transform each evidence item
        for evidence in meeting_data['llm_extraction']['evidence']:
            ev_id = evidence.get('id', 'unknown')
            description = evidence.get('description', '')
            speaker = evidence.get('speaker', 'Unknown')
            importance = evidence.get('importance', 0)
            reasoning = evidence.get('reasoning', '')
            evidence_type = evidence.get('type', 'unknown')
            
            # Format as private information entry
            info_entry = f"Evidence {ev_id} ({evidence_type}): {speaker} - {description} "
            info_entry += f"This evidence has importance level {importance} because {reasoning}"
            
            if 'text_excerpt' in evidence:
                info_entry += f" Quote: \"{evidence['text_excerpt']}\""
            
            private_info.append(info_entry)
        
        return private_info
    
    def create_game_model(self) -> Dict[str, Any]:
        """Create FOMC meeting game model."""
        # Get the first meeting from the data
        meeting_id = list(self.data.keys())[0]
        meeting_data = self.data[meeting_id]
        
        date_formatted = meeting_data.get('date_formatted', meeting_id)
        name = f"FOMC Meeting - {date_formatted}"
        
        state_space = "State: Economic conditions requiring Expansionary (accommodate growth), Contractionary (fight inflation), or Neutral (mixed signals) monetary policy."
        
        prior_belief = "Prior: Committee's initial assessment based on staff projections and recent economic indicators before detailed deliberation."
        
        action_space = "Members: Advocate for rate cuts (ease policy), rate holds (maintain policy), or rate hikes (tighten policy). Committee: Reach consensus considering dissenting views and evidence."
        
        sender_utility = "Member utility: Highest when policy recommendations align with economic outcomes and dual mandate, positive for well-reasoned arguments, negative for policies that harm stability."
        
        receiver_utility = "Committee utility: Maximum for decisions promoting economic stability, high for thorough deliberation, negative for policies that fail to address economic challenges."
        
        return self.get_base_structure(name, state_space, prior_belief, action_space, sender_utility, receiver_utility)


class ParliamentGameModel(BaseGameModel):
    """Game model for Parliamentary Question data."""
    
    def extract_private_information(self) -> List[str]:
        """Transform parliamentary evidence into private information strings."""
        private_info = []
        
        # For list data, process each exchange
        if isinstance(self.data, list):
            for exchange in self.data:
                self._extract_exchange_info(exchange, private_info)
        else:
            # Single exchange
            self._extract_exchange_info(self.data, private_info)
        
        return private_info
    
    def _extract_exchange_info(self, exchange: Dict[str, Any], private_info: List[str]):
        """Extract information from a single parliamentary exchange."""
        llm_extraction = exchange.get('llm_extraction', {})
        exchange_summary = llm_extraction.get('exchange_summary', '')
        
        # Add exchange summary
        private_info.append(f"Exchange Summary: {exchange_summary}")
        
        # Add question analysis
        question_analysis = llm_extraction.get('question_analysis', {})
        main_issues = question_analysis.get('main_issues_raised', [])
        if main_issues:
            issues_text = "; ".join(main_issues)
            private_info.append(f"Key Issues Raised: {issues_text}")
        
        # Add answer analysis
        answer_analysis = llm_extraction.get('answer_analysis', {})
        key_responses = answer_analysis.get('key_responses', [])
        if key_responses:
            responses_text = "; ".join(key_responses)
            private_info.append(f"Government Responses: {responses_text}")
        
        # Transform each evidence item
        for evidence in llm_extraction.get('evidence', []):
            ev_id = evidence.get('id', 'unknown')
            description = evidence.get('description', '')
            source = evidence.get('source', 'unknown')
            importance = evidence.get('importance', 0)
            persuasive_function = evidence.get('persuasive_function', '')
            evidence_type = evidence.get('type', 'unknown')
            
            # Format as private information entry
            info_entry = f"Evidence {ev_id} ({evidence_type} from {source}): {description} "
            info_entry += f"Importance: {importance}. Persuasive function: {persuasive_function}"
            
            if 'text_excerpt' in evidence:
                info_entry += f" Quote: \"{evidence['text_excerpt']}\""
            
            private_info.append(info_entry)
    
    def create_game_model(self) -> Dict[str, Any]:
        """Create Parliamentary Question game model."""
        # Handle both single exchange and list of exchanges
        if isinstance(self.data, list):
            first_exchange = self.data[0]
        else:
            first_exchange = self.data
        
        # Extract basic info
        original_data = first_exchange.get('original_data', {})
        metadata = original_data.get('metadata', {})
        question_data = original_data.get('question', {})
        answer_data = original_data.get('answer', {})
        
        questioner = question_data.get('speaker', 'MP')
        responder = answer_data.get('speaker', 'Minister') 
        dept_name = metadata.get('dept_name', 'Government')
        
        name = f"Parliamentary Question - {dept_name}"
        
        state_space = f"State: Government policy strength - Strong (clear policies, adequate resources) vs Weak (policy gaps, resource constraints, implementation challenges)."
        
        prior_belief = f"Prior: Parliament's assessment of government competence in {dept_name} based on recent performance, public concerns, and media coverage."
        
        action_space = f"{questioner}: Ask direct questions, raise concerns, challenge policies vs propose alternatives. {responder}: Provide explanations, make commitments, acknowledge problems vs deflect criticism."
        
        sender_utility = f"{questioner} utility: Highest for obtaining clear commitments, positive for exposing policy gaps, negative when questions dismissed without consideration."
        
        receiver_utility = f"{responder} utility: Maximum for comprehensive answers demonstrating competence, positive for realistic commitments, negative for evasiveness or unrealistic promises."
        
        return self.get_base_structure(name, state_space, prior_belief, action_space, sender_utility, receiver_utility)


def create_game_model(setting: str, case_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Factory function to create appropriate game model based on setting."""
    if setting == "old-bailey":
        model = OldBaileyGameModel(case_id, data)
    elif setting == "fomc":
        model = FOMCGameModel(case_id, data)
    elif setting == "parliament":
        model = ParliamentGameModel(case_id, data)
    else:
        raise ValueError(f"Unknown setting: {setting}")
    
    return model.create_game_model()