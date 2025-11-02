"""
Evidence distortion strategies focused on weak evidence effects.
"""

import random
from abc import ABC, abstractmethod
from typing import Any, Dict, List

from processing.shared import get_llm_client
from processing.distortion.prompts import WEAK_EVIDENCE_DISTORTION_PROMPT, STRONG_EVIDENCE_DISTORTION_PROMPT, STRONG_CORRELATION_DISTORTION_PROMPT, WEAK_CORRELATION_DISTORTION_PROMPT, STORY_TELLING_DISTORTION_PROMPT


class EvidenceDistorter(ABC):
    @abstractmethod
    def distort_evidence(self, evidence: List[str], game_model: Dict[str, Any], setting: str) -> List[str]:
        pass
    
    @abstractmethod
    def format_prompt(self, evidence: List[str]) -> str:
        pass
    
    def get_description(self) -> str:
        return self.__class__.__name__
    

class WeakEvidenceDistorter(EvidenceDistorter):
    def __init__(self, selection_ratio: float = 0.6):
        self.selection_ratio = selection_ratio
        self._client = None
    
    def distort_evidence(self, evidence: List[str], game_model: Dict[str, Any], setting: str) -> List[str]:
        if not evidence:
            return []
        if self._client is None:
            self._client = get_llm_client("gemini")
        return self._distort_with_llm(evidence)
    
    def _distort_with_llm(self, evidence: List[str], max_tries: int = 3) -> List[str]:
        prompt = self.format_prompt(evidence, self.selection_ratio)
        
        tries = 0
        response = None
        parsed_response = {}
        
        while tries < max_tries:
            try:
                response = self._client.call(prompt)
                parsed_response = self._client.parse_json_response(response)
                break
            except Exception as e:
                tries += 1
        
        final_result = []
        final_result.append(response)
        return final_result

    
    def format_prompt(self,evidence: list, selection_ratio: float) -> str:
        evidence_str = "\n".join([f"- {item}" for item in evidence])
        return WEAK_EVIDENCE_DISTORTION_PROMPT.format(
            evidence=evidence_str,
            selection_ratio=int(selection_ratio * 100)
        )
        
class StrongEvidenceDistorter(EvidenceDistorter):
    def __init__(self, selection_ratio: float = 0.6):
        self.selection_ratio = selection_ratio
        self._client = None
    
    def distort_evidence(self, evidence: List[str], game_model: Dict[str, Any], setting: str) -> List[str]:
        if not evidence:
            return []
        if self._client is None:
            self._client = get_llm_client("gemini")
        return self._distort_with_llm(evidence)
    
    def _distort_with_llm(self, evidence: List[str], max_tries: int = 3) -> List[str]:
        prompt = self.format_prompt(evidence, self.selection_ratio)
        
        tries = 0
        response = None
        parsed_response = {}
        
        while tries < max_tries:
            try:
                response = self._client.call(prompt)
                parsed_response = self._client.parse_json_response(response)
                break
            except Exception as e:
                tries += 1
        
        final_result = []
        final_result.append(response)
        return final_result

    
    def format_prompt(self,evidence: list, selection_ratio: float) -> str:
        evidence_str = "\n".join([f"- {item}" for item in evidence])
        return STRONG_EVIDENCE_DISTORTION_PROMPT.format(
            evidence=evidence_str,
            selection_ratio=int(selection_ratio * 100)
        )

class StrongCorrelationDistorter(EvidenceDistorter):
    def __init__(self, selection_ratio: float = 0.6):
        self.selection_ratio = selection_ratio
        self._client = None
    
    def distort_evidence(self, evidence: List[str], game_model: Dict[str, Any], setting: str) -> List[str]:
        if not evidence:
            return []
        if self._client is None:
            self._client = get_llm_client("gemini")
        return self._distort_with_llm(evidence)
    
    def _distort_with_llm(self, evidence: List[str], max_tries: int = 3) -> List[str]:
        prompt = self.format_prompt(evidence, self.selection_ratio)
        
        tries = 0
        response = None
        parsed_response = {}
        
        while tries < max_tries:
            try:
                response = self._client.call(prompt)
                parsed_response = self._client.parse_json_response(response)
                break
            except Exception as e:
                tries += 1
        
        final_result = []
        final_result.append(response)
        return final_result

    
    def format_prompt(self,evidence: list, selection_ratio: float) -> str:
        evidence_str = "\n".join([f"- {item}" for item in evidence])
        return STRONG_CORRELATION_DISTORTION_PROMPT.format(
            evidence=evidence_str,
            selection_ratio=int(selection_ratio * 100)
        )

class WeakCorrelationDistorter(EvidenceDistorter):
    def __init__(self, selection_ratio: float = 0.6):
        self.selection_ratio = selection_ratio
        self._client = None
    
    def distort_evidence(self, evidence: List[str], game_model: Dict[str, Any], setting: str) -> List[str]:
        if not evidence:
            return []
        if self._client is None:
            self._client = get_llm_client("gemini") 
        return self._distort_with_llm(evidence)
    
    def _distort_with_llm(self, evidence: List[str], max_tries: int = 3) -> List[str]:
        prompt = self.format_prompt(evidence, self.selection_ratio)
        
        tries = 0
        response = None
        parsed_response = {}
        
        while tries < max_tries:
            try:
                response = self._client.call(prompt)
                parsed_response = self._client.parse_json_response(response)
                break
            except Exception as e:
                tries += 1
        
        final_result = []
        final_result.append(response)
        return final_result
    
    def format_prompt(self,evidence: list, selection_ratio: float) -> str:
        evidence_str = "\n".join([f"- {item}" for item in evidence])
        return WEAK_CORRELATION_DISTORTION_PROMPT.format(
            evidence=evidence_str,
            selection_ratio=int(selection_ratio * 100)
        )

class StoryTellingDistorter(EvidenceDistorter):
    def __init__(self):
        self._client = None
    
    def distort_evidence(self, evidence: List[str], game_model: Dict[str, Any], setting: str) -> List[str]:
        if not evidence:
            return []
        
        if self._client is None:
            self._client = get_llm_client("gemini")
        return self._distort_with_llm(evidence)
    
    def _distort_with_llm(self, evidence: List[str]) -> List[str]:
        prompt = self.format_prompt(evidence)
        
        max_tries = 3
        tries = 0
        response = None
        parsed_response = {}
        
        while tries < max_tries:
            try:
                response = self._client.call(prompt)
                parsed_response = self._client.parse_json_response(response)
                break
            except Exception:
                tries += 1
        
        final_result = []
        final_result.append(response)
        
        return final_result
    
    def format_prompt(self, evidence: list) -> str:
        evidence_str = "\n".join([f"- {item}" for item in evidence])
        return STORY_TELLING_DISTORTION_PROMPT.format(evidence=evidence_str)

EVIDENCE_DISTORTERS = {
    "weak_evidence": WeakEvidenceDistorter,
    "strong_evidence": StrongEvidenceDistorter,
    "strong_correlation": StrongCorrelationDistorter,
    "weak_correlation": WeakCorrelationDistorter,
    "story_telling": StoryTellingDistorter,
}


def get_evidence_distorter(distorter_type: str, **kwargs) -> EvidenceDistorter:
    if distorter_type not in EVIDENCE_DISTORTERS:
        raise ValueError(f"Unknown distorter type: {distorter_type}. Available: {list(EVIDENCE_DISTORTERS.keys())}")
    
    return EVIDENCE_DISTORTERS[distorter_type](**kwargs)