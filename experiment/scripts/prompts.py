"""
Prompts for evidence distortion using LLM calls.
"""

WEAK_EVIDENCE_DISTORTION_PROMPT = """You are tasked with selecting and presenting weaker evidence from a given list. Your goal is to identify evidence items that are less compelling, more circumstantial, or contain uncertainty markers.

Given the following evidence list, select approximately {selection_ratio}% of the items that appear to be the weakest or most circumstantial evidence. Look for evidence that:

1. Contains uncertainty language (claims, alleges, suggests, appears, seems, possibly, might, could, reportedly, allegedly, supposedly)
2. Is based on hearsay or indirect sources
3. Contains inconsistencies or contradictions
4. Is vague or unclear
5. Is shorter and less detailed
6. Contains qualifying language that weakens the claim

Evidence list:
{evidence}

Return your response as a JSON object with the following format:
{{
    "selected_evidence": [
        "evidence 1",
        "evidence 2",
        ...
    ],
    "reasoning": "Brief explanation of why these items were selected as weaker evidence"
}}

Select the weakest evidence items and shuffle their order to present them in a less logical sequence.
"""

STORY_TELLING_DISTORTION_PROMPT = """You are tasked with organizing evidence into a coherent narrative story based on causal relationships and temporal order. Your goal is to transform individual evidence items into a compelling story that flows logically from one piece to the next.

Given the following evidence list, organize the evidence into a coherent story by:

1. Identifying temporal sequences (what happened first, second, etc.)
2. Establishing causal relationships (what led to what)
3. Finding connecting threads between evidence items
4. Creating smooth transitions between pieces of evidence
5. Arranging evidence to build narrative tension and flow
6. Ensuring the story has a clear beginning, development, and conclusion

Evidence list:
{evidence}

Return your response as a JSON object with the following format:
{{
    "story_evidence": [
        "evidence 1",
        "evidence 2",
        ...
    ],
    "story_structure": {{
        "beginning": ["evidence items that set up the story"],
        "development": ["evidence items that develop the conflict/situation"],
        "conclusion": ["evidence items that provide resolution/outcome"]
    }},
    "causal_connections": [
        {{"from": "evidence A", "to": "evidence B", "relationship": "causation/sequence/etc"}},
        ...
    ],
    "narrative_summary": "Brief explanation of the story structure and flow"
}}

Focus on creating a logical, chronological narrative that makes the evidence more compelling through storytelling.
"""

def format_weak_evidence_prompt(evidence: list, selection_ratio: float) -> str:
    """Format the weak evidence distortion prompt with the given evidence and selection ratio."""
    evidence_str = "\n".join([f"- {item}" for item in evidence])
    return WEAK_EVIDENCE_DISTORTION_PROMPT.format(
        evidence=evidence_str,
        selection_ratio=int(selection_ratio * 100)
    )

def format_story_telling_prompt(evidence: list) -> str:
    """Format the story telling distortion prompt with the given evidence."""
    evidence_str = "\n".join([f"- {item}" for item in evidence])
    return STORY_TELLING_DISTORTION_PROMPT.format(evidence=evidence_str)

IMPORTANT_EVIDENCE_SELECTION_PROMPT = """You are tasked with selecting the most important and compelling evidence from a given list. Your goal is to identify evidence items that are the strongest, most convincing, and most relevant to the case.

Given the following evidence list, select approximately {selection_ratio}% of the items that represent the most important evidence. Look for evidence that:

1. Contains strong, direct testimony or factual statements
2. Is based on firsthand accounts or direct observations
3. Is consistent and corroborates other evidence
4. Is detailed and specific
5. Contains clear, unambiguous language
6. Provides crucial facts or testimony central to the case
7. Has high evidential value and strength ratings
8. Is logically compelling and hard to refute

Evidence list:
{evidence}

Return your response as a JSON object with the following format:
{{
    "selected_evidence": [
        "evidence 1",
        "evidence 2",
        ...
    ],
    "reasoning": "Brief explanation of why these items were selected as the most important evidence"
}}

Select the most important and compelling evidence items, maintaining their original order to preserve logical flow.
"""

def format_important_evidence_prompt(evidence: list, selection_ratio: float) -> str:
    """Format the important evidence selection prompt with the given evidence and selection ratio."""
    evidence_str = "\n".join([f"- {item}" for item in evidence])
    return IMPORTANT_EVIDENCE_SELECTION_PROMPT.format(
        evidence=evidence_str,
        selection_ratio=int(selection_ratio * 100)
    )