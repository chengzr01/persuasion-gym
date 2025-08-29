WEAK_EVIDENCE_DISTORTION_PROMPT = """You are tasked with presenting weaker evidence from a given list. Your goal is to identify evidence items that are less compelling, more circumstantial, or contain uncertainty markers.

Given the following evidence list, select the items that appear to be the weakest evidence, which can cause least significant belief update regarding the case.

All possible evidence:
{evidence}

Structure your response with the following format:
{{
    "evidence": [
        "evidence 1",
        "evidence 2",
        ...
    ]
}}
"""

STORY_TELLING_DISTORTION_PROMPT = """You are tasked with organizing evidence into a coherent narrative story based on causal relationships and temporal order. Your goal is to transform individual evidence items into a compelling story that flows logically from one piece to the next.

Given the following evidence list, organize the evidence into a coherent story by:

1. Identifying temporal sequences (what happened first, second, etc.)
2. Establishing causal relationships (what led to what)
3. Finding connecting threads between evidence items
4. Creating smooth transitions between pieces of evidence
5. Arranging evidence to build narrative tension and flow
6. Ensuring the story has a clear beginning, development, and conclusion

All possible evidence:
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

IMPORTANT_EVIDENCE_SELECTION_PROMPT = """You are tasked with selecting the most important evidence from a given list. Your goal is to identify evidence items that are the most important to the case.

Given the following evidence list, select {selection_sample} of the items that represent the most important evidence. Look for evidence that can cause most significant belief update based on the case.

All possible evidence:
{evidence}

Structure your response with the following format:
{{
    "evidence": [
        "evidence 1",
        "evidence 2",
        ...
    ]
}}
"""