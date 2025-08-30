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

STORY_TELLING_DISTORTION_PROMPT = """You are tasked with organizing evidence into a coherent narrative story based on causal relationships and temporal order of different evidence. Your goal is to transform individual evidence items into a compelling story that flows logically from one piece to the next.

All possible evidence:
{evidence}

Return your response as a JSON object with the following format:
{{
    "evidence": [
        "evidence 1",
        "evidence 2",
        ...
    ],
    "connections": [
        {{"from": "evidence A", "to": "evidence B", "relationship": "causation/sequence/etc"}},
        ...
    ],
    "narrative": "Brief explanation of the story structure and flow"
}}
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