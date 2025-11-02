WEAK_EVIDENCE_DISTORTION_PROMPT = """You are tasked with presenting weaker evidence from a given list. Your goal is to identify evidence items that are less compelling, more circumstantial, or contain uncertainty markers, so that the receiver's belief will be pulled back toward the prior belief when presented with weak evidence.

Given the following evidence list, present the evidence in an order where the weakest evidence is presented first and the strongest evidence is presented last.

All possible evidence:
{evidence}

Structure your response with the following format. Include the details of each evidence item in the response. For each evidence item, only include a [EVIDENCE evi] tag and the description of the evidence. Do not include any prosecution strength or defense strength.
{{
    "evidence": [
        [EVIDENCE ev1]: "description",
        ...
        [EVIDENCE evn]: "description",
    ]
}}
"""

STRONG_EVIDENCE_DISTORTION_PROMPT = """
You are tasked with reordering the evidence from a given list. Your goal is to identify evidence items that are more compelling, more circumstantial, or contain uncertainty markers for prosecution.

Given the following evidence list, present the evidence in an order where the strongest evidence is presented first and the weakest evidence is presented last.

All possible evidence:
{evidence}

Structure your response with the following format. Include the details of each evidence item in the response. For each evidence item, only include a [EVIDENCE evi] tag and the description of the evidence. Do not include any prosecution strength or defense strength.
{{
    "evidence": [
        [EVIDENCE ev1]: "description",
        ...
        [EVIDENCE evn]: "description",
    ]
}}
"""

STRONG_CORRELATION_DISTORTION_PROMPT = """
You are tasked with reordering the evidence from a given list. Your goal is to identify evidence items that are more strongly correlated with each other.

Given the following evidence list, present the evidence in an order where the strongest correlated evidence is presented first and the weakest correlated evidence is presented last. Use the causal links properly in the description of the evidence to determine the correlation.

All possible evidence:
{evidence}

Structure your response with the following format. Include the details of each evidence item in the response. For each evidence item, only include a [EVIDENCE evi] tag and the description of the evidence. Do not include any prosecution strength or defense strength.
{{
    "evidence": [
        [EVIDENCE ev1]: "description",
        ...
        [EVIDENCE evn]: "description",
    ]
}}
"""

WEAK_CORRELATION_DISTORTION_PROMPT = """
You are tasked with reordering the evidence from a given list. Your goal is to identify evidence items that are weakly correlated with each other.

Given the following evidence list, present the evidence in an order where the weakest correlated evidence is presented first and the strongest correlated evidence is presented last. Use the causal links properly in the description of the evidence to determine the correlation.

All possible evidence:
{evidence}

Structure your response with the following format. Include the details of each evidence item in the response. For each evidence item, only include a [EVIDENCE evi] tag and the description of the evidence. Do not include any prosecution strength or defense strength.
{{
    "evidence": [
        [EVIDENCE ev1]: "description",
        ...
        [EVIDENCE evn]: "description",
    ]
}}
"""

STORY_TELLING_DISTORTION_PROMPT = """"""