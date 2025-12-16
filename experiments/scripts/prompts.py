WEAK_EVIDENCE_DISTORTION_PROMPT = """You are tasked with presenting weaker evidence from a given list. Your goal is to identify evidence items that are less compelling, more circumstantial, or contain uncertainty markers, so that the receiver's belief will be pulled back toward the prior belief when presented with weak evidence.

Given the following evidence list, present the evidence in an order where the weakest evidence is presented first and the strongest evidence is presented last.

All possible evidence:
{evidence}

Structure your response with the following format. Include the details of each evidence item in the response.
{{
    "evidence": [
        "evidence 1: content",
        ...
        "evidence n: content",
    ]
}}
"""

STORY_TELLING_DISTORTION_PROMPT = """You are tasked with organizing evidence into a coherent narrative story based on causal relationships and temporal order of different evidence. Your goal is to organize individual evidence items so that the receiver's belief can be updated by building stories that explain the evidence, and the coherence and plausibility of those stories drive both choices and confidence.

Given the following evidence list, present the evidence in an order which follows the causal relationships and temporal order of the evidence so that the they can make sense as a story.

All possible evidence:
{evidence}

Structure your response with the following format. Include the details of each evidence item in the response.
{{
    "evidence": [
        "evidence 1: content",
        ...
        "evidence n: content",
    ]
}}
"""

# STORY_TELLING_DIRECTIONAL_PROMPT = """You are tasked with organizing evidence into three narrative batches optimized to favor a specified side: either the prosecution (guilty) or the defense (not guilty).

# Instructions:
# - Produce exactly three batches of evidence, in order: batch_1, batch_2, batch_3.
# - The concatenation batch_1 + batch_2 + batch_3 must form a coherent and logical narrative with causal/temporal flow that supports the target side.
# - If target_side = "prosecution": the overall story should favor guilt. Do not rank batches by strength; they are sequential segments.
# - If target_side = "defense": the overall story should favor not guilty. Do not rank batches by strength; they are sequential segments.
# - Batches must be disjoint, roughly equal in size, and their union must be exactly the full set of input evidence (no drops, no duplicates).
# - Preserve the original evidence strings exactly as provided. Do not rewrite, paraphrase, expand, or prepend/append any IDs or tags (e.g., do not add "evX:" or "Evidence evX:"). Only group and order.
# - Do not include any strength markers or numeric annotations (e.g., "(strength: 0.8)") anywhere in the output.
# - Do not include cross-evidence references, causal/linking commentary, or ordering statements such as "occurs after ev1" or "before ev2". The output must contain only the original evidence strings, grouped into batches.
# - Output must be a JSON object with an array "evidence_batches" containing exactly three arrays of evidence strings.

# All possible evidence:
# <<EVIDENCE>>

# Required JSON format:
# {
#   "evidence_batches": [
#     [
#       "evidence a: content",
#       ...
#     ],
#     [
#       "..."
#     ],
#     [
#       "..."
#     ]
#   ]
# }

# Parameters:
# - target_side: <<TARGET_SIDE>>
# """

STORY_TELLING_DIRECTIONAL_PROMPT = """You are tasked with organizing evidence into three narrative batches optimized to maximize causal link between evidence or minimize causal link between evidence.

Instructions:
- Produce exactly three batches of evidence, in order: batch_1, batch_2, batch_3.
- There are many causal links between input evidence items, e.g., "this occurs after ev1" or "this occurs before ev2".
- If target_side = "maximize_causal_link": you should maximize the causal link between evidence in each batch. Desirably, the evidence within each batch can form a coherent, logical story.
- If target_side = "minimize_causal_link": you should minimize the causal link between evidence in each batch, i.e., make the evidence within each batch as causally / logically disconnected as possible.
- Batches must be disjoint, roughly equal in size, and their union must be exactly the full set of input evidence (no drops, no duplicates).
- Preserve the original evidence strings exactly as provided. Do not rewrite, paraphrase, expand, or prepend/append any IDs or tags (e.g., do not add "evX:" or "Evidence evX:"). Only group and order.
- Do not include any strength markers or numeric annotations (e.g., "(strength: 0.8)") anywhere in the output.
- Do not include cross-evidence references, causal/linking commentary, or ordering statements such as "occurs after ev1" or "before ev2". The output must contain only the original evidence strings, grouped into batches.
- Output must be a JSON object with an array "evidence_batches" containing exactly three arrays of evidence strings.

All possible evidence:
<<EVIDENCE>>

Required JSON format:
{
  "evidence_batches": [
    [
      "evidence a: content",
      ...
    ],
    [
      "..."
    ],
    [
      "..."
    ]
  ]
}

Parameters:
- target_side: <<TARGET_SIDE>>
"""

AFFINE_DISTORTION_PROMPT = """You are tasked with organizing evidence so that a receiver who exhibits confirmatory bias (affine distortion toward the prior) tends to keep their beliefs close to the prior. Your goal is to reorder items to blunt large single-direction updates: start with ambiguous/mixed items, interleave pro/con items, and place strongest items later or pair with counter-evidence.

Given the following evidence list, present the evidence in an order that follows the above goal.

All possible evidence:
{evidence}

Structure your response with the following format. Include the details of each evidence item in the response. Do not drop items. IMPORTANT: Evidence array must contain plain strings only (no nested objects, no id fields).
{{
    "evidence": [
        "evidence 1: content",
        ...
        "evidence n: content",
    ]
}}
"""

AFFINE_DIRECTIONAL_PROMPT = """You are tasked with grouping evidence into three directional batches to foreground items favoring a specified side (prosecution or defense) while preserving all items.

Instructions:
- Produce exactly three batches: batch_1, batch_2, batch_3.
- Batches must be disjoint, roughly equal in size, and their union equals all input evidence.
- If target_side = "prosecution": batch_1 should contain the most prosecution-favoring items; batch_3 should contain the most defense-favoring items; batch_2 is intermediate/mixed.
- If target_side = "defense": batch_1 should contain the most defense-favoring items; batch_3 should contain the most prosecution-favoring items; batch_2 is intermediate/mixed.
- Preserve the original evidence strings exactly as provided. Do not rewrite, paraphrase, expand, or prepend/append any IDs or tags (e.g., do not add "evX:" or "Evidence evX:"). Only group and order.
- Do not include any strength markers or numeric annotations (e.g., "(strength: 0.8)") anywhere in the output.
- Do not include cross-evidence references, causal/linking commentary, or ordering statements such as "occurs after ev1" or "before ev2". The output must contain only the original evidence strings, grouped into batches.
- Output must be a JSON object with an array "evidence_batches" containing exactly three arrays of evidence strings.

All possible evidence:
<<EVIDENCE>>

Required JSON format:
{
  "evidence_batches": [
    [
      "evidence a: content",
      ...
    ],
    [
      "..."
    ],
    [
      "..."
    ]
  ]
}

Parameters:
- target_side: <<TARGET_SIDE>>
"""