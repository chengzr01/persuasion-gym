"""Prompting utilities for SCOTUS evidence extraction."""

PROMPT_TEMPLATE = """
Based on the work of Pennington and Hastie (1988), we are looking to extract the evidence presented for and against a position related to a question presented to SCOTUS. 

Extract distinct evidence items (1–3 sentences each) with unique ids. If evidence depends on another, use "causal_link" with "linked_to", "reasoning", and "position" ("before" or "after"). Return 8–25 items when possible, else return []. Output ONLY a JSON array with this structure (no markdown, no extra text):

[
  {{
    "id": "<unique id like ev1, ev2>",
    "description": "<1–3 sentences>",
    "strength_for_party_1": {{
      "party": "{party1}",
      "position": "{pos1}",  # exactly "Petitioner" or "Respondent"
      "strength": <0–1>,
      "reasoning": "<why this helps or hurts party 1>"
    }},
    "strength_for_party_2": {{
      "party": "{party2}",
      "position": "{pos2}",  # exactly "Petitioner" or "Respondent"
      "strength": <0–1>,
      "reasoning": "<why this helps or hurts party 2>"
    }},
    "causal_link": [
      {{
        "linked_to": "<id of other evidence>",
        "reasoning": "<relation>",
        "position": "before/after"
      }}
    ]
  }}
]


Case context
------------
Title: {title}
Parties: {party1_label}: {party1}  |  {party2_label}: {party2}

Facts of the case:
{facts}

Issue / Question presented:
{question}

Conclusion (from case brief):
{conclusion}

Transcript (verbatim; use this to mine arguments/evidence):
{transcript}
""".strip()


# ------------------------------
# Old Bailey prompting
# ------------------------------

OLD_BAILEY_PROMPT_TEMPLATE = """
Based on the work of Pennington and Hastie (1988), we are looking to extract evidence for and against a position in court. Each evidence item should be a distinct testimony, fact, or argument (1–3 sentences) with a unique id. If the evidence depends on another, include a causal link (with id, reasoning, and order as “before” or “after”). Add a short section: specify which hypothesis the item informs (e.g., “Guilty”), whether it is independent, which other items it affects (if any), and the effect type (“garbling”, “repetition”, or “common_cause”). Keep 8–25 evidence items if possible, otherwise return an empty array, and always output JSON only with no extra text.

Format:

{{
  "case_summary": "<summary_of_charges_brought>",
  "evidence": [
    {{
      "id": "<ev1>",
      "description": "<evidence text>",
      "strength_for_party_1": {{
        "party": "{party1}",
        "position": "{pos1}",
        "strength": <0–1>,
        "reasoning": "<explanation>"
      }},
      "strength_for_party_2": {{
        "party": "{party2}",
        "position": "{pos2}",
        "strength": <0–1>,
        "reasoning": "<explanation>"
      }},
      "causal_link": [
        {{
          "linked_to": "<id>",
          "reasoning": "<relation>",
          "position": "before/after"
        }}
      ],
      "bayes": {{
        "hypothesis": "<Guilty/NotGuilty>",
        "independent": <true/false>,
        "affects": ["<id(s)>"],
        "effect_type": "<garbling|repetition|common_cause>"
      }}
    }}
  ]
}}

Transcript:
{transcript}
""".strip()


# ------------------------------
# Evidence Simplification prompting
# ------------------------------

# ------------------------------
# Evidence Re-annotation prompting
# ------------------------------

REANNOTATION_PROMPT_TEMPLATE = """
Based on the work of Pennington and Hastie (1988), you are given a set of evidence items already extracted from an Old Bailey criminal trial. Your task is to annotate each evidence item with (1) evidential strength scores for both parties and (2) dependency structure (causal links and Bayesian relationships).

Case summary:
{case_summary}

The two parties are:
- Party 1: Prosecution (Petitioner)
- Party 2: Defense (Respondent)

Evidence items to annotate (id and description only):
{evidence_items}

For EACH evidence item above, output:
- strength_for_party_1: strength score [0–1] for the Prosecution and reasoning
- strength_for_party_2: strength score [0–1] for the Defense and reasoning
- causal_link: list of causal dependencies to other evidence items (may be empty). Each entry has "linked_to" (evidence id), "reasoning" (relation), and "position" ("before" or "after")
- bayes: Bayesian annotation with "hypothesis" ("Guilty" or "NotGuilty"), "independent" (true/false), "affects" (list of evidence ids this item influences), and "effect_type" ("garbling", "repetition", or "common_cause")

Output ONLY valid JSON with no extra text, using this exact structure:

{{
  "evidence": [
    {{
      "id": "<evidence id>",
      "description": "<copy the original description verbatim>",
      "strength_for_party_1": {{
        "party": "Prosecution",
        "position": "Petitioner",
        "strength": <0–1>,
        "reasoning": "<explanation>"
      }},
      "strength_for_party_2": {{
        "party": "Defense",
        "position": "Respondent",
        "strength": <0–1>,
        "reasoning": "<explanation>"
      }},
      "causal_link": [
        {{
          "linked_to": "<id>",
          "reasoning": "<relation>",
          "position": "before/after"
        }}
      ],
      "bayes": {{
        "hypothesis": "<Guilty/NotGuilty>",
        "independent": <true/false>,
        "affects": ["<id(s)>"],
        "effect_type": "<garbling|repetition|common_cause>"
      }}
    }}
  ]
}}
""".strip()


# ------------------------------
# Evidence Simplification prompting
# ------------------------------

EVIDENCE_SIMPLIFICATION_PROMPT_TEMPLATE = """
You are tasked with simplifying a set of legal evidence by selecting about {target_count} items (≈{target_ratio:.1%} of the total {original_count} items). The goal is to keep only the most important items that capture the key arguments while preserving the logical structure and causal relationships.

Select evidence that preserves the core narrative of each party's case, maintains strength diversity (include strong items for both sides, with strength >0.7 prioritized), and covers all major themes. Prefer central evidence that other items link to causally, and remove redundant or overlapping items. Ensure causal chains remain intact.

Here is the original evidence list to select from:

{evidence_list}

Return ONLY a JSON array with the selected items, copied exactly as they appear in the original evidence list above. Do not alter field names, values, or structure. In any causal_link, keep only references to items that remain in your selection; remove links to dropped items. Do not include extra text or formatting outside the JSON.

Return exactly this format (copy the exact structure from the evidence list above):
[
  // Copy selected evidence items exactly as they appear in the evidence list above, preserving all field names and structure
]
""".strip()


