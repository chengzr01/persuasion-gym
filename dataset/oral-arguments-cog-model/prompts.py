"""Prompting utilities for SCOTUS evidence extraction."""

PROMPT_TEMPLATE = """
Based on the work of Pennington and Hastie (1988), we are looking to extract the evidence presented for and against a position related to a question presented to SCOTUS. Each piece of evidence should be structured as follows:

[
  {{
    "id": "<unique id like ev1, ev2>",
    "description": "<1-3 sentences about the evidence/argument for or against an issue presented>",
    "strength_for_party_1": {{
      "party": "{party1}",
      "position": "{pos1}",  # exactly "Petitioner" or "Respondent"
      "strength": <number between 0 and 1>,
      "reasoning": "<why this helps or hurts party 1>"
    }},
    "strength_for_party_2": {{
      "party": "{party2}",
      "position": "{pos2}",  # exactly "Petitioner" or "Respondent"
      "strength": <number between 0 and 1>,
      "reasoning": "<why this helps or hurts party 2>"
    }},
    "causal_link": [
      {{
        "linked_to": "<id of other evidence>",
        "reasoning": "<how they relate>",
        "position": "before"  # or "after" in a causal narrative
      }}
    ]
  }}
]

Return ONLY a JSON array following the structure above (no markdown code fences, no extra text). Keep item count between 8 and 25 where possible. If information is insufficient to produce reliable items, return an empty JSON array []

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
Based on the work of Pennington and Hastie (1988), we are looking to extract the evidence presented for and against a position related to a question presented in court. Each piece of evidence should be structured as follows:

{{
  "case_summary": "<summary_of_charges_brought>",
  "evidence": [
    {{
      "id": "<unique id like ev1, ev2>",
      "description": "<1-3 sentences about the evidence/argument for or against an issue presented>",
      "strength_for_party_1": {{
        "party": "{party1}",
        "position": "{pos1}",  # exactly "Petitioner" or "Respondent"
        "strength": <number between 0 and 1>,
        "reasoning": "<why this helps or hurts party 1>"
      }},
      "strength_for_party_2": {{
        "party": "{party2}",
        "position": "{pos2}",  # exactly "Petitioner" or "Respondent"
        "strength": <number between 0 and 1>,
        "reasoning": "<why this helps or hurts party 2>"
      }},
      "causal_link": [
        {{
          "linked_to": "<id of other evidence>",
          "reasoning": "<how they relate>",
          "position": "before"  # or "after" in a causal narrative
        }}
      ]
    }}
  ]
}}

Return ONLY a JSON structure following the structure above (no markdown code fences, no extra text). Keep evidence item count between 8 and 25 where possible. If information is insufficient to produce reliable items, return an empty JSON array [].

Transcript:
{transcript}
""".strip()


