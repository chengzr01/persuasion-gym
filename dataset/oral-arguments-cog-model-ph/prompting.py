"""Prompting utilities for SCOTUS evidence extraction."""

from data_structures import CaseBrief, OldBaileyCase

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


def build_prompt(brief: CaseBrief, transcript_text: str) -> str:
    p1 = brief.first_party or "Party 1"
    p2 = brief.second_party or "Party 2"
    pos1 = (brief.first_party_label or "Petitioner").strip()
    pos2 = (brief.second_party_label or "Respondent").strip()

    prompt = PROMPT_TEMPLATE.format(
        party1=p1,
        party2=p2,
        pos1=pos1,
        pos2=pos2,
        title=brief.title,
        party1_label=pos1,
        party2_label=pos2,
        facts=brief.facts,
        question=brief.question,
        conclusion=brief.conclusion,
        transcript=transcript_text,
    )
    return prompt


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


def build_old_bailey_prompt(case: OldBaileyCase) -> str:
    """Build the prompt for evidence extraction from Old Bailey transcript."""
    # For Old Bailey cases, we'll use generic party names since they're not always clear
    party1 = "Prosecution"
    party2 = "Defense"
    pos1 = "Petitioner"
    pos2 = "Respondent"
    
    prompt = OLD_BAILEY_PROMPT_TEMPLATE.format(
        party1=party1,
        party2=party2,
        pos1=pos1,
        pos2=pos2,
        transcript=case.transcript_text or "",
    )
    return prompt