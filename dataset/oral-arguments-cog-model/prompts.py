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


# ------------------------------
# Evidence Simplification prompting
# ------------------------------

EVIDENCE_SIMPLIFICATION_PROMPT_TEMPLATE = """
You are tasked with simplifying a set of legal evidence by selecting only the most important items that capture the key arguments while maintaining the logical structure and causal relationships.

Given a full set of evidence items from a legal case, select approximately {target_count} of the most important items (around {target_ratio:.1%} of the total) that:

1. **Preserve the core narrative** - Keep evidence that forms the backbone of each party's argument
2. **Maintain strength diversity** - Include both strong pro and strong contra evidence 
3. **Preserve causal chains** - Prioritize evidence with important causal relationships
4. **Cover key themes** - Ensure major topics/arguments are represented

Selection Criteria (in order of priority):
- **High strength values** (>0.7) for either party are most important
- **Central evidence** that other items link to causally  
- **Diverse perspectives** - don't eliminate all evidence favoring one side
- **Unique information** that isn't redundant with other selected items

Original Evidence ({original_count} items):
{evidence_list}

CRITICAL: Return ONLY a JSON array containing the selected evidence items. You MUST preserve the EXACT structure and field names from the original evidence. Do NOT change any field names or structure. Only copy the selected items exactly as they appear above.

For causal_link arrays, update them to only reference evidence IDs that are included in your selection. If a causal link references evidence not in your selection, remove that link.

Return exactly this format (copy the exact structure from above):
[
  // Copy selected evidence items exactly as they appear above, preserving all field names and structure
]
""".strip()


