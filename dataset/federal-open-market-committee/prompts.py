"""Prompting utilities for FOMC evidence extraction."""

FOMC_PROMPT_TEMPLATE = """
You are analyzing Federal Open Market Committee (FOMC) meeting transcripts to extract key evidence that influences monetary policy decisions. FOMC meetings are where Federal Reserve officials discuss economic conditions and decide on interest rates and monetary policy.

We are looking to extract the most important pieces of evidence presented in this meeting that are key to decision-making. Prioritize evidence that directly impacts monetary policy decisions. Return 5-25 evidence items depending on the richness of the content.Return a JSON object with the following structure:

{{
  "meeting_summary": "<2-3 sentence summary of the main topics and decisions discussed>",
  "evidence": [
    {{
      "id": "ev1",
      "description": "<concise 1-2 sentence description of the evidence>",
      "type": "<type: economic_data, policy_position, argument, market_condition, or disagreement>",
      "speaker": "<speaker who presented this evidence>",
      "importance": <number between 0.1 and 1.0 indicating importance to decision-making>,
      "reasoning": "<why this evidence is important for monetary policy decisions>",
      "text_excerpt": "<relevant quote or excerpt from the transcript>"
    }}
  ]
}}

Context: {context}

Transcript:
{speeches_text}
""".strip()


def build_fomc_prompt(conversation: dict, granularity: str = "meeting") -> str:
    """Build prompt for FOMC evidence extraction.
    
    Args:
        conversation: Dictionary containing conversation data with speeches
        granularity: Level of analysis - "meeting", "speaker", or "segment"
        
    Returns:
        Formatted prompt string for the LLM
    """
    
    if granularity == "meeting":
        speeches_text = "\n\n".join([
            f"[{speech['speaker']}]: {speech['text']}" 
            for speech in conversation['speeches']
        ])
        context = f"Full FOMC meeting transcript from {conversation['date_formatted']}"
        
    elif granularity == "speaker":
        key_speeches = [
            speech for speech in conversation['speeches']
            if speech.get('is_chair', False) or speech.get('is_vice_chair', False) or 'GOVERNOR' in speech.get('speaker', '')
        ]
        speeches_text = "\n\n".join([
            f"[{speech['speaker']}]: {speech['text']}" 
            for speech in key_speeches
        ])
        context = f"Key speaker statements from FOMC meeting on {conversation['date_formatted']}"
        
    elif granularity == "segment":
        segment_size = 10
        segments = []
        for i in range(0, len(conversation['speeches']), segment_size):
            segment_speeches = conversation['speeches'][i:i+segment_size]
            segment_text = "\n\n".join([
                f"[{speech['speaker']}]: {speech['text']}" 
                for speech in segment_speeches
            ])
            segments.append(f"=== Segment {i//segment_size + 1} ===\n{segment_text}")
        speeches_text = "\n\n".join(segments)
        context = f"Segmented transcript from FOMC meeting on {conversation['date_formatted']}"
    
    else:
        raise ValueError(f"Unknown granularity: {granularity}")
    
    max_chars = 50000
    if len(speeches_text) > max_chars:
        speeches_text = speeches_text[:max_chars] + "\n\n[TRANSCRIPT TRUNCATED DUE TO LENGTH]"
    
    return FOMC_PROMPT_TEMPLATE.format(
        context=context,
        speeches_text=speeches_text
    )