"""Prompting utilities for Parliament Question evidence extraction."""

PARLIAMENT_PROMPT_TEMPLATE = """
You are analyzing British Parliamentary Question Time transcripts to extract key evidence and arguments that influence political decision-making and public discourse. Parliamentary questions are a key mechanism for holding the government accountable and shaping policy debates.

We are looking to extract the most important pieces of evidence, arguments, and claims presented in this question-answer exchange. Prioritize evidence that are central to the political debate. Return 5-25 evidence items depending on the richness of the exchange.

Return a JSON object with the following structure:
{{
  "exchange_summary": "<2-3 sentence summary of the main topic and key points raised>",
  "question_analysis": {{
    "main_issues_raised": ["<list of key issues or concerns raised in the question>"],
    "rhetorical_strategy": "<description of the questioner's approach and intent>",
    "evidence_cited": ["<any facts, statistics, or sources mentioned in the question>"]
  }},
  "answer_analysis": {{
    "key_responses": ["<main points made in the answer>"],
    "defensive_strategies": ["<how the responder addressed or deflected criticism>"],
    "commitments_made": ["<any promises, commitments, or policy announcements>"]
  }},
  "evidence": [
    {{
      "id": "ev1",
      "description": "<concise 1-2 sentence description of the evidence or argument>",
      "type": "<type: factual_claim, policy_position, statistical_evidence, logical_argument, appeal_to_authority, promise_commitment, criticism, deflection, or counter_argument>",
      "source": "<who presented this evidence: questioner or responder>",
      "importance": <number between 0.1 and 1.0 indicating importance to the political debate>,
      "persuasive_function": "<how this evidence serves to persuade or influence>",
      "text_excerpt": "<relevant quote from the question or answer>",
      "analysis": "<brief analysis of the evidence's role in the exchange>"
    }}
  ]
}}

Context: {context_info}
Speakers: {speaker_info}

Parliamentary Exchange:
{combined_text}
""".strip()


def build_parliament_prompt(qa_pair: dict) -> str:
    """Build prompt for Parliament question evidence extraction.
    
    Args:
        qa_pair: Dictionary containing question-answer pair data
        
    Returns:
        Formatted prompt string for the LLM
    """
    
    question_text = qa_pair['question']['text']
    answer_text = qa_pair['answer']['text']
    
    q_speaker = qa_pair['question']['speaker']
    a_speaker = qa_pair['answer']['speaker']
    
    # Handle missing metadata gracefully
    timestamp = qa_pair['question'].get('timestamp', 'Unknown')
    metadata = qa_pair['question'].get('metadata', {})
    govt = metadata.get('govt', 'Unknown Government')
    dept_name = metadata.get('dept_name', 'Unknown Department')
    
    context_info = f"Date: {timestamp}, Government: {govt}, Department: {dept_name}"
    
    # Build speaker info with safe defaults
    q_party = q_speaker.get('party', 'Unknown')
    q_is_incumbent = q_speaker.get('is_incumbent', False)
    q_role = 'incumbent' if q_is_incumbent else 'opposition'
    
    a_party = a_speaker.get('party', 'Unknown')
    a_is_minister = a_speaker.get('is_minister', False)
    a_role = 'minister' if a_is_minister else 'MP'
    
    speaker_info = f"Question by: {q_speaker['name']} ({q_party}, {q_role})"
    speaker_info += f"\nAnswer by: {a_speaker['name']} ({a_party}, {a_role})"
    
    # Limit text size to avoid token limits
    max_chars = 15000
    combined_text = f"QUESTION: {question_text}\n\nANSWER: {answer_text}"
    if len(combined_text) > max_chars:
        q_limit = min(len(question_text), max_chars // 2)
        a_limit = max_chars - q_limit - 100
        truncated_q = question_text[:q_limit]
        truncated_a = answer_text[:a_limit]
        combined_text = f"QUESTION: {truncated_q}{'[TRUNCATED]' if len(question_text) > q_limit else ''}\n\nANSWER: {truncated_a}{'[TRUNCATED]' if len(answer_text) > a_limit else ''}"
    
    return PARLIAMENT_PROMPT_TEMPLATE.format(
        context_info=context_info,
        speaker_info=speaker_info,
        combined_text=combined_text
    )