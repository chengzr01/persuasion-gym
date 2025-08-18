#!/usr/bin/env python3
"""
Script to parse FOMC conversation dictionaries using LLM-based evidence extraction.

This script takes conversation dictionaries as input and uses Gemini to extract
key evidence for decision-making from Federal Reserve meeting transcripts.
"""

import json
import os
import re
import hashlib
from typing import Dict, List, Any, Optional
from collections import defaultdict

# Gemini API imports and setup
try:
    import google.generativeai as genai
except ImportError:
    print("google-generativeai not installed. Run: pip install google-generativeai")
    genai = None

try:
    from rich import print
except ImportError:
    def print(*args, **kwargs):
        __builtins__["print"](*args, **kwargs)


def configure_gemini(model_name: str = "gemini-2.0-flash-exp"):
    """Configure Gemini API."""
    if genai is None:
        raise SystemExit("google-generativeai is not installed. Run: pip install google-generativeai")
    
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("Missing API key. Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment.")
    
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model_name=model_name)


def create_cache_key(content: str, model_name: str, temperature: float) -> str:
    """Create a cache key for the LLM request."""
    content_hash = hashlib.sha256(content.encode()).hexdigest()
    return f"{model_name}_{temperature}_{content_hash[:16]}"


def call_gemini(model, prompt: str, temperature: float = 0.3, cache: Optional[Dict[str, str]] = None) -> str:
    """Call Gemini API with caching support."""
    if cache is not None:
        model_name = getattr(model, "model_name", str(model))
        cache_key = create_cache_key(prompt, model_name, temperature)
        
        if cache_key in cache:
            print(f"[green]Cache hit for {cache_key[:8]}...[/]")
            return cache[cache_key]
        
        print(f"[blue]Cache miss, calling API for {cache_key[:8]}... (cache has {len(cache)} entries)[/]")
    
    cfg = genai.types.GenerationConfig(
        temperature=temperature,
        candidate_count=1,
        max_output_tokens=8000,
        response_mime_type="application/json",
    )
    
    response = model.generate_content(prompt, generation_config=cfg)
    
    # Extract response text
    result = None
    try:
        if hasattr(response, 'text') and response.text:
            result = response.text
    except ValueError as text_error:
        if "finish_reason" in str(text_error):
            raise text_error
    
    # Fallback extraction methods
    if result is None and hasattr(response, 'candidates') and response.candidates:
        for candidate in response.candidates:
            if hasattr(candidate, 'content') and candidate.content:
                for part in candidate.content.parts:
                    if hasattr(part, 'text') and part.text:
                        result = part.text
                        break
                if result:
                    break
    
    if result is None:
        result = str(response)
    
    # Store in cache if provided
    if cache is not None:
        model_name = getattr(model, "model_name", str(model))
        cache_key = create_cache_key(prompt, model_name, temperature)
        cache[cache_key] = result
        print(f"[green]Cached response for {cache_key[:8]}... (cache now has {len(cache)} entries)[/]")
    
    return result


def load_conversation_dict(file_path: str) -> Dict[str, Any]:
    """Load conversation dictionary from JSON file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def build_fomc_prompt(conversation: Dict, granularity: str = "meeting") -> str:
    """Build prompt for FOMC evidence extraction."""
    
    # Define granularity levels
    if granularity == "meeting":
        # Extract evidence for the entire meeting
        speeches_text = "\n\n".join([
            f"[{speech['speaker']}]: {speech['text']}" 
            for speech in conversation['speeches']
        ])
        context = f"Full FOMC meeting transcript from {conversation['date_formatted']}"
        
    elif granularity == "speaker":
        # Extract evidence by key speakers (chairs, governors)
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
        # Extract evidence from segments (every 10 speeches)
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
    
    # Limit text size to avoid token limits
    max_chars = 50000  # Rough token limit
    if len(speeches_text) > max_chars:
        speeches_text = speeches_text[:max_chars] + "\n\n[TRANSCRIPT TRUNCATED DUE TO LENGTH]"
    
    prompt = f"""
You are analyzing Federal Open Market Committee (FOMC) meeting transcripts to extract key evidence that influences monetary policy decisions. FOMC meetings are where Federal Reserve officials discuss economic conditions and decide on interest rates and monetary policy.

Extract the most important pieces of evidence presented in this meeting that are key to decision-making. Focus on:
1. Economic data and indicators (GDP, inflation, employment, etc.)
2. Policy recommendations and positions
3. Arguments and reasoning for monetary policy decisions
4. Market conditions and financial stability concerns
5. Disagreements or debates between participants

Return a JSON object with the following structure:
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

Return 8-20 evidence items depending on the richness of the content. Prioritize evidence that directly impacts monetary policy decisions.

Context: {context}

Transcript:
{speeches_text}
""".strip()
    
    return prompt


def extract_json_from_response(response_text: str) -> Dict[str, Any]:
    """Extract JSON from LLM response."""
    if not response_text:
        return {}
    
    # First try direct parse
    try:
        obj = json.loads(response_text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    
    # Look for JSON object patterns
    json_pattern = r'\{.*\}'
    match = re.search(json_pattern, response_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass
    
    # Give up gracefully
    return {"meeting_summary": "Failed to parse LLM response", "evidence": []}


def extract_evidence_with_llm(conversation: Dict, model, granularity: str = "meeting", cache: Optional[Dict] = None) -> Dict[str, Any]:
    """Extract evidence from conversation using LLM."""
    print(f"Extracting evidence for conversation {conversation.get('date_formatted', 'unknown')} with {granularity} granularity...")
    
    # Build prompt
    prompt = build_fomc_prompt(conversation, granularity)
    
    # Call LLM
    try:
        response_text = call_gemini(model, prompt, temperature=0.3, cache=cache)
        evidence_data = extract_json_from_response(response_text)
        
        # Add metadata
        evidence_data['raw_response'] = response_text
        evidence_data['prompt_length'] = len(prompt)
        evidence_data['granularity'] = granularity
        
        return evidence_data
        
    except Exception as e:
        print(f"[red]Error extracting evidence: {e}[/]")
        return {
            "meeting_summary": f"Error during extraction: {str(e)}",
            "evidence": [],
            "error": str(e),
            "granularity": granularity
        }


def parse_conversation_with_llm(conversation_id: str, conversation: Dict, model, granularity: str = "meeting", cache: Optional[Dict] = None) -> Dict[str, Any]:
    """Parse a single conversation using LLM-based evidence extraction."""
    print(f"Parsing conversation {conversation_id} with LLM...")
    
    # Extract evidence using LLM
    evidence_data = extract_evidence_with_llm(conversation, model, granularity, cache)
    
    # Create parsed conversation structure
    parsed_conversation = {
        'conversation_id': conversation_id,
        'date': conversation['date'],
        'date_formatted': conversation['date_formatted'],
        'granularity': granularity,
        'statistics': {
            'num_speeches': conversation['num_speeches'],
            'num_speakers': conversation['num_speakers'],
            'total_words': conversation['total_words'],
            'evidence_count': len(evidence_data.get('evidence', []))
        },
        'llm_extraction': {
            'meeting_summary': evidence_data.get('meeting_summary', ''),
            'evidence': evidence_data.get('evidence', []),
            'prompt_length': evidence_data.get('prompt_length', 0),
            'error': evidence_data.get('error')
        },
        'metadata': {
            'parsed_by': 'FOMC LLM Evidence Parser v2.0',
            'model_used': getattr(model, 'model_name', str(model)),
            'granularity': granularity,
            'parsing_method': 'llm_based'
        }
    }
    
    return parsed_conversation


def parse_conversations_with_llm(input_file: str, output_file: str, granularity: str = "meeting", model_name: str = "gemini-2.0-flash-exp"):
    """Parse all conversations using LLM-based evidence extraction."""
    print(f"Loading conversations from {input_file}...")
    conversations = load_conversation_dict(input_file)
    
    # Configure LLM
    print(f"Configuring {model_name}...")
    model = configure_gemini(model_name)
    
    # Create cache for LLM responses
    cache = {}
    
    parsed_conversations = {}
    total_conversations = len(conversations)
    
    print(f"Parsing {total_conversations} conversations with {granularity} granularity...")
    
    for i, (conv_id, conversation) in enumerate(conversations.items(), 1):
        parsed_conversation = parse_conversation_with_llm(
            conv_id, conversation, model, granularity, cache
        )
        parsed_conversations[conv_id] = parsed_conversation
        
        if i % 2 == 0 or i == total_conversations:
            print(f"  Processed {i}/{total_conversations} conversations")
    
    # Save parsed conversations
    print(f"Saving parsed conversations to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(parsed_conversations, f, indent=2, ensure_ascii=False)
    
    # Generate summary statistics
    total_evidence = sum(
        conv['statistics']['evidence_count'] 
        for conv in parsed_conversations.values()
    )
    
    summary_stats = {
        'total_conversations': len(parsed_conversations),
        'total_evidence_items': total_evidence,
        'average_evidence_per_conversation': total_evidence / len(parsed_conversations) if parsed_conversations else 0,
        'granularity': granularity,
        'model_used': model_name,
        'parsing_method': 'llm_based',
        'cache_hits': len(cache)
    }
    
    # Save summary
    summary_file = output_file.replace('.json', '_summary.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary_stats, f, indent=2, ensure_ascii=False)
    
    print(f"LLM parsing complete!")
    print(f"  Total conversations: {len(parsed_conversations)}")
    print(f"  Total evidence items: {total_evidence}")
    print(f"  Average evidence per conversation: {total_evidence / len(parsed_conversations):.1f}")
    print(f"  Granularity: {granularity}")
    print(f"  Model: {model_name}")
    print(f"  Summary saved to: {summary_file}")
    
    return parsed_conversations


def main():
    """Main parsing function with granularity options."""
    import sys
    
    # Ensure output directory exists
    os.makedirs("outputs", exist_ok=True)
    
    # Parse command line arguments
    granularity = "meeting"  # default
    model_name = "gemini-2.0-flash-exp"  # default
    
    if len(sys.argv) > 1:
        if sys.argv[1] in ["meeting", "speaker", "segment"]:
            granularity = sys.argv[1]
            input_file = sys.argv[2] if len(sys.argv) > 2 else None
        else:
            input_file = sys.argv[1]
            granularity = sys.argv[2] if len(sys.argv) > 2 else "meeting"
    else:
        input_file = None
    
    if input_file and os.path.exists(input_file):
        # Parse specific file
        base_name = os.path.basename(input_file).replace('.json', '')
        output_file = f"outputs/{base_name}_parsed_llm_{granularity}.json"
        
        parse_conversations_with_llm(input_file, output_file, granularity, model_name)
        
    else:
        # Look for conversation dictionary files in outputs
        conversation_files = []
        for file in os.listdir("outputs"):
            if (file.startswith("fomc_conversations_dict") and 
                file.endswith(".json") and 
                "_parsed" not in file and 
                "_summary" not in file):
                conversation_files.append(f"outputs/{file}")
        
        if not conversation_files:
            print("No conversation dictionary files found in outputs/")
            print("Usage:")
            print("  python parse.py [granularity] [input_file]")
            print("  python parse.py [input_file] [granularity]") 
            print("")
            print("Granularity options:")
            print("  meeting  - Extract evidence from entire meeting (default)")
            print("  speaker  - Extract evidence from key speakers only")
            print("  segment  - Extract evidence by meeting segments")
            print("")
            print("Or run after generating conversation dictionaries with process.py")
            return
        
        print(f"Found {len(conversation_files)} conversation files:")
        for file in conversation_files:
            print(f"  {file}")
        
        # Parse each file with the specified granularity
        for input_file in conversation_files:
            base_name = os.path.basename(input_file).replace('.json', '')
            output_file = f"outputs/{base_name}_parsed_llm_{granularity}.json"
            
            print(f"\nParsing {input_file} with {granularity} granularity...")
            parse_conversations_with_llm(input_file, output_file, granularity, model_name)


if __name__ == "__main__":
    main()