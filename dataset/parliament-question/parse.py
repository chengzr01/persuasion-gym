#!/usr/bin/env python3
"""
Script to parse Parliament Question conversation dictionaries using LLM-based evidence extraction.

This script takes question-answer pair dictionaries as input and uses Gemini to extract
key evidence and arguments from parliamentary question periods in the British House of Commons.
"""

import json
import os
import re
import hashlib
import argparse
from pathlib import Path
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


def load_qa_pairs(file_path: str) -> List[Dict[str, Any]]:
    """Load question-answer pairs from JSON file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def build_parliament_prompt(qa_pair: Dict, analysis_mode: str = "comprehensive") -> str:
    """Build prompt for Parliament question evidence extraction."""
    
    question_text = qa_pair['question']['text']
    answer_text = qa_pair['answer']['text']
    
    # Get context information
    q_speaker = qa_pair['question']['speaker']
    a_speaker = qa_pair['answer']['speaker']
    timestamp = qa_pair['question']['timestamp']
    govt = qa_pair['question']['metadata']['govt']
    dept_name = qa_pair['question']['metadata']['dept_name']
    
    context_info = f"Date: {timestamp}, Government: {govt}, Department: {dept_name}"
    speaker_info = f"Question by: {q_speaker['name']} ({q_speaker['party']}, {'incumbent' if q_speaker['is_incumbent'] else 'opposition'})"
    speaker_info += f"\nAnswer by: {a_speaker['name']} ({a_speaker['party']}, {'minister' if a_speaker.get('is_minister') else 'MP'})"
    
    # Limit text size to avoid token limits
    max_chars = 15000  # Conservative token limit for question-answer pairs
    combined_text = f"QUESTION: {question_text}\n\nANSWER: {answer_text}"
    if len(combined_text) > max_chars:
        # Truncate but try to keep both question and answer
        q_limit = min(len(question_text), max_chars // 2)
        a_limit = max_chars - q_limit - 100  # Leave room for labels
        truncated_q = question_text[:q_limit]
        truncated_a = answer_text[:a_limit]
        combined_text = f"QUESTION: {truncated_q}{'[TRUNCATED]' if len(question_text) > q_limit else ''}\n\nANSWER: {truncated_a}{'[TRUNCATED]' if len(answer_text) > a_limit else ''}"
    
    if analysis_mode == "comprehensive":
        focus_areas = """1. Policy arguments and positions presented
2. Evidence cited (statistics, reports, expert opinions, precedents)
3. Factual claims made by both questioner and responder
4. Logical reasoning and justifications provided
5. Counter-arguments or rebuttals offered
6. Appeals to authority, precedent, or public interest
7. Promises, commitments, or policy announcements
8. Criticisms of government action or inaction
9. Challenges to the questioner's premises or assumptions
10. References to public opinion, constituency concerns, or electoral implications"""
        
    elif analysis_mode == "policy_focused":
        focus_areas = """1. Specific policy proposals or positions
2. Government commitments and promises
3. Statistical evidence and data cited
4. Legal or procedural arguments
5. Budget and resource allocation discussions"""
        
    elif analysis_mode == "rhetorical":
        focus_areas = """1. Persuasive techniques and appeals
2. Framing of issues and problems
3. Use of emotional or value-based arguments
4. Strategic positioning and political messaging
5. Attempts to deflect or redirect questions"""
    
    else:
        raise ValueError(f"Unknown analysis mode: {analysis_mode}")
    
    prompt = f"""
You are analyzing British Parliamentary Question Time transcripts to extract key evidence and arguments that influence political decision-making and public discourse. Parliamentary questions are a key mechanism for holding the government accountable and shaping policy debates.

Extract the most important pieces of evidence, arguments, and claims presented in this question-answer exchange. Focus on:
{focus_areas}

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

Return 5-15 evidence items depending on the richness of the exchange. Prioritize evidence that demonstrates different persuasive strategies, policy positions, or factual claims that are central to the political debate.

Context: {context_info}
Speakers: {speaker_info}

Parliamentary Exchange:
{combined_text}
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
    return {
        "exchange_summary": "Failed to parse LLM response", 
        "question_analysis": {"main_issues_raised": [], "rhetorical_strategy": "", "evidence_cited": []},
        "answer_analysis": {"key_responses": [], "defensive_strategies": [], "commitments_made": []},
        "evidence": []
    }


def extract_evidence_with_llm(qa_pair: Dict, model, analysis_mode: str = "comprehensive", cache: Optional[Dict] = None) -> Dict[str, Any]:
    """Extract evidence from question-answer pair using LLM."""
    pair_id = qa_pair.get('pair_id', 'unknown')
    print(f"Extracting evidence for Q&A pair {pair_id} with {analysis_mode} analysis...")
    
    # Build prompt
    prompt = build_parliament_prompt(qa_pair, analysis_mode)
    
    # Call LLM
    try:
        response_text = call_gemini(model, prompt, temperature=0.3, cache=cache)
        evidence_data = extract_json_from_response(response_text)
        
        # Add metadata
        evidence_data['raw_response'] = response_text
        evidence_data['prompt_length'] = len(prompt)
        evidence_data['analysis_mode'] = analysis_mode
        
        return evidence_data
        
    except Exception as e:
        print(f"[red]Error extracting evidence: {e}[/]")
        return {
            "exchange_summary": f"Error during extraction: {str(e)}",
            "question_analysis": {"main_issues_raised": [], "rhetorical_strategy": "", "evidence_cited": []},
            "answer_analysis": {"key_responses": [], "defensive_strategies": [], "commitments_made": []},
            "evidence": [],
            "error": str(e),
            "analysis_mode": analysis_mode
        }


def parse_qa_pair_with_llm(qa_pair: Dict, model, analysis_mode: str = "comprehensive", cache: Optional[Dict] = None) -> Dict[str, Any]:
    """Parse a single question-answer pair using LLM-based evidence extraction."""
    pair_id = qa_pair.get('pair_id', 'unknown')
    print(f"Parsing Q&A pair {pair_id} with LLM...")
    
    # Extract evidence using LLM
    evidence_data = extract_evidence_with_llm(qa_pair, model, analysis_mode, cache)
    
    # Create parsed Q&A structure
    parsed_qa = {
        'pair_id': qa_pair.get('pair_id'),
        'conversation_id': qa_pair.get('conversation_id'),
        'timestamp': qa_pair['question']['timestamp'],
        'analysis_mode': analysis_mode,
        'original_data': {
            'question': {
                'speaker': qa_pair['question']['speaker']['name'],
                'party': qa_pair['question']['speaker']['party'],
                'text_length': len(qa_pair['question']['text'])
            },
            'answer': {
                'speaker': qa_pair['answer']['speaker']['name'],
                'party': qa_pair['answer']['speaker']['party'],
                'text_length': len(qa_pair['answer']['text'])
            },
            'metadata': qa_pair['question']['metadata']
        },
        'statistics': {
            'evidence_count': len(evidence_data.get('evidence', [])),
            'question_issues_count': len(evidence_data.get('question_analysis', {}).get('main_issues_raised', [])),
            'answer_responses_count': len(evidence_data.get('answer_analysis', {}).get('key_responses', []))
        },
        'llm_extraction': {
            'exchange_summary': evidence_data.get('exchange_summary', ''),
            'question_analysis': evidence_data.get('question_analysis', {}),
            'answer_analysis': evidence_data.get('answer_analysis', {}),
            'evidence': evidence_data.get('evidence', []),
            'prompt_length': evidence_data.get('prompt_length', 0),
            'error': evidence_data.get('error')
        },
        'metadata': {
            'parsed_by': 'Parliament LLM Evidence Parser v1.0',
            'model_used': getattr(model, 'model_name', str(model)),
            'analysis_mode': analysis_mode,
            'parsing_method': 'llm_based'
        }
    }
    
    return parsed_qa


def parse_qa_pairs_with_llm(input_file: str, output_file: str, analysis_mode: str = "comprehensive", 
                           model_name: str = "gemini-2.0-flash-exp", max_pairs: Optional[int] = None):
    """Parse question-answer pairs using LLM-based evidence extraction."""
    print(f"Loading Q&A pairs from {input_file}...")
    qa_pairs = load_qa_pairs(input_file)
    
    if max_pairs:
        qa_pairs = qa_pairs[:max_pairs]
        print(f"Limited to first {max_pairs} pairs for processing")
    
    # Configure LLM
    print(f"Configuring {model_name}...")
    model = configure_gemini(model_name)
    
    # Create cache for LLM responses
    cache = {}
    
    parsed_qa_pairs = []
    total_pairs = len(qa_pairs)
    
    print(f"Parsing {total_pairs} Q&A pairs with {analysis_mode} analysis...")
    
    for i, qa_pair in enumerate(qa_pairs, 1):
        parsed_qa = parse_qa_pair_with_llm(qa_pair, model, analysis_mode, cache)
        parsed_qa_pairs.append(parsed_qa)
        
        if i % 5 == 0 or i == total_pairs:
            print(f"  Processed {i}/{total_pairs} Q&A pairs")
    
    # Save parsed Q&A pairs
    print(f"Saving parsed Q&A pairs to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(parsed_qa_pairs, f, indent=2, ensure_ascii=False)
    
    # Generate summary statistics
    total_evidence = sum(qa['statistics']['evidence_count'] for qa in parsed_qa_pairs)
    
    # Analyze evidence types
    evidence_types = defaultdict(int)
    parties = defaultdict(int)
    departments = defaultdict(int)
    
    for qa in parsed_qa_pairs:
        for evidence in qa['llm_extraction']['evidence']:
            evidence_types[evidence.get('type', 'unknown')] += 1
        
        parties[qa['original_data']['question']['party']] += 1
        dept = qa['original_data']['metadata'].get('dept_name', 'unknown')
        if dept:
            departments[dept] += 1
    
    summary_stats = {
        'total_qa_pairs': len(parsed_qa_pairs),
        'total_evidence_items': total_evidence,
        'average_evidence_per_pair': total_evidence / len(parsed_qa_pairs) if parsed_qa_pairs else 0,
        'analysis_mode': analysis_mode,
        'model_used': model_name,
        'parsing_method': 'llm_based',
        'cache_hits': len(cache),
        'evidence_types': dict(evidence_types),
        'questioning_parties': dict(parties),
        'departments_questioned': dict(departments),
        'date_range': {
            'earliest': min(qa['timestamp'] for qa in parsed_qa_pairs) if parsed_qa_pairs else None,
            'latest': max(qa['timestamp'] for qa in parsed_qa_pairs) if parsed_qa_pairs else None
        }
    }
    
    # Save summary
    summary_file = output_file.replace('.json', '_summary.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary_stats, f, indent=2, ensure_ascii=False)
    
    print(f"LLM parsing complete!")
    print(f"  Total Q&A pairs: {len(parsed_qa_pairs)}")
    print(f"  Total evidence items: {total_evidence}")
    print(f"  Average evidence per pair: {total_evidence / len(parsed_qa_pairs):.1f}")
    print(f"  Analysis mode: {analysis_mode}")
    print(f"  Model: {model_name}")
    print(f"  Top evidence types: {dict(list(sorted(evidence_types.items(), key=lambda x: x[1], reverse=True))[:5])}")
    print(f"  Summary saved to: {summary_file}")
    
    return parsed_qa_pairs


def main():
    """Main parsing function with analysis mode options."""
    parser = argparse.ArgumentParser(description='Parse Parliament Q&A pairs with LLM evidence extraction')
    parser.add_argument('input_file', nargs='?', help='Input JSON file with Q&A pairs')
    parser.add_argument('--analysis-mode', choices=['comprehensive', 'policy_focused', 'rhetorical'], 
                        default='comprehensive', help='Analysis focus mode (default: comprehensive)')
    parser.add_argument('--model', default='gemini-2.0-flash-exp', help='Gemini model to use')
    parser.add_argument('--max-pairs', type=int, help='Maximum number of pairs to process')
    parser.add_argument('--output-dir', default='outputs', help='Output directory')
    
    args = parser.parse_args()
    
    # Ensure output directory exists
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Determine input file
    if args.input_file and os.path.exists(args.input_file):
        input_files = [args.input_file]
    else:
        # Look for Q&A pair files in outputs
        qa_files = []
        for file in output_dir.iterdir():
            if (file.name.startswith("parliament_qa_pairs_") and 
                file.name.endswith("_samples.json") and 
                "_parsed" not in file.name and 
                "_summary" not in file.name):
                qa_files.append(str(file))
        
        if not qa_files:
            print("No Q&A pair files found!")
            print("Usage:")
            print("  python parse.py [input_file] --analysis-mode [mode]")
            print("")
            print("Analysis modes:")
            print("  comprehensive  - Full analysis of all evidence types (default)")
            print("  policy_focused - Focus on policy arguments and data")
            print("  rhetorical     - Focus on persuasive techniques and framing")
            print("")
            print("Or run after generating Q&A pairs with process.py")
            return
        
        input_files = qa_files
    
    print(f"Found {len(input_files)} Q&A pair files:")
    for file in input_files:
        print(f"  {file}")
    
    # Parse each file with the specified analysis mode
    for input_file in input_files:
        base_name = Path(input_file).stem
        output_file = output_dir / f"{base_name}_parsed_llm_{args.analysis_mode}.json"
        
        print(f"\nParsing {input_file} with {args.analysis_mode} analysis...")
        parse_qa_pairs_with_llm(input_file, str(output_file), args.analysis_mode, args.model, args.max_pairs)


if __name__ == "__main__":
    main()