#!/usr/bin/env python3
"""
Extract structured evidence from Parliament Question-Answer pairs using the Gemini API.

This script processes structured Parliament Q&A pairs and extracts key evidence
and arguments from parliamentary debates.

Usage:
  export GEMINI_API_KEY="<your key>"
  python annotate_parliament.py \
    --ready-dir ready \
    --processed-dir processed \
    --model gemini-2.0-flash-exp \
    --limit 100
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

from client import _configure_genai, call_gemini, _extract_json_from_response
from prompts import build_parliament_prompt
from caching import _load_cache, _save_cache, _load_progress_log, _log_progress

try:
    from rich import print
    from rich.progress import Progress, SpinnerColumn, TextColumn
except Exception:
    def print(*args, **kwargs):
        __builtins__["print"](*args, **kwargs)

    class Progress:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def add_task(self, *a, **k):
            return None

        def update(self, *a, **k):
            pass


def load_qa_pairs(file_path: Path) -> List[Dict]:
    """Load question-answer pairs from JSON file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def process_parliament_qa_pair(
    qa_pair: Dict,
    model,
    cache: Optional[Dict] = None
) -> Dict:
    """Process a single Parliament Q&A pair to extract evidence."""
    
    prompt = build_parliament_prompt(qa_pair)
    
    try:
        response_text = call_gemini(model, prompt, temperature=0.3, cache=cache)
        evidence_data = _extract_json_from_response(response_text)
        
        return {
            'pair_id': qa_pair.get('pair_id'),
            'conversation_id': qa_pair.get('conversation_id'),
            'timestamp': qa_pair['question']['timestamp'],
            'question_speaker': qa_pair['question']['speaker']['name'],
            'answer_speaker': qa_pair['answer']['speaker']['name'],
            'exchange_summary': evidence_data.get('exchange_summary', ''),
            'question_analysis': evidence_data.get('question_analysis', {}),
            'answer_analysis': evidence_data.get('answer_analysis', {}),
            'evidence': evidence_data.get('evidence', []),
            'statistics': {
                'question_length': len(qa_pair['question']['text']),
                'answer_length': len(qa_pair['answer']['text']),
                'evidence_count': len(evidence_data.get('evidence', []))
            },
            'metadata': {
                'model_used': getattr(model, 'model_name', str(model)),
                'prompt_length': len(prompt)
            }
        }
        
    except Exception as e:
        print(f"[red]Error processing Q&A pair {qa_pair.get('pair_id', 'unknown')}: {e}[/]")
        return {
            'pair_id': qa_pair.get('pair_id'),
            'conversation_id': qa_pair.get('conversation_id'),
            'error': str(e)
        }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Extract evidence from Parliament Q&A pairs using Gemini API")
    ap.add_argument("--ready-dir", type=Path, default=Path("ready"),
                   help="Directory containing processed Q&A pairs")
    ap.add_argument("--processed-dir", type=Path, default=Path("processed"))
    ap.add_argument("--model", default="gemini-2.0-flash-exp",
                   help="Gemini model name")
    ap.add_argument("--limit", type=int, default=0,
                   help="Max number of Q&A pairs to process (0 = no limit)")
    ap.add_argument("--overwrite", action="store_true",
                   help="Recompute even if output exists")
    ap.add_argument("--cache-file", type=Path, default=Path("cache/parliament_gemini_cache.json"),
                   help="Path to cache file for API responses")
    ap.add_argument("--no-cache", action="store_true",
                   help="Disable caching")
    ap.add_argument("--progress-log", type=Path, default=Path("cache/parliament_progress.jsonl"),
                   help="Path to JSONL file for logging progress")

    args = ap.parse_args(argv)

    input_file = args.ready_dir / "aggregated.json"
    if not input_file.exists():
        print(f"[red]Input file not found:[/] {input_file}")
        print(f"[blue]Please run: python process.py --output-dir {args.ready_dir}[/]")
        return 2

    model = _configure_genai(args.model)
    
    cache = None
    cache_path = None
    if not args.no_cache:
        cache_path = args.cache_file
        cache = _load_cache(cache_path)
        print(f"[green]Loaded cache with {len(cache)} entries from {cache_path}[/]")
    
    completed = set()
    if not args.overwrite:
        completed = _load_progress_log(args.progress_log)
        if completed:
            print(f"[green]Found {len(completed)} previously completed Q&A pairs[/]")
    
    print(f"Loading Q&A pairs from {input_file}...")
    qa_pairs = load_qa_pairs(input_file)
    
    to_process = []
    for qa_pair in qa_pairs[:args.limit if args.limit > 0 else None]:
        pair_id = qa_pair.get('pair_id')
        if not args.overwrite and pair_id in completed:
            continue
        to_process.append(qa_pair)
    
    if not to_process:
        print("[green]All Q&A pairs already processed![/]")
        return 0
    
    print(f"Processing {len(to_process)} Q&A pairs...")
    
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    output_file = args.processed_dir / "parliament_evidence.json"
    
    results = []
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
    ) as progress:
        task = progress.add_task(f"Processing {len(to_process)} Q&A pairs...", total=len(to_process))
        
        for i, qa_pair in enumerate(to_process):
            pair_id = qa_pair.get('pair_id', i)
            progress.update(task, description=f"Processing Q&A pair {i+1}/{len(to_process)}: {pair_id}")
            
            result = process_parliament_qa_pair(
                qa_pair,
                model,
                cache
            )
            
            results.append(result)
            
            _log_progress(
                args.progress_log,
                pair_id,
                'completed' if 'error' not in result else 'failed',
                evidence_count=len(result.get('evidence', []))
            )
            
            progress.advance(task)
    
    print(f"Saving results to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    if cache_path:
        _save_cache(cache, cache_path)
        print(f"[green]Saved cache with {len(cache)} entries to {cache_path}[/]")
    
    successful = sum(1 for r in results if 'error' not in r)
    failed = len(results) - successful
    
    print(f"[green]Processing complete![/]")
    print(f"Successfully processed: {successful} Q&A pairs")
    if failed > 0:
        print(f"Failed: {failed} Q&A pairs")
    print(f"Output saved to: {output_file}")
    
    return 0


if __name__ == "__main__":
    exit(main())