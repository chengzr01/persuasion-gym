#!/usr/bin/env python3
"""
Extract structured evidence from FOMC meeting transcripts using the Gemini API.

This script processes structured FOMC conversations and extracts key evidence
for monetary policy decision-making.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

from client import _configure_genai, call_gemini, _extract_json_from_response
from prompts import build_fomc_prompt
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


def load_conversations(file_path: Path) -> Dict[str, Dict]:
    """Load conversation dictionary from JSON file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def process_fomc_conversation(
    conversation_id: str,
    conversation: Dict,
    model,
    granularity: str = "meeting",
    cache: Optional[Dict] = None
) -> Dict:
    """Process a single FOMC conversation to extract evidence."""
    
    prompt = build_fomc_prompt(conversation, granularity)
    
    try:
        response_text = call_gemini(model, prompt, temperature=0.3, cache=cache)
        evidence_data = _extract_json_from_response(response_text)
        
        return {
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
            'meeting_summary': evidence_data.get('meeting_summary', ''),
            'evidence': evidence_data.get('evidence', []),
            'metadata': {
                'model_used': getattr(model, 'model_name', str(model)),
                'granularity': granularity,
                'prompt_length': len(prompt)
            }
        }
        
    except Exception as e:
        print(f"[red]Error processing conversation {conversation_id}: {e}[/]")
        return {
            'conversation_id': conversation_id,
            'date': conversation['date'],
            'error': str(e)
        }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Extract evidence from FOMC meeting transcripts using Gemini API")
    ap.add_argument("--ready-dir", type=Path, 
                   help="Directory containing processed conversations")
    ap.add_argument("--processed-dir", type=Path)
    ap.add_argument("--model", default="gemini-2.0-flash-exp",
                   help="Gemini model name")
    ap.add_argument("--granularity", default="meeting",
                   choices=["meeting", "speaker", "segment"],
                   help="Granularity of analysis")
    ap.add_argument("--limit", type=int, default=0,
                   help="Max number of conversations to process (0 = no limit)")
    ap.add_argument("--overwrite", action="store_true",
                   help="Recompute even if output exists")
    ap.add_argument("--cache-file", type=Path, default=Path("cache/fomc_gemini_cache.json"),
                   help="Path to cache file for API responses")
    ap.add_argument("--no-cache", action="store_true",
                   help="Disable caching")
    ap.add_argument("--progress-log", type=Path, default=Path("cache/fomc_progress.jsonl"),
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
            print(f"[green]Found {len(completed)} previously completed conversations[/]")
    
    print(f"Loading conversations from {input_file}...")
    conversations = load_conversations(input_file)
    
    to_process = []
    for conv_id in sorted(conversations.keys())[:args.limit if args.limit > 0 else None]:
        if not args.overwrite and conv_id in completed:
            continue
        to_process.append(conv_id)
    
    if not to_process:
        print("[green]All conversations already processed![/]")
        return 0
    
    print(f"Processing {len(to_process)} conversations with {args.granularity} granularity...")
    
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    output_file = args.processed_dir / f"fomc_evidence_{args.granularity}.json"
    
    results = {}
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
    ) as progress:
        task = progress.add_task(f"Processing {len(to_process)} conversations...", total=len(to_process))
        
        for i, conv_id in enumerate(to_process):
            progress.update(task, description=f"Processing conversation {i+1}/{len(to_process)}: {conv_id}")
            
            result = process_fomc_conversation(
                conv_id,
                conversations[conv_id],
                model,
                args.granularity,
                cache
            )
            
            results[conv_id] = result
            
            _log_progress(
                args.progress_log,
                conv_id,
                'completed' if 'error' not in result else 'failed',
                granularity=args.granularity,
                evidence_count=len(result.get('evidence', []))
            )
            
            progress.advance(task)
    
    print(f"Saving results to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    if cache_path:
        _save_cache(cache, cache_path)
        print(f"[green]Saved cache with {len(cache)} entries to {cache_path}[/]")
    
    successful = sum(1 for r in results.values() if 'error' not in r)
    failed = len(results) - successful
    
    print(f"[green]Processing complete![/]")
    print(f"Successfully processed: {successful} conversations")
    if failed > 0:
        print(f"Failed: {failed} conversations")
    print(f"Output saved to: {output_file}")
    
    return 0


if __name__ == "__main__":
    exit(main())