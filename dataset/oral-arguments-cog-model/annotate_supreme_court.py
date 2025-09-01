#!/usr/bin/env python3
"""
Extract structured evidence from SCOTUS oral-argument transcripts + case briefs
by calling the Gemini API.

What it does
------------
* Processes structured Supreme Court cases from ready directory
* Sorts cases by recency (newest term first) using the YYYY prefix of the case brief filename
* Skips any case whose brief is missing facts_of_the_case, question, or conclusion
* Builds a prompt grounded in Pennington & Hastie (1988) and feeds it the (facts, question, conclusion, transcript)
* Parses the model output as JSON and writes it to <out_dir>/<filename>.evidence.json

Usage
-----
  # First, process source data into structured format:
  python download_supreme_court.py --base-dir /path/to/oral-args-data-processing --ready-dir ready/supreme_court_cases
  
  # Then annotate:
  export GEMINI_API_KEY="<your key>"   # or GOOGLE_API_KEY
  pip install google-generativeai rich

  python annotate_supreme_court.py \
    --ready-dir ready/supreme_court_cases \
    --out-dir outputs/evidence_graphs \
    --model gemini-2.5-pro \
    --limit 50

Notes
-----
* Output is idempotent: existing .evidence.json files are skipped unless --overwrite is passed
* Use download_supreme_court.py to prepare structured data before annotation
* Structured data provides better performance and consistency
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from client import _configure_genai
from process_supreme_court_structured import process_structured_supreme_court_case

from caching import _load_cache, _save_cache
from file_utils import iter_structured_supreme_court_cases

try:
    from rich import print
    from rich.progress import Progress, SpinnerColumn, TextColumn
except Exception:  # pragma: no cover
    # Fallback: basic prints if rich isn't installed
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




def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Traverse SCOTUS case briefs and transcripts, query Gemini, and save structured evidence.")
    ap.add_argument("--ready-dir", type=Path, default=Path("ready/supreme_court_cases"),
                   help="Directory containing structured cases ready for annotation")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/evidence_graphs"))
    ap.add_argument("--model", default="gemini-2.5-pro", help="Gemini model name (e.g., gemini-2.5-pro, gemini-2.5-flash)")
    ap.add_argument("--limit", type=int, default=0, help="Max number of cases to process (0 = no limit)")
    ap.add_argument("--overwrite", action="store_true", help="Recompute even if output exists")
    ap.add_argument("--cache-file", type=Path, default=Path("cache/gemini_cache.json"), help="Path to cache file for API responses")
    ap.add_argument("--no-cache", action="store_true", help="Disable caching")
    ap.add_argument("--progress-log", type=Path, default=Path("cache/processing_progress.jsonl"), help="Path to JSONL file for logging progress")

    args = ap.parse_args(argv)

    # Verify ready directory exists
    out_dir = args.out_dir
    if not args.ready_dir.exists():
        print(f"[red]Ready directory not found:[/] {args.ready_dir}")
        print(f"[blue]Please run: python download_supreme_court.py --ready-dir {args.ready_dir}[/]")
        return 2

    model = _configure_genai(args.model)
    
    # Setup caching
    cache = None
    cache_path = None
    if not args.no_cache:
        cache_path = args.cache_file
        cache = _load_cache(cache_path)
        print(f"[blue]Cache loaded with {len(cache)} entries from {cache_path}[/]")
    
    # Setup progress logging
    jsonl_path = args.progress_log
    print(f"[blue]Progress will be logged to {jsonl_path}[/]")
    
    cases = list(iter_structured_supreme_court_cases(args.ready_dir))
    if args.limit:
        cases = cases[: args.limit]

    processed = 0
    ok = 0
    try:
        with Progress(SpinnerColumn(), TextColumn("[bold]{task.description}")) as progress:
            task = progress.add_task("Starting...", total=None)
            for case in cases:
                processed += 1
                label = f"{case.slug} ({case.year})"
                progress.update(task, description=f"Processing {label}…")
                slug, success = process_structured_supreme_court_case(
                    case=case,
                    model=model,
                    out_dir=out_dir,
                    overwrite=args.overwrite,
                    cache=cache,
                    jsonl_path=jsonl_path,
                )
                ok += int(success)
                
                # Save cache periodically (every 5 cases)
                if cache is not None and cache_path and processed % 5 == 0:
                    _save_cache(cache_path, cache)
                    print(f"[blue]Periodic cache save: {len(cache)} entries saved to {cache_path}[/]")
    finally:
        # Always save cache on exit
        if cache is not None and cache_path:
            _save_cache(cache_path, cache)
            print(f"[green]Cache saved with {len(cache)} entries to {cache_path}[/]")

    print(f"\n[bold green]Done[/]. Processed: {processed}, succeeded: {ok}, failed/skipped: {processed - ok}")
    print(f"Outputs written to: {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
