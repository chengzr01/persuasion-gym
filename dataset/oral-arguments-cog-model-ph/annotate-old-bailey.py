#!/usr/bin/env python3
"""
Extract structured evidence from Old Bailey trial transcripts by calling the Gemini API.

What it does
------------
* Downloads the Old Bailey zip file from https://www.dhi.ac.uk/san/data/oldbailey/oldbailey.zip
* Processes XML files starting with 18 or 19 from the zip without unzipping
* Builds a prompt grounded in Pennington & Hastie (1988) and feeds it the transcript text
* Parses the model output as JSON and writes it to <out_dir>/<filename>.evidence.json

Usage
-----
  export GEMINI_API_KEY="<your key>"   # or GOOGLE_API_KEY
  pip install google-generativeai rich requests

  python annotate-old-bailey.py \
    --out-dir outputs/old_bailey_evidence \
    --model gemini-2.5-pro \
    --limit 50

Notes
-----
* Output is idempotent: existing .evidence.json files are skipped unless
  --overwrite is passed.
* The script downloads the zip file if it doesn't exist locally.
* XML files are processed directly from the zip without extraction.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from caching import _load_cache, _save_cache
from file_utils import download_old_bailey_zip, iter_old_bailey_cases
from gemini_client import _configure_genai
from old_bailey_processing import process_old_bailey_case

try:
    from rich import print
    from rich.progress import Progress, SpinnerColumn, TextColumn
except Exception:  # pragma: no cover
    # Fallback: basic prints if rich isn't installed
    import builtins
    print = builtins.print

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
        description="Process Old Bailey trial transcripts, query Gemini, and save structured evidence.")
    ap.add_argument("--zip-path", type=Path, default=Path("oldbailey.zip"), 
                   help="Path to Old Bailey zip file (will download if doesn't exist)")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/old_bailey_evidence"), 
                   help="Output directory for evidence files")
    ap.add_argument("--model", default="gemini-2.5-pro", 
                   help="Gemini model name (e.g., gemini-2.5-pro, gemini-2.5-flash)")
    ap.add_argument("--limit", type=int, default=0, 
                   help="Max number of cases to process (0 = no limit)")
    ap.add_argument("--overwrite", action="store_true", 
                   help="Recompute even if output exists")
    ap.add_argument("--cache-file", type=Path, default=Path("old_bailey_cache.json"), 
                   help="Path to cache file for API responses")
    ap.add_argument("--no-cache", action="store_true", 
                   help="Disable caching")
    ap.add_argument("--progress-log", type=Path, default=Path("old_bailey_progress.jsonl"), 
                   help="Path to JSONL file for logging progress")

    args = ap.parse_args(argv)

    # Download zip file if needed
    if not download_old_bailey_zip(args.zip_path):
        return 1

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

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
    
    cases = list(iter_old_bailey_cases(args.zip_path))
    if args.limit:
        cases = cases[: args.limit]

    print(f"[blue]Processing {len(cases)} cases[/]")

    processed = 0
    ok = 0
    try:
        with Progress(SpinnerColumn(), TextColumn("[bold]{task.description}")) as progress:
            task = progress.add_task("Starting...", total=None)
            for case in cases:
                processed += 1
                label = f"{case.filename}"
                progress.update(task, description=f"Processing {label}…")
                filename, success = process_old_bailey_case(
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
