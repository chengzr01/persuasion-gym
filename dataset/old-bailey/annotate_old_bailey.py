#!/usr/bin/env python3
"""
Extract structured evidence from Old Bailey trial transcripts by calling the Gemini API.

What it does
------------
* Processes structured Old Bailey cases from ready directory
* Builds a prompt grounded in Pennington & Hastie (1988) and feeds it the transcript text
* Parses the model output as JSON and writes it to <out_dir>/<filename>.evidence.json

Usage
-----
  # First, download and process structured data:
  python download_old_bailey.py --ready-dir ready/old_bailey_cases
  
  # Then annotate:
  export GEMINI_API_KEY="<your key>"   # or GOOGLE_API_KEY
  pip install google-generativeai rich requests

  python annotate_old_bailey.py \
    --ready-dir ready/old_bailey_cases \
    --out-dir outputs/old_bailey_evidence \
    --model gemini-2.5-pro \
    --limit 50

Notes
-----
* Output is idempotent: existing .evidence.json files are skipped unless
  --overwrite is passed.
* Use download_old_bailey.py to prepare structured data before annotation.
* Structured data provides better performance and consistency.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Optional

from client import _configure_genai, configure_openrouter
from process_old_bailey_structured import process_structured_old_bailey_case

from caching import _load_cache, _save_cache
from file_utils import iter_structured_old_bailey_cases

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
    ap.add_argument("--ready-dir", type=Path, default=Path("ready/old_bailey_cases"),
                   help="Directory containing structured cases ready for annotation")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/old_bailey_evidence"),
                   help="Output directory for evidence files")
    ap.add_argument("--backend", choices=["gemini", "openrouter"], default="gemini",
                   help="API backend to use (gemini or openrouter)")
    ap.add_argument("--model", default="gemini-2.5-pro",
                   help="Model name; for openrouter use e.g. openai/gpt-5, anthropic/claude-sonnet-4, deepseek/deepseek-chat-v3.1")
    ap.add_argument("--limit", type=int, default=0,
                   help="Max number of cases to process in order (0 = no limit); mutually exclusive with --sample")
    ap.add_argument("--sample", type=int, default=0,
                   help="Randomly sample N cases from all available cases (0 = disabled); mutually exclusive with --limit")
    ap.add_argument("--seed", type=int, default=42,
                   help="Random seed for --sample reproducibility (default: 42)")
    ap.add_argument("--overwrite", action="store_true",
                   help="Recompute even if output exists")
    ap.add_argument("--cache-file", type=Path, default=Path("cache/old_bailey_cache.json"),
                   help="Path to cache file for API responses")
    ap.add_argument("--no-cache", action="store_true",
                   help="Disable caching")
    ap.add_argument("--progress-log", type=Path, default=Path("cache/old_bailey_progress.jsonl"),
                   help="Path to JSONL file for logging progress")

    args = ap.parse_args(argv)

    # Verify ready directory exists
    if not args.ready_dir.exists():
        print(f"[red]Ready directory not found: {args.ready_dir}[/]")
        print(f"[blue]Please run: python download_old_bailey.py --ready-dir {args.ready_dir}[/]")
        return 1

    if args.limit and args.sample:
        print("[red]Error: --limit and --sample are mutually exclusive.[/]")
        return 1

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.backend == "openrouter":
        model = configure_openrouter(args.model)
    else:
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

    cases = list(iter_structured_old_bailey_cases(args.ready_dir))
    if args.sample:
        rng = random.Random(args.seed)
        cases = rng.sample(cases, min(args.sample, len(cases)))
        print(f"[blue]Randomly sampled {len(cases)} cases (seed={args.seed})[/]")
    elif args.limit:
        cases = cases[: args.limit]

    print(f"[blue]Processing {len(cases)} structured cases from {args.ready_dir}[/]")

    processed = 0
    ok = 0
    try:
        with Progress(SpinnerColumn(), TextColumn("[bold]{task.description}")) as progress:
            task = progress.add_task("Starting...", total=None)
            for case in cases:
                processed += 1
                label = f"{case.filename}"
                progress.update(task, description=f"Processing {label}…")
                filename, success = process_structured_old_bailey_case(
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
