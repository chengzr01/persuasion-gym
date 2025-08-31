#!/usr/bin/env python3
"""
Extract structured evidence from SCOTUS oral-argument transcripts + case briefs
by calling the Gemini API.

What it does
------------
* Walks a repo layout like:
    case_briefs/
      1991.112_orig.json
      1991.118_orig.json
      ...
    cleaned_transcripts/restructured_overlaps_removed/
      1991.112_orig-transcript.json
      1991.118_orig-transcript.json
      ...
* Sorts cases by recency (newest term first) using the YYYY prefix of the
  case brief filename.
* Skips any case whose brief is missing facts_of_the_case, question, or
  conclusion.
* Builds a prompt grounded in Pennington & Hastie (1988) and feeds it the
  (facts, question, conclusion, transcript) for the case.
* Parses the model output as JSON and writes it to
  <out_dir>/<filename>.evidence.json

Usage
-----
  export GEMINI_API_KEY="<your key>"   # or GOOGLE_API_KEY
  pip install google-generativeai rich

    python annotate-supreme-court.py \
    --base-dir /path/to/oral-args-data-processing \
    --briefs-dir case_briefs \
    --transcripts-dir cleaned_transcripts/restructured_overlaps_removed \
    --out-dir outputs/evidence_graphs \
    --model gemini-2.5-pro \
    --limit 50

Notes
-----
* Output is idempotent: existing .evidence.json files are skipped unless
  --overwrite is passed.
* If your repo uses slightly different filenames, see _guess_transcript_path().
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from caching import _load_cache, _save_cache
from gemini_client import _configure_genai
from processing import iter_case_briefs, process_case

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
    ap.add_argument("--base-dir", type=Path, default=Path("../oral-args-data-processing/"), help="Repo root containing case_briefs/ and cleaned_transcripts/")
    ap.add_argument("--briefs-dir", type=Path, default=Path("case_briefs"))
    ap.add_argument("--transcripts-dir", type=Path, default=Path("cleaned_transcripts/restructured_overlaps_removed"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/evidence_graphs"))
    ap.add_argument("--model", default="gemini-2.5-pro", help="Gemini model name (e.g., gemini-2.5-pro, gemini-2.5-flash)")
    ap.add_argument("--limit", type=int, default=0, help="Max number of cases to process (0 = no limit)")
    ap.add_argument("--overwrite", action="store_true", help="Recompute even if output exists")
    ap.add_argument("--cache-file", type=Path, default=Path("gemini_cache.json"), help="Path to cache file for API responses")
    ap.add_argument("--no-cache", action="store_true", help="Disable caching")
    ap.add_argument("--progress-log", type=Path, default=Path("processing_progress.jsonl"), help="Path to JSONL file for logging progress")

    args = ap.parse_args(argv)

    briefs_dir = args.base_dir / args.briefs_dir
    transcripts_dir = args.base_dir / args.transcripts_dir
    out_dir = args.out_dir

    if not briefs_dir.exists():
        print(f"[red]Briefs directory not found:[/] {briefs_dir}")
        return 2
    if not transcripts_dir.exists():
        print(f"[red]Transcripts directory not found:[/] {transcripts_dir}")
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
    
    briefs = list(iter_case_briefs(briefs_dir))
    if args.limit:
        briefs = briefs[: args.limit]

    processed = 0
    ok = 0
    try:
        with Progress(SpinnerColumn(), TextColumn("[bold]{task.description}")) as progress:
            task = progress.add_task("Starting...", total=None)
            for brief in briefs:
                processed += 1
                label = f"{brief.slug} ({brief.year})"
                progress.update(task, description=f"Processing {label}…")
                slug, success = process_case(
                    brief=brief,
                    transcripts_dir=transcripts_dir,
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
