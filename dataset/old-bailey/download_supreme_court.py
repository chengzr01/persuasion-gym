#!/usr/bin/env python3
"""
Download and process Supreme Court oral arguments and case briefs data.

What it does
------------
* Verifies that source Supreme Court data is available in expected directories
* Processes case briefs and transcripts into structured format ready for annotation
* Saves processed cases as JSON files in ready/ directory

Expected Source Data Structure
------------------------------
The script expects the following source directory structure:
  case_briefs/
    1991.112_orig.json
    1991.118_orig.json
    ...
  cleaned_transcripts/restructured_overlaps_removed/
    1991.112_orig-transcript.json
    1991.118_orig-transcript.json
    ...

Usage
-----
  python download_supreme_court.py --base-dir /path/to/oral-args-data-processing --ready-dir ready/supreme_court_cases

Notes
-----
* Currently verifies source data exists and processes it into structured format
* You need to manually obtain the Supreme Court source data and organize it in the expected structure
* Use --force to re-process existing structured files
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from file_utils import _load_case_brief, _guess_transcript_path, _load_transcript_text
from process_supreme_court import iter_case_briefs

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


def verify_data_structure(base_dir: Path, briefs_dir: Path, transcripts_dir: Path) -> bool:
    """Verify that the expected data directories exist and contain files."""
    full_briefs_dir = base_dir / briefs_dir
    full_transcripts_dir = base_dir / transcripts_dir
    
    if not full_briefs_dir.exists():
        print(f"[red]Case briefs directory not found:[/] {full_briefs_dir}")
        print("[yellow]Please ensure you have the Supreme Court case briefs data[/]")
        return False
    
    if not full_transcripts_dir.exists():
        print(f"[red]Transcripts directory not found:[/] {full_transcripts_dir}")
        print("[yellow]Please ensure you have the Supreme Court transcripts data[/]")
        return False
    
    # Count files in each directory
    briefs_count = len(list(full_briefs_dir.glob("*.json")))
    transcripts_count = len(list(full_transcripts_dir.glob("*-transcript.json")))
    
    print(f"[green]Found {briefs_count} case brief files in {full_briefs_dir}[/]")
    print(f"[green]Found {transcripts_count} transcript files in {full_transcripts_dir}[/]")
    
    if briefs_count == 0:
        print("[yellow]Warning: No case brief JSON files found[/]")
        return False
    
    if transcripts_count == 0:
        print("[yellow]Warning: No transcript files found[/]")
        return False
    
    return True


def process_and_save_cases(base_dir: Path, briefs_dir: Path, transcripts_dir: Path, 
                          ready_dir: Path, force: bool = False) -> int:
    """Process Supreme Court cases and save them in structured format."""
    ready_dir.mkdir(parents=True, exist_ok=True)
    
    full_briefs_dir = base_dir / briefs_dir
    full_transcripts_dir = base_dir / transcripts_dir
    
    briefs = list(iter_case_briefs(full_briefs_dir))
    print(f"[blue]Found {len(briefs)} case briefs to process[/]")
    
    processed = 0
    skipped = 0
    failed = 0
    
    with Progress(SpinnerColumn(), TextColumn("[bold]{task.description}")) as progress:
        task = progress.add_task("Starting...", total=None)
        
        for brief in briefs:
            output_path = ready_dir / f"{brief.slug}.json"
            progress.update(task, description=f"Processing {brief.slug}…")
            
            # Skip if already exists and not forcing
            if output_path.exists() and not force:
                skipped += 1
                continue
                
            # Skip if missing case-brief essentials
            if not (brief.facts and brief.question and brief.conclusion):
                print(f"[yellow]Skipping {brief.slug}: missing facts/question/conclusion[/]")
                failed += 1
                continue
            
            # Find corresponding transcript
            transcript_path = _guess_transcript_path(brief, full_transcripts_dir)
            if not transcript_path or not transcript_path.exists():
                print(f"[yellow]Skipping {brief.slug}: transcript not found[/]")
                failed += 1
                continue
                
            transcript_text = _load_transcript_text(transcript_path)
            if not transcript_text:
                print(f"[yellow]Skipping {brief.slug}: empty transcript[/]")
                failed += 1
                continue
            
            # Structure the case data for annotation
            structured_case = {
                "slug": brief.slug,
                "year": brief.year,
                "title": brief.title,
                "parties": {
                    "first_party": brief.first_party,
                    "second_party": brief.second_party,
                    "first_party_label": brief.first_party_label,
                    "second_party_label": brief.second_party_label
                },
                "case_brief": {
                    "facts": brief.facts,
                    "question": brief.question,
                    "conclusion": brief.conclusion
                },
                "transcript_text": transcript_text,
                "metadata": {
                    "source": "Supreme Court",
                    "brief_path": str(brief.path),
                    "transcript_path": str(transcript_path),
                    "processed": True,
                    "transcript_length": len(transcript_text)
                }
            }
            
            # Save structured case
            output_path.write_text(json.dumps(structured_case, indent=2, ensure_ascii=False))
            processed += 1
    
    print(f"[green]Processed {processed} cases, skipped {skipped} existing files, failed {failed} cases[/]")
    print(f"[green]Structured cases ready for annotation in: {ready_dir.resolve()}[/]")
    return processed


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Process Supreme Court data into structured format ready for annotation.")
    ap.add_argument("--base-dir", type=Path, default=Path("../oral-args-data-processing/"), 
                   help="Base directory containing case_briefs/ and cleaned_transcripts/")
    ap.add_argument("--briefs-dir", type=Path, default=Path("case_briefs"))
    ap.add_argument("--transcripts-dir", type=Path, default=Path("cleaned_transcripts/restructured_overlaps_removed"))
    ap.add_argument("--ready-dir", type=Path, default=Path("ready/supreme_court_cases"),
                   help="Directory to save processed cases ready for annotation")
    ap.add_argument("--force", action="store_true", 
                   help="Force re-processing even if structured files exist")
    
    args = ap.parse_args(argv)
    
    # Verify source data structure
    if not verify_data_structure(args.base_dir, args.briefs_dir, args.transcripts_dir):
        print(f"[red]Source data verification failed[/]")
        print(f"[blue]Please manually organize your Supreme Court data in the expected structure[/]")
        return 1
    
    # Process and structure the cases
    processed_count = process_and_save_cases(
        args.base_dir, args.briefs_dir, args.transcripts_dir, 
        args.ready_dir, args.force
    )
    
    if processed_count == 0 and not args.force:
        print(f"[yellow]No new cases to process. Use --force to re-process existing files[/]")
    
    print(f"[green]Supreme Court data processing complete[/]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())