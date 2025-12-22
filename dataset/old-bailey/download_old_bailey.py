#!/usr/bin/env python3
"""
Download and process Old Bailey trial transcripts data.

What it does
------------
* Downloads the Old Bailey zip file from https://www.dhi.ac.uk/san/data/oldbailey/oldbailey.zip
* Processes XML files starting with 18 or 19 from the zip
* Extracts structured transcript data ready for annotation
* Saves processed cases as JSON files in ready/ directory

Usage
-----
  python download_old_bailey.py --zip-path oldbailey.zip --ready-dir ready/old_bailey_cases

Notes
-----
* The script will skip downloading if the zip file already exists
* Use --force to re-download and re-process even if files exist
* Processed files are saved in structured format ready for annotation
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List, Optional

from file_utils import download_old_bailey_zip, iter_old_bailey_cases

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


def process_and_save_cases(zip_path: Path, ready_dir: Path, force: bool = False) -> int:
    """Process Old Bailey cases from zip and save them in structured format."""
    ready_dir.mkdir(parents=True, exist_ok=True)
    
    cases = list(iter_old_bailey_cases(zip_path))
    print(f"[blue]Found {len(cases)} processable Old Bailey cases[/]")
    
    processed = 0
    skipped = 0
    
    with Progress(SpinnerColumn(), TextColumn("[bold]{task.description}")) as progress:
        task = progress.add_task("Starting...", total=None)
        
        for case in cases:
            # Create safe filename
            safe_filename = re.sub(r'[^\w\-_.]', '_', case.filename)
            safe_filename = safe_filename.replace('.xml', '.json')
            output_path = ready_dir / safe_filename
            
            progress.update(task, description=f"Processing {case.filename}…")
            
            # Skip if already exists and not forcing
            if output_path.exists() and not force:
                skipped += 1
                continue
            
            # Structure the case data for annotation
            structured_case = {
                "filename": case.filename,
                "transcript_text": case.transcript_text,
                "metadata": {
                    "source": "Old Bailey",
                    "xml_file": case.filename,
                    "processed": True,
                    "transcript_length": len(case.transcript_text) if case.transcript_text else 0
                }
            }
            
            # Save structured case
            output_path.write_text(json.dumps(structured_case, indent=2, ensure_ascii=False))
            processed += 1
    
    print(f"[green]Processed {processed} cases, skipped {skipped} existing files[/]")
    print(f"[green]Structured cases ready for annotation in: {ready_dir.resolve()}[/]")
    return processed


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Download and process Old Bailey trial transcripts data.")
    ap.add_argument("--zip-path", type=Path, default=Path("oldbailey.zip"), 
                   help="Path where to save the Old Bailey zip file")
    ap.add_argument("--ready-dir", type=Path, default=Path("ready/old_bailey_cases"),
                   help="Directory to save processed cases ready for annotation")
    ap.add_argument("--force", action="store_true", 
                   help="Force re-download and re-process even if files exist")
    
    args = ap.parse_args(argv)
    
    # Remove existing file if force flag is set
    if args.force and args.zip_path.exists():
        args.zip_path.unlink()
        print(f"[blue]Removed existing zip file {args.zip_path} due to --force flag[/]")
    
    # Download the zip file
    if not download_old_bailey_zip(args.zip_path):
        print(f"[red]Failed to download Old Bailey data[/]")
        return 1
    
    # Process and structure the cases
    processed_count = process_and_save_cases(args.zip_path, args.ready_dir, args.force)
    
    if processed_count == 0 and not args.force:
        print(f"[yellow]No new cases to process. Use --force to re-process existing files[/]")
    
    print(f"[green]Old Bailey data processing complete[/]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())