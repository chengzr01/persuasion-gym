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
import dataclasses
import hashlib
import json
import os
import re
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.request import urlretrieve

try:
    import google.generativeai as genai
except Exception as e:  # pragma: no cover
    genai = None  # We'll validate at runtime with a friendly error.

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


# ------------------------------
# Data structures
# ------------------------------

@dataclass
class OldBaileyCase:
    filename: str
    xml_content: str
    transcript_text: Optional[str] = None


# ------------------------------
# File utilities
# ------------------------------

def download_old_bailey_zip(zip_path: Path) -> bool:
    """Download the Old Bailey zip file if it doesn't exist."""
    url = "https://www.dhi.ac.uk/san/data/oldbailey/oldbailey.zip"
    
    if zip_path.exists():
        print(f"[green]Old Bailey zip already exists at {zip_path}[/]")
        return True
    
    print(f"[blue]Downloading Old Bailey zip from {url}...[/]")
    try:
        urlretrieve(url, zip_path)
        print(f"[green]Downloaded {zip_path}[/]")
        return True
    except Exception as e:
        print(f"[red]Failed to download zip: {e}[/]")
        return False


def extract_transcript_from_xml(xml_content: str) -> Optional[str]:
    """Extract readable transcript text from Old Bailey XML content."""
    try:
        # Simple text extraction - look for common patterns in Old Bailey XML
        # Remove XML tags and extract text content
        text = re.sub(r'<[^>]+>', ' ', xml_content)
        text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
        text = text.strip()
        
        # If the text is too short, it might not be a proper transcript
        if len(text) < 100:
            return None
            
        return text
    except Exception as e:
        print(f"[yellow]Warning: Failed to extract transcript from XML: {e}[/]")
        return None


def iter_old_bailey_cases(zip_path: Path) -> Iterable[OldBaileyCase]:
    """Iterate over XML files starting with 18 or 19 in the zip file."""
    if not zip_path.exists():
        print(f"[red]Zip file not found: {zip_path}[/]")
        return
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_file:
            # Get list of XML files in sessionsPapers directory starting with 18 or 19
            xml_files = [f for f in zip_file.namelist() 
                        if f.endswith('.xml') and 
                        f.startswith('sessionsPapers/') and
                        (f.split('/')[-1].startswith('18') or f.split('/')[-1].startswith('19'))]
            
            print(f"[blue]Found {len(xml_files)} XML files starting with 18 or 19 in sessionsPapers[/]")
            
            for xml_file in sorted(xml_files):
                try:
                    with zip_file.open(xml_file) as f:
                        xml_content = f.read().decode('utf-8', errors='ignore')
                    
                    case = OldBaileyCase(
                        filename=xml_file,
                        xml_content=xml_content
                    )
                    
                    # Extract transcript text
                    case.transcript_text = extract_transcript_from_xml(xml_content)
                    
                    if case.transcript_text:
                        yield case
                    else:
                        print(f"[yellow]Skipping {xml_file}: no transcript text extracted[/]")
                        
                except Exception as e:
                    print(f"[yellow]Warning: Failed to process {xml_file}: {e}[/]")
                    continue
                    
    except Exception as e:
        print(f"[red]Failed to open zip file {zip_path}: {e}[/]")


# ------------------------------
# Prompting
# ------------------------------

PROMPT_TEMPLATE = """
Based on the work of Pennington and Hastie (1988), we are looking to extract the evidence presented for and against a position related to a question presented in court. Each piece of evidence should be structured as follows:

{{
  "case_summary": "<summary_of_charges_brought>",
  "evidence": [
    {{
      "id": "<unique id like ev1, ev2>",
      "description": "<1-3 sentences about the evidence/argument for or against an issue presented>",
      "strength_for_party_1": {{
        "party": "{party1}",
        "position": "{pos1}",  # exactly "Petitioner" or "Respondent"
        "strength": <number between 0 and 1>,
        "reasoning": "<why this helps or hurts party 1>"
      }},
      "strength_for_party_2": {{
        "party": "{party2}",
        "position": "{pos2}",  # exactly "Petitioner" or "Respondent"
        "strength": <number between 0 and 1>,
        "reasoning": "<why this helps or hurts party 2>"
      }},
      "causal_link": [
        {{
          "linked_to": "<id of other evidence>",
          "reasoning": "<how they relate>",
          "position": "before"  # or "after" in a causal narrative
        }}
      ]
    }}
  ]
}}

Return ONLY a JSON structure following the structure above (no markdown code fences, no extra text). Keep evidence item count between 8 and 25 where possible. If information is insufficient to produce reliable items, return an empty JSON array [].

Transcript:
{transcript}
""".strip()


def build_prompt(case: OldBaileyCase) -> str:
    """Build the prompt for evidence extraction from Old Bailey transcript."""
    # For Old Bailey cases, we'll use generic party names since they're not always clear
    party1 = "Prosecution"
    party2 = "Defense"
    pos1 = "Petitioner"
    pos2 = "Respondent"
    
    prompt = PROMPT_TEMPLATE.format(
        party1=party1,
        party2=party2,
        pos1=pos1,
        pos2=pos2,
        transcript=case.transcript_text or "",
    )
    return prompt


# ------------------------------
# Caching
# ------------------------------

def _create_cache_key(prompt: str, model_name: str, temperature: float) -> str:
    """Create a hash-based cache key for a prompt + model + temperature."""
    content = f"{prompt}|{model_name}|{temperature}"
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def _load_cache(cache_path: Path) -> Dict[str, str]:
    """Load the cache from disk if it exists."""
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text())
        except Exception as e:
            print(f"[yellow]Warning: Failed to load cache from {cache_path}: {e}[/]")
    return {}


def _save_cache(cache_path: Path, cache: Dict[str, str]) -> None:
    """Save the cache to disk."""
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2))
    except Exception as e:
        print(f"[yellow]Warning: Failed to save cache to {cache_path}: {e}[/]")


def _log_to_jsonl(jsonl_path: Path, data: Dict[str, Any]) -> None:
    """Append a single JSON object to a JSONL file."""
    try:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with open(jsonl_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(data, ensure_ascii=False) + '\n')
    except Exception as e:
        print(f"[yellow]Warning: Failed to log to JSONL {jsonl_path}: {e}[/]")


# ------------------------------
# Gemini
# ------------------------------

def _configure_genai(model_name: str):
    if genai is None:  # pragma: no cover
        raise SystemExit(
            "google-generativeai is not installed. Run: pip install google-generativeai"
        )

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit(
            "Missing API key. Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment."
        )
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model_name=model_name)


def call_gemini(model, prompt: str, temperature: float = 0.3, cache: Optional[Dict[str, str]] = None) -> str:
    # Check cache first if provided
    if cache is not None:
        model_name = getattr(model, "model_name", str(model))
        cache_key = _create_cache_key(prompt, model_name, temperature)
        if cache_key in cache:
            print(f"[green]Cache hit for {cache_key[:8]}...[/]")
            return cache[cache_key]
        
        print(f"[blue]Cache miss, calling API for {cache_key[:8]}... (cache has {len(cache)} entries)[/]")
    
    cfg = genai.types.GenerationConfig(
        temperature=temperature,
        candidate_count=1,
        max_output_tokens=16000,
        response_mime_type="application/json",
    )
    
    response = model.generate_content(prompt, generation_config=cfg)
    
    # Try to get text, but catch the specific ValueError for finish_reason issues
    result = None
    try:
        if hasattr(response, 'text') and response.text:
            result = response.text
    except ValueError as text_error:
        if "finish_reason" in str(text_error):
            # This is a content filtering issue, handle it in the outer except block
            raise text_error
    
    # If response.text failed, try extracting from candidates
    if result is None and hasattr(response, 'candidates') and response.candidates:
        # Try to extract text from candidates
        for candidate in response.candidates:
            if hasattr(candidate, 'content') and candidate.content:
                for part in candidate.content.parts:
                    if hasattr(part, 'text') and part.text:
                        result = part.text
                        break
                if result:
                    break
    elif result is None and hasattr(response, 'parts') and response.parts:
        # Try to extract text from parts
        for part in response.parts:
            if hasattr(part, 'text') and part.text:
                result = part.text
                break
    
    # If we can't get text from any of the above, try string conversion
    if result is None:
        result = str(response)
    
    # Store in cache if provided
    if cache is not None:
        model_name = getattr(model, "model_name", str(model))
        cache_key = _create_cache_key(prompt, model_name, temperature)
        cache[cache_key] = result
        print(f"[green]Cached response for {cache_key[:8]}... (cache now has {len(cache)} entries)[/]")
    
    return result


# ------------------------------
# Parsing helpers
# ------------------------------

def _extract_json_from_response(s: str) -> Dict[str, Any]:
    """Extract JSON from the model response."""
    if not s:
        return {}
    
    # First try direct parse
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list):
            return {"evidence": obj}
    except Exception:
        pass
    
    # Look for JSON object patterns
    json_pattern = r'\{.*\}'
    m = re.search(json_pattern, s, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    
    # Give up gracefully
    return {}


# ------------------------------
# Main processing loop
# ------------------------------

def process_case(
    case: OldBaileyCase,
    model,
    out_dir: Path,
    overwrite: bool = False,
    cache: Optional[Dict[str, str]] = None,
    jsonl_path: Optional[Path] = None,
) -> Tuple[str, bool]:
    """Returns (filename, success)."""
    # Create a safe filename for output
    safe_filename = re.sub(r'[^\w\-_.]', '_', case.filename)
    out_path = out_dir / f"{safe_filename}.evidence.json"
    
    if out_path.exists() and not overwrite:
        if jsonl_path:
            jsonl_entry = {
                "timestamp": time.time(),
                "case_filename": case.filename,
                "success": True,
                "skipped_existing": True,
            }
            _log_to_jsonl(jsonl_path, jsonl_entry)
        return (case.filename, True)

    # Skip if no transcript text
    if not case.transcript_text:
        reason = "no transcript text extracted"
        if jsonl_path:
            jsonl_entry = {
                "timestamp": time.time(),
                "case_filename": case.filename,
                "success": False,
                "skip_reason": reason,
            }
            _log_to_jsonl(jsonl_path, jsonl_entry)
        return (case.filename + f" (skipped: {reason})", False)

    prompt = build_prompt(case)
    
    try:
        raw = call_gemini(model, prompt, cache=cache)
        
        # Check if the API call failed or returned empty content
        if not raw:
            reason = "API call failed or returned empty content"
            if jsonl_path:
                jsonl_entry = {
                    "timestamp": time.time(),
                    "case_filename": case.filename,
                    "success": False,
                    "skip_reason": reason,
                }
                _log_to_jsonl(jsonl_path, jsonl_entry)
            return (case.filename + f" (skipped: {reason})", False)
        
        result = _extract_json_from_response(raw)
        
        out_dir.mkdir(parents=True, exist_ok=True)
        
        payload = {
            "case_filename": case.filename,
            "model": getattr(model, "model_name", str(model)),
            "prompt_chars": len(prompt),
            "raw_response_chars": len(raw) if raw else 0,
            "evidence": result.get("evidence", []),
            "case_summary": result.get("case_summary", ""),
        }
        
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        
        # Log to JSONL if path provided
        if jsonl_path:
            jsonl_entry = {
                "timestamp": time.time(),
                "case_filename": case.filename,
                "success": True,
                "evidence_count": len(result.get("evidence", [])),
                "prompt_chars": len(prompt),
                "raw_response_chars": len(raw) if raw else 0,
                "case_summary": result.get("case_summary", ""),
                "model": getattr(model, "model_name", str(model)),
                "evidence": result.get("evidence", []),
                "raw_response": raw,
            }
            _log_to_jsonl(jsonl_path, jsonl_entry)
        
        return (case.filename, True)
        
    except Exception as e:
        reason = f"processing error: {e}"
        if jsonl_path:
            jsonl_entry = {
                "timestamp": time.time(),
                "case_filename": case.filename,
                "success": False,
                "skip_reason": reason,
            }
            _log_to_jsonl(jsonl_path, jsonl_entry)
        return (case.filename + f" (skipped: {reason})", False)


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
                filename, success = process_case(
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
