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

  python gemini_evidence_extractor.py \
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
import dataclasses
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import google.generativeai as genai
except Exception as e:  # pragma: no cover
    genai = None  # We'll validate at runtime with a friendly error.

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


# ------------------------------
# Data structures
# ------------------------------

@dataclass
class CaseBrief:
    path: Path
    year: int
    slug: str  # e.g., 1991.112_orig
    title: str
    first_party: Optional[str]
    second_party: Optional[str]
    first_party_label: Optional[str]
    second_party_label: Optional[str]
    facts: Optional[str]
    question: Optional[str]
    conclusion: Optional[str]


# ------------------------------
# File utilities
# ------------------------------

def _parse_year_from_filename(p: Path) -> Optional[int]:
    m = re.match(r"^(\d{4})[.-]", p.stem)
    return int(m.group(1)) if m else None


def _load_case_brief(path: Path) -> Optional[CaseBrief]:
    try:
        data = json.loads(path.read_text())
    except Exception as e:
        print(f"[bold red]Failed to read brief[/] {path}: {e}")
        return None

    year = _parse_year_from_filename(path)
    slug = path.stem  # without .json
    title = data.get("title") or f"{data.get('first_party', '')} v. {data.get('second_party', '')}".strip()

    def _first(x: Any) -> Optional[str]:
        # Some Oyez dumps have question as list; normalize to string.
        if x is None:
            return None
        if isinstance(x, list):
            return "\n".join([str(i) for i in x if i]) or None
        return str(x) if str(x).strip() else None

    facts = _first(data.get("facts_of_the_case"))
    question = _first(data.get("question"))
    conclusion = _first(data.get("conclusion"))

    return CaseBrief(
        path=path,
        year=year or 0,
        slug=slug,
        title=title or slug,
        first_party=data.get("first_party"),
        second_party=data.get("second_party"),
        first_party_label=data.get("first_party_label"),
        second_party_label=data.get("second_party_label"),
        facts=facts,
        question=question,
        conclusion=conclusion,
    )


def _guess_transcript_path(brief: CaseBrief, transcripts_dir: Path) -> Optional[Path]:
    """Map a brief filename to a transcript filename.

    Default: replace trailing ".json" with "-transcript.json".
    e.g., 1991.112_orig.json -> 1991.112_orig-transcript.json
    """
    candidate = transcripts_dir / f"{brief.slug}-transcript.json"
    return candidate if candidate.exists() else None


def _load_transcript_text(path: Path) -> Optional[str]:
    try:
        data = json.loads(path.read_text())
    except Exception as e:
        print(f"[bold red]Failed to read transcript[/] {path}: {e}")
        return None

    # Flatten to a readable text block: "<SPEAKER>: <text>\n"
    parts: List[str] = []
    sections = data.get("sections", [])
    for sec in sections:
        for t in sec.get("turns", []):
            speaker = t.get("speaker", {}).get("name") or t.get("speaker", {}).get("role") or "unspecified"
            txt = t.get("text") or ""
            if txt:
                parts.append(f"{speaker}: {txt}")
    full = "\n".join(parts).strip()
    return full or None


# ------------------------------
# Prompting
# ------------------------------

PROMPT_TEMPLATE = """
Based on the work of Pennington and Hastie (1988), we are looking to extract the evidence presented for and against a position related to a question presented to SCOTUS. Each piece of evidence should be structured as follows:

[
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

Return ONLY a JSON array following the structure above (no markdown code fences, no extra text). Keep item count between 8 and 25 where possible. If information is insufficient to produce reliable items, return an empty JSON array []

Case context
------------
Title: {title}
Parties: {party1_label}: {party1}  |  {party2_label}: {party2}

Facts of the case:
{facts}

Issue / Question presented:
{question}

Conclusion (from case brief):
{conclusion}

Transcript (verbatim; use this to mine arguments/evidence):
{transcript}
""".strip()


def build_prompt(brief: CaseBrief, transcript_text: str) -> str:
    p1 = brief.first_party or "Party 1"
    p2 = brief.second_party or "Party 2"
    pos1 = (brief.first_party_label or "Petitioner").strip()
    pos2 = (brief.second_party_label or "Respondent").strip()

    prompt = PROMPT_TEMPLATE.format(
        party1=p1,
        party2=p2,
        pos1=pos1,
        pos2=pos2,
        title=brief.title,
        party1_label=pos1,
        party2_label=pos2,
        facts=brief.facts,
        question=brief.question,
        conclusion=brief.conclusion,
        transcript=transcript_text,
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
    # We ask for JSON; some models still wrap in text. We'll parse defensively.
    response = model.generate_content(prompt, generation_config=cfg)
    print(response)
    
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

JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def _extract_json_array(s: str) -> List[Dict[str, Any]]:
    if not s:
        return []
    # First try direct parse.
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict) and "items" in obj and isinstance(obj["items"], list):
            return obj["items"]
    except Exception:
        pass

    # Look for the first JSON array substring.
    m = JSON_ARRAY_RE.search(s)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass

    # Give up gracefully.
    return []


# ------------------------------
# Main processing loop
# ------------------------------

def iter_case_briefs(briefs_dir: Path) -> Iterable[CaseBrief]:
    briefs = []
    for p in sorted(briefs_dir.glob("*.json")):
        brief = _load_case_brief(p)
        if not brief:
            continue
        briefs.append(brief)

    # Sort by year desc (most recent first), then by filename asc as a fallback for consistency within a term
    briefs.sort(key=lambda b: (-b.year, b.slug))
    return briefs


def process_case(
    brief: CaseBrief,
    transcripts_dir: Path,
    model,
    out_dir: Path,
    overwrite: bool = False,
    cache: Optional[Dict[str, str]] = None,
    jsonl_path: Optional[Path] = None,
) -> Tuple[str, bool]:
    """Returns (slug, success)."""
    out_path = out_dir / f"{brief.slug}.evidence.json"
    if out_path.exists() and not overwrite:
        if jsonl_path:
            jsonl_entry = {
                "timestamp": time.time(),
                "case_slug": brief.slug,
                "success": True,
                "skipped_existing": True,
            }
            _log_to_jsonl(jsonl_path, jsonl_entry)
        return (brief.slug, True)

    # Skip if missing case-brief essentials
    if not (brief.facts and brief.question and brief.conclusion):
        reason = "missing facts/question/conclusion"
        if jsonl_path:
            jsonl_entry = {
                "timestamp": time.time(),
                "case_slug": brief.slug,
                "success": False,
                "skip_reason": reason,
            }
            _log_to_jsonl(jsonl_path, jsonl_entry)
        return (brief.slug + f" (skipped: {reason})", False)

    transcript_path = _guess_transcript_path(brief, transcripts_dir)
    if not transcript_path or not transcript_path.exists():
        reason = "transcript not found"
        if jsonl_path:
            jsonl_entry = {
                "timestamp": time.time(),
                "case_slug": brief.slug,
                "success": False,
                "skip_reason": reason,
            }
            _log_to_jsonl(jsonl_path, jsonl_entry)
        return (brief.slug + f" (skipped: {reason})", False)

    transcript_text = _load_transcript_text(transcript_path)
    if not transcript_text:
        reason = "empty transcript"
        if jsonl_path:
            jsonl_entry = {
                "timestamp": time.time(),
                "case_slug": brief.slug,
                "success": False,
                "skip_reason": reason,
            }
            _log_to_jsonl(jsonl_path, jsonl_entry)
        return (brief.slug + f" (skipped: {reason})", False)

    prompt = build_prompt(brief, transcript_text)
    
    # Debug breakpoint - inspect the prompt
    # import pdb; pdb.set_trace()
    
    raw = call_gemini(model, prompt, cache=cache)
    
    # Check if the API call failed or returned empty content
    if not raw:
        reason = "API call failed or returned empty content"
        if jsonl_path:
            jsonl_entry = {
                "timestamp": time.time(),
                "case_slug": brief.slug,
                "success": False,
                "skip_reason": reason,
            }
            _log_to_jsonl(jsonl_path, jsonl_entry)
        return (brief.slug + f" (skipped: {reason})", False)
    
    items = _extract_json_array(raw)

    out_dir.mkdir(parents=True, exist_ok=True)
    # Convert CaseBrief to dict and handle Path serialization
    case_dict = dataclasses.asdict(brief)
    case_dict['path'] = str(case_dict['path'])  # Convert Path to string
    
    payload = {
        "case": case_dict,
        "transcript_path": str(transcript_path),
        "model": getattr(model, "model_name", str(model)),
        "prompt_chars": len(prompt),
        "raw_response_chars": len(raw) if raw else 0,
        "evidence": items,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    
    # Log to JSONL if path provided - include the full result
    if jsonl_path:
        jsonl_entry = {
            "timestamp": time.time(),
            "case_slug": brief.slug,
            "success": True,
            "evidence_count": len(items),
            "prompt_chars": len(prompt),
            "raw_response_chars": len(raw) if raw else 0,
            "case": case_dict,
            "transcript_path": str(transcript_path),
            "model": getattr(model, "model_name", str(model)),
            "evidence": items,
            "raw_response": raw,
        }
        _log_to_jsonl(jsonl_path, jsonl_entry)
    
    return (brief.slug, True)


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
