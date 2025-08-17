"""Main processing logic for SCOTUS case analysis."""

import dataclasses
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

from caching import _log_to_jsonl
from data_structures import CaseBrief
from file_utils import _guess_transcript_path, _load_case_brief, _load_transcript_text
from gemini_client import _extract_json_array, call_gemini
from prompting import build_prompt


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