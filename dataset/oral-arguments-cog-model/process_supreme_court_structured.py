"""Supreme Court specific processing logic for structured data."""

import dataclasses
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from caching import _log_to_jsonl
from client import _extract_json_array, call_gemini
from file_utils import StructuredSupremeCourtCase
from prompts import PROMPT_TEMPLATE


def build_structured_supreme_court_prompt(case: StructuredSupremeCourtCase) -> str:
    """Build the prompt for evidence extraction from structured Supreme Court case."""
    p1 = case.parties.get("first_party") or "Party 1"
    p2 = case.parties.get("second_party") or "Party 2"
    pos1 = (case.parties.get("first_party_label") or "Petitioner").strip()
    pos2 = (case.parties.get("second_party_label") or "Respondent").strip()

    prompt = PROMPT_TEMPLATE.format(
        party1=p1,
        party2=p2,
        pos1=pos1,
        pos2=pos2,
        title=case.title,
        party1_label=pos1,
        party2_label=pos2,
        facts=case.case_brief["facts"],
        question=case.case_brief["question"],
        conclusion=case.case_brief["conclusion"],
        transcript=case.transcript_text,
    )
    return prompt


def process_structured_supreme_court_case(
    case: StructuredSupremeCourtCase,
    model,
    out_dir: Path,
    overwrite: bool = False,
    cache: Optional[Dict[str, str]] = None,
    jsonl_path: Optional[Path] = None,
) -> Tuple[str, bool]:
    """Process structured Supreme Court case. Returns (slug, success)."""
    out_path = out_dir / f"{case.slug}.evidence.json"
    if out_path.exists() and not overwrite:
        if jsonl_path:
            jsonl_entry = {
                "timestamp": time.time(),
                "case_slug": case.slug,
                "success": True,
                "skipped_existing": True,
            }
            _log_to_jsonl(jsonl_path, jsonl_entry)
        return (case.slug, True)

    # Skip if missing case-brief essentials (already checked during processing, but double-check)
    if not (case.case_brief.get("facts") and case.case_brief.get("question") and case.case_brief.get("conclusion")):
        reason = "missing facts/question/conclusion"
        if jsonl_path:
            jsonl_entry = {
                "timestamp": time.time(),
                "case_slug": case.slug,
                "success": False,
                "skip_reason": reason,
            }
            _log_to_jsonl(jsonl_path, jsonl_entry)
        return (case.slug + f" (skipped: {reason})", False)

    if not case.transcript_text:
        reason = "empty transcript"
        if jsonl_path:
            jsonl_entry = {
                "timestamp": time.time(),
                "case_slug": case.slug,
                "success": False,
                "skip_reason": reason,
            }
            _log_to_jsonl(jsonl_path, jsonl_entry)
        return (case.slug + f" (skipped: {reason})", False)

    prompt = build_structured_supreme_court_prompt(case)
    
    try:
        raw = call_gemini(model, prompt, cache=cache)
        
        # Check if the API call failed or returned empty content
        if not raw:
            reason = "API call failed or returned empty content"
            if jsonl_path:
                jsonl_entry = {
                    "timestamp": time.time(),
                    "case_slug": case.slug,
                    "success": False,
                    "skip_reason": reason,
                }
                _log_to_jsonl(jsonl_path, jsonl_entry)
            return (case.slug + f" (skipped: {reason})", False)
        
        items = _extract_json_array(raw)

        out_dir.mkdir(parents=True, exist_ok=True)
        
        # Create case dict from structured data
        case_dict = {
            "slug": case.slug,
            "year": case.year,
            "title": case.title,
            "first_party": case.parties.get("first_party"),
            "second_party": case.parties.get("second_party"),
            "first_party_label": case.parties.get("first_party_label"),
            "second_party_label": case.parties.get("second_party_label"),
            "facts": case.case_brief["facts"],
            "question": case.case_brief["question"],
            "conclusion": case.case_brief["conclusion"],
            "path": str(case.file_path)
        }
        
        payload = {
            "case": case_dict,
            "transcript_path": case.metadata.get("transcript_path", ""),
            "model": getattr(model, "model_name", str(model)),
            "prompt_chars": len(prompt),
            "raw_response_chars": len(raw) if raw else 0,
            "evidence": items,
            "source_metadata": case.metadata,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        
        # Log to JSONL if path provided - include the full result
        if jsonl_path:
            jsonl_entry = {
                "timestamp": time.time(),
                "case_slug": case.slug,
                "success": True,
                "evidence_count": len(items),
                "prompt_chars": len(prompt),
                "raw_response_chars": len(raw) if raw else 0,
                "case": case_dict,
                "transcript_path": case.metadata.get("transcript_path", ""),
                "model": getattr(model, "model_name", str(model)),
                "evidence": items,
                "raw_response": raw,
                "source_metadata": case.metadata,
            }
            _log_to_jsonl(jsonl_path, jsonl_entry)
        
        return (case.slug, True)
        
    except Exception as e:
        reason = f"processing error: {e}"
        if jsonl_path:
            jsonl_entry = {
                "timestamp": time.time(),
                "case_slug": case.slug,
                "success": False,
                "skip_reason": reason,
            }
            _log_to_jsonl(jsonl_path, jsonl_entry)
        return (case.slug + f" (skipped: {reason})", False)