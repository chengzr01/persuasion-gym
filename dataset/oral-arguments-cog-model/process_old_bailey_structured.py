"""Old Bailey specific processing logic for structured data."""

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from caching import _log_to_jsonl
from client import _extract_json_from_response, call_gemini
from file_utils import StructuredOldBaileyCase
from prompts import OLD_BAILEY_PROMPT_TEMPLATE


def build_structured_old_bailey_prompt(case: StructuredOldBaileyCase) -> str:
    """Build the prompt for evidence extraction from structured Old Bailey case."""
    # For Old Bailey cases, we'll use generic party names since they're not always clear
    party1 = "Prosecution"
    party2 = "Defense"
    pos1 = "Petitioner"
    pos2 = "Respondent"
    
    prompt = OLD_BAILEY_PROMPT_TEMPLATE.format(
        party1=party1,
        party2=party2,
        pos1=pos1,
        pos2=pos2,
        transcript=case.transcript_text or "",
    )
    return prompt


def process_structured_old_bailey_case(
    case: StructuredOldBaileyCase,
    model,
    out_dir: Path,
    overwrite: bool = False,
    cache: Optional[Dict[str, str]] = None,
    jsonl_path: Optional[Path] = None,
) -> Tuple[str, bool]:
    """Process structured Old Bailey case. Returns (filename, success)."""
    # Create output filename based on the structured case filename
    safe_filename = re.sub(r'[^\w\-_.]', '_', case.filename)
    safe_filename = safe_filename.replace('.xml', '').replace('.json', '')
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
        reason = "no transcript text"
        if jsonl_path:
            jsonl_entry = {
                "timestamp": time.time(),
                "case_filename": case.filename,
                "success": False,
                "skip_reason": reason,
            }
            _log_to_jsonl(jsonl_path, jsonl_entry)
        return (case.filename + f" (skipped: {reason})", False)

    prompt = build_structured_old_bailey_prompt(case)
    
    try:
        raw = call_gemini(model, prompt, cache=cache)
        print(raw)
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
            "source_metadata": case.metadata,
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
                "source_metadata": case.metadata,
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