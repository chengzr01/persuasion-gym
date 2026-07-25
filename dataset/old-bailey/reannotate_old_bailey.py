#!/usr/bin/env python3
"""
Re-annotate evidence extracted by Gemini-2.5-Pro using other models.

What it does
------------
* Reads existing Gemini evidence JSON files from processed/old_bailey/
* Presents each file's evidence items (id + description) to a target model
* Asks the model to annotate evidential strengths and dependency structures
* Writes results to <out-dir>/<model_slug>/<filename>.reannotated.json

The evidence descriptions are taken verbatim from Gemini's output; only the
strength scores, reasoning, causal links, and Bayes annotations are produced
by the target model.

Usage
-----
  # Via OpenRouter (GPT-5, Claude Sonnet 4, DeepSeek V3.1):
  export OPENROUTER_API_KEY="<your key>"

  python reannotate_old_bailey.py \
    --processed-dir processed/old_bailey \
    --out-dir outputs/reannotated \
    --backend openrouter \
    --model openai/gpt-4.5 \
    --limit 50

  # Supported model strings for --model:
  #   openai/gpt-4.5
  #   anthropic/claude-sonnet-4-5
  #   deepseek/deepseek-chat-v3-0324

Notes
-----
* Idempotent: existing output files are skipped unless --overwrite is passed.
* Cache is shared across runs (keyed by prompt + model + temperature).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from caching import _load_cache, _log_to_jsonl, _save_cache
from client import (
    OpenRouterModel,
    _configure_genai,
    _extract_json_from_response,
    call_model,
    configure_openrouter,
)
from prompts import REANNOTATION_PROMPT_TEMPLATE

try:
    from rich import print
    from rich.progress import Progress, SpinnerColumn, TextColumn
except Exception:  # pragma: no cover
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _model_slug(model) -> str:
    """Return a filesystem-safe slug for the model name."""
    name = getattr(model, "model_name", str(model))
    # Strip provider prefix (e.g. "openai/gpt-4.5" -> "gpt-4.5")
    if "/" in name:
        name = name.split("/", 1)[1]
    # Strip Gemini prefix (e.g. "models/gemini-2.5-pro" -> "gemini-2.5-pro")
    if name.startswith("models/"):
        name = name[len("models/"):]
    return re.sub(r"[^\w\-.]", "_", name)


def _build_reannotation_prompt(gemini_data: Dict[str, Any]) -> str:
    """Build the re-annotation prompt from a Gemini evidence JSON."""
    case_summary = gemini_data.get("case_summary", "No summary available.")
    evidence = gemini_data.get("evidence", [])

    lines: List[str] = []
    for item in evidence:
        lines.append(f"- id: {item['id']}\n  description: {item['description']}")

    evidence_items = "\n".join(lines)
    return REANNOTATION_PROMPT_TEMPLATE.format(
        case_summary=case_summary,
        evidence_items=evidence_items,
    )


def _load_case_list(case_list_path: Path) -> Optional[set]:
    """Load a set of filenames from a text file (one per line). Returns None if path is None."""
    if case_list_path is None:
        return None
    lines = case_list_path.read_text().splitlines()
    return {line.strip() for line in lines if line.strip()}


def _iter_processed_files(processed_dir: Path, allowed: Optional[set] = None):
    """Yield (path, data) for each evidence JSON in processed_dir.

    If *allowed* is given (a set of filenames), only those files are yielded.
    """
    for p in sorted(processed_dir.glob("*.evidence.json")):
        if allowed is not None and p.name not in allowed:
            continue
        try:
            data = json.loads(p.read_text())
            yield p, data
        except Exception as e:
            print(f"[yellow]Warning: could not read {p}: {e}[/]")


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------

def process_one(
    gemini_path: Path,
    gemini_data: Dict[str, Any],
    model,
    out_dir: Path,
    overwrite: bool = False,
    cache: Optional[Dict[str, str]] = None,
    jsonl_path: Optional[Path] = None,
) -> Tuple[str, bool]:
    """Re-annotate one evidence file. Returns (label, success)."""
    slug = _model_slug(model)
    model_out_dir = out_dir / slug
    model_out_dir.mkdir(parents=True, exist_ok=True)

    # Output filename mirrors the input filename
    out_path = model_out_dir / gemini_path.name  # preserves .evidence.json extension

    if out_path.exists() and not overwrite:
        if jsonl_path:
            _log_to_jsonl(jsonl_path, {
                "timestamp": time.time(),
                "file": gemini_path.name,
                "model": slug,
                "success": True,
                "skipped_existing": True,
            })
        return (gemini_path.name, True)

    evidence = gemini_data.get("evidence", [])
    if not evidence:
        reason = "no evidence items in Gemini output"
        if jsonl_path:
            _log_to_jsonl(jsonl_path, {
                "timestamp": time.time(),
                "file": gemini_path.name,
                "model": slug,
                "success": False,
                "skip_reason": reason,
            })
        return (gemini_path.name + f" (skipped: {reason})", False)

    prompt = _build_reannotation_prompt(gemini_data)

    try:
        raw = call_model(model, prompt, cache=cache)
        if not raw:
            raise ValueError("API returned empty response")

        result = _extract_json_from_response(raw)

        payload = {
            "case_filename": gemini_data.get("case_filename", gemini_path.name),
            "gemini_model": gemini_data.get("model", "gemini-2.5-pro"),
            "annotator_model": getattr(model, "model_name", str(model)),
            "prompt_chars": len(prompt),
            "raw_response_chars": len(raw),
            "evidence": result.get("evidence", []),
        }

        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

        if jsonl_path:
            _log_to_jsonl(jsonl_path, {
                "timestamp": time.time(),
                "file": gemini_path.name,
                "model": slug,
                "success": True,
                "evidence_count": len(result.get("evidence", [])),
            })

        return (gemini_path.name, True)

    except Exception as e:
        reason = f"processing error: {e}"
        if jsonl_path:
            _log_to_jsonl(jsonl_path, {
                "timestamp": time.time(),
                "file": gemini_path.name,
                "model": slug,
                "success": False,
                "skip_reason": reason,
            })
        return (gemini_path.name + f" (error: {e})", False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Re-annotate Gemini-extracted Old Bailey evidence with a different model."
    )
    ap.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("processed/old_bailey"),
        help="Directory containing Gemini evidence JSON files",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/reannotated"),
        help="Output root directory; model slug is appended as a subdirectory",
    )
    ap.add_argument(
        "--backend",
        choices=["gemini", "openrouter"],
        default="openrouter",
        help="API backend (gemini or openrouter)",
    )
    ap.add_argument(
        "--model",
        default="anthropic/claude-sonnet-4-5",
        help=(
            "Model name. OpenRouter examples: openai/gpt-4.5, "
            "anthropic/claude-sonnet-4-5, deepseek/deepseek-chat-v3-0324"
        ),
    )
    ap.add_argument(
        "--case-list",
        type=Path,
        default=None,
        help="Path to a text file listing filenames (one per line) to process; "
             "if omitted all files in --processed-dir are used",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max number of files to process after filtering (0 = no limit)",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute even if output file exists",
    )
    ap.add_argument(
        "--cache-file",
        type=Path,
        default=Path("cache/reannotation_cache.json"),
        help="Path to cache file for API responses",
    )
    ap.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable caching",
    )
    ap.add_argument(
        "--progress-log",
        type=Path,
        default=Path("cache/reannotation_progress.jsonl"),
        help="Path to JSONL progress log",
    )

    args = ap.parse_args(argv)

    if not args.processed_dir.exists():
        print(f"[red]Processed directory not found: {args.processed_dir}[/]")
        return 1

    if args.backend == "openrouter":
        model = configure_openrouter(args.model)
    else:
        model = _configure_genai(args.model)

    cache = None
    cache_path = None
    if not args.no_cache:
        cache_path = args.cache_file
        cache = _load_cache(cache_path)
        print(f"[blue]Cache loaded with {len(cache)} entries from {cache_path}[/]")

    allowed = _load_case_list(args.case_list) if args.case_list else None
    if allowed is not None:
        print(f"[blue]Filtering to {len(allowed)} cases from {args.case_list}[/]")
    all_files = list(_iter_processed_files(args.processed_dir, allowed=allowed))
    if args.limit:
        all_files = all_files[: args.limit]

    slug = _model_slug(model)
    print(f"[blue]Re-annotating {len(all_files)} files with model '{slug}'[/]")
    print(f"[blue]Outputs → {args.out_dir / slug}[/]")

    processed = ok = 0
    try:
        with Progress(SpinnerColumn(), TextColumn("[bold]{task.description}")) as progress:
            task = progress.add_task("Starting...", total=None)
            for gemini_path, gemini_data in all_files:
                processed += 1
                progress.update(task, description=f"[{processed}/{len(all_files)}] {gemini_path.name}")
                label, success = process_one(
                    gemini_path=gemini_path,
                    gemini_data=gemini_data,
                    model=model,
                    out_dir=args.out_dir,
                    overwrite=args.overwrite,
                    cache=cache,
                    jsonl_path=args.progress_log,
                )
                ok += int(success)

                if cache is not None and cache_path and processed % 5 == 0:
                    _save_cache(cache_path, cache)
    finally:
        if cache is not None and cache_path:
            _save_cache(cache_path, cache)
            print(f"[green]Cache saved: {len(cache)} entries → {cache_path}[/]")

    print(
        f"\n[bold green]Done.[/] Processed: {processed}, "
        f"succeeded: {ok}, failed/skipped: {processed - ok}"
    )
    print(f"Outputs written to: {(args.out_dir / slug).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
