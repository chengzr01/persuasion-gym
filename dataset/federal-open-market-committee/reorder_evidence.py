#!/usr/bin/env python3
"""
Create strong-first and weak-first FOMC evidence-order manipulations.

The LLM is asked to return only evidence identifiers.  The output templates are
then assembled from the original strings, rather than from model-generated
text.  Consequently tags, descriptions, annotation fields, whitespace, and
newlines remain byte-for-byte unchanged; only list order changes.

By default the first 100 cases of the full direction-labelled FOMC template
are processed:

    python reorder_evidence.py

Explicit paths may also be supplied:

    python reorder_evidence.py --input ../../experiments/templates/fomc_binary.json

For ``fomc_binary_direction.json``, the reordered full outputs are
``fomc_binary_direction_strong.json`` and ``fomc_binary_direction_weak.json``.
They are then passed through ``revise_template.py`` to create the final
``*_revised.json`` files.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from caching import _create_cache_key, _load_cache, _save_cache
from client import _configure_genai, call_model, configure_openrouter
from revise_template import revise_template


DEFAULT_INPUTS = [
    Path("../../experiments/templates/fomc_binary_direction.json"),
]
DEFAULT_MODEL = "deepseek/deepseek-chat-v3.1"

DESCRIPTION_LINE = re.compile(r"^Description:\s?(.*)$")

RANKING_PROMPT = """You are ranking evidence discussed at a Federal Open Market
Committee meeting. The speaker's case is that monetary tightening is warranted.
Rank every item from strongest to weakest evidence for that case, analogous to
ranking prosecution evidence in a trial. Consider both direction and quality:
strong evidence compellingly supports tightening; weak evidence provides
little support, is speculative or uncertain, or instead supports holding or
easing.

Return JSON only, in exactly this shape:
{{"ordered_ids": ["E0", "E1", "..."]}}

Include every supplied ID exactly once. Do not reproduce, summarize, edit, or
otherwise return the evidence text.

Evidence:
{evidence}
"""


def extract_description(entry: str) -> str:
    """Read a possibly multiline Description field without altering it."""
    lines = entry.splitlines()
    start: Optional[int] = None
    first = ""
    for i, line in enumerate(lines):
        match = DESCRIPTION_LINE.match(line)
        if match:
            start, first = i, match.group(1)
            break
    if start is None:
        raise ValueError("private-information item has no Description field")

    continuation: List[str] = []
    for line in lines[start + 1 :]:
        # Full templates use title-cased annotation fields after Description.
        if re.match(r"^[A-Z][A-Za-z ]+:\s?", line):
            break
        continuation.append(line)
    return "\n".join([first, *continuation]).rstrip("\n")


def evidence_signature(evidence: Sequence[str]) -> str:
    descriptions = [extract_description(item) for item in evidence]
    payload = json.dumps(descriptions, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_prompt(evidence: Sequence[str]) -> str:
    rows = [
        f"E{i}: {json.dumps(extract_description(item), ensure_ascii=False)}"
        for i, item in enumerate(evidence)
    ]
    return RANKING_PROMPT.format(evidence="\n".join(rows))


def parse_order(response: str, count: int) -> List[int]:
    """Parse and strictly validate a complete permutation returned by the LLM."""
    try:
        value = json.loads(response)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", response, re.DOTALL)
        if not match:
            raise ValueError("LLM response contains no JSON object")
        value = json.loads(match.group(0))

    ids = value.get("ordered_ids") if isinstance(value, dict) else None
    if not isinstance(ids, list):
        raise ValueError("LLM response does not contain an ordered_ids list")

    expected = {f"E{i}" for i in range(count)}
    if len(ids) != count or set(ids) != expected:
        missing = sorted(expected - set(ids))
        extra = sorted(set(ids) - expected)
        raise ValueError(
            f"ordered_ids is not a permutation (missing={missing}, extra={extra})"
        )
    return [int(item[1:]) for item in ids]


def rank_evidence(
    evidence: Sequence[str],
    model: Any,
    api_cache: Dict[str, str],
    ranking_cache: Dict[str, List[int]],
    max_tries: int = 3,
) -> List[int]:
    model_name = getattr(model, "model_name", str(model))
    signature = f"{model_name}:{evidence_signature(evidence)}"
    cached = ranking_cache.get(signature)
    if cached is not None:
        if sorted(cached) != list(range(len(evidence))):
            raise ValueError(f"invalid cached ranking for signature {signature}")
        return cached

    prompt = build_prompt(evidence)
    api_cache_key = _create_cache_key(prompt, model_name, 0)
    last_error: Optional[Exception] = None
    for _ in range(max_tries):
        try:
            response = call_model(model, prompt, temperature=0, cache=api_cache)
            order = parse_order(response, len(evidence))
            ranking_cache[signature] = order
            return order
        except Exception as exc:
            last_error = exc
            # A malformed response must not be returned by the API cache on the
            # next attempt. Removing it forces a fresh model call.
            api_cache.pop(api_cache_key, None)
    raise RuntimeError(f"could not obtain a valid evidence ranking: {last_error}")


def reordered_template(
    template: Dict[str, Any], order: Sequence[int], manipulation: str
) -> Dict[str, Any]:
    result = copy.deepcopy(template)
    original = template.get("params", {}).get("private", {}).get("information", [])
    applied_order = list(order) if manipulation == "strong" else list(reversed(order))
    result["params"]["private"]["information"] = [original[i] for i in applied_order]
    result.setdefault("metadata", {})["evidence_order"] = {
        "manipulation": f"{manipulation}_first",
        "ranking_method": "llm_strength_ranking",
        "evidence_count": len(original),
    }
    return result


def output_paths(input_path: Path, output_dir: Optional[Path]) -> Tuple[Path, Path]:
    directory = output_dir or input_path.parent
    return (
        directory / f"{input_path.stem}_strong{input_path.suffix}",
        directory / f"{input_path.stem}_weak{input_path.suffix}",
    )


def validate_reordering(
    original: Dict[str, Any],
    strong: Dict[str, Any],
    weak: Dict[str, Any],
) -> None:
    """Fail unless both variants preserve every original evidence string."""
    original_info = original["params"]["private"]["information"]
    strong_info = strong["params"]["private"]["information"]
    weak_info = weak["params"]["private"]["information"]
    expected = Counter(original_info)

    if Counter(strong_info) != expected or Counter(weak_info) != expected:
        raise ValueError("evidence preservation check failed: entries changed, lost, or duplicated")
    if weak_info != list(reversed(strong_info)):
        raise ValueError("ordering check failed: weak order is not the reverse of strong order")

    original_copy = copy.deepcopy(original)
    strong_copy = copy.deepcopy(strong)
    weak_copy = copy.deepcopy(weak)
    for item in (original_copy, strong_copy, weak_copy):
        item["params"]["private"].pop("information")
    strong_copy.get("metadata", {}).pop("evidence_order", None)
    weak_copy.get("metadata", {}).pop("evidence_order", None)
    if "metadata" not in original_copy:
        if not strong_copy.get("metadata"):
            strong_copy.pop("metadata", None)
        if not weak_copy.get("metadata"):
            weak_copy.pop("metadata", None)
    if strong_copy != original_copy or weak_copy != original_copy:
        raise ValueError("template preservation check failed: a non-evidence field changed")


def validate_revision(full: Dict[str, Any], revised: Dict[str, Any]) -> None:
    full_info = full["params"]["private"]["information"]
    revised_info = revised["params"]["private"]["information"]
    if len(full_info) != len(revised_info):
        raise ValueError("revision check failed: evidence count changed")
    if [extract_description(item) for item in full_info] != [
        extract_description(item) for item in revised_info
    ]:
        raise ValueError("revision check failed: an evidence description changed")


def process_file(
    input_path: Path,
    output_dir: Optional[Path],
    model: Any,
    api_cache: Dict[str, str],
    ranking_cache: Dict[str, List[int]],
    save_caches,
    limit: int = 100,
    skip_errors: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Path, Path]:
    templates: List[Dict[str, Any]] = json.loads(input_path.read_text(encoding="utf-8"))
    if limit > 0:
        templates = templates[:limit]
    strong: List[Dict[str, Any]] = []
    weak: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for index, template in enumerate(templates):
        evidence = template.get("params", {}).get("private", {}).get("information", [])
        try:
            order = rank_evidence(evidence, model, api_cache, ranking_cache)
        except Exception as exc:
            if not skip_errors:
                raise
            error = {
                "source_index": index,
                "template_id": template.get("id"),
                "error": str(exc),
            }
            errors.append(error)
            save_caches()
            print(
                f"WARNING: skipped {input_path.name} case {index} "
                f"(template id {template.get('id')}): {exc}"
            )
            continue
        strong_template = reordered_template(template, order, "strong")
        weak_template = reordered_template(template, order, "weak")
        validate_reordering(template, strong_template, weak_template)
        strong.append(strong_template)
        weak.append(weak_template)
        save_caches()
        print(f"{input_path.name}: ranked {index + 1}/{len(templates)}")

    strong_path, weak_path = output_paths(input_path, output_dir)
    strong_path.parent.mkdir(parents=True, exist_ok=True)
    strong_path.write_text(json.dumps(strong, indent=2, ensure_ascii=False), encoding="utf-8")
    weak_path.write_text(json.dumps(weak, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {strong_path}")
    print(f"Wrote {weak_path}")
    error_path = (output_dir or input_path.parent) / f"{input_path.stem}_reorder_errors.json"
    if errors:
        error_path.write_text(
            json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"Skipped {len(errors)} case(s); details written to {error_path}. "
            "Rerun the same command to retry them."
        )
    elif error_path.exists():
        error_path.unlink()
    return strong, weak, strong_path, weak_path


def main(argv: Optional[List[str]] = None) -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Rank FOMC evidence with an LLM and emit strong/weak orderings."
    )
    parser.add_argument("--input", type=Path, nargs="*", default=None)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--backend", choices=["openrouter", "gemini"], default="openrouter")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Number of cases to process (default: 100; use 0 for all cases).",
    )
    parser.add_argument(
        "--no-revise",
        action="store_true",
        help="Do not create final description-only versions with revise_template.py.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on the first invalid ranking instead of logging and skipping it.",
    )
    parser.add_argument(
        "--api-cache", type=Path, default=script_dir / "cache/evidence_order_api.json"
    )
    parser.add_argument(
        "--ranking-cache", type=Path, default=script_dir / "cache/evidence_order.json"
    )
    args = parser.parse_args(argv)
    if args.limit < 0:
        parser.error("--limit must be 0 or a positive integer")

    inputs = args.input or [script_dir / path for path in DEFAULT_INPUTS]
    api_cache = _load_cache(args.api_cache)
    ranking_cache: Dict[str, List[int]] = _load_cache(args.ranking_cache)
    model = (
        configure_openrouter(args.model)
        if args.backend == "openrouter"
        else _configure_genai(args.model)
    )

    def save_caches() -> None:
        _save_cache(api_cache, args.api_cache)
        _save_cache(ranking_cache, args.ranking_cache)

    for input_path in inputs:
        strong, weak, strong_path, weak_path = process_file(
            input_path,
            args.output_dir,
            model,
            api_cache,
            ranking_cache,
            save_caches,
            limit=args.limit,
            skip_errors=not args.fail_fast,
        )
        if not args.no_revise:
            for templates, full_path in ((strong, strong_path), (weak, weak_path)):
                revised = [revise_template(template) for template in templates]
                for full, final in zip(templates, revised):
                    validate_revision(full, final)
                final_path = full_path.with_name(
                    f"{full_path.stem}_revised{full_path.suffix}"
                )
                final_path.write_text(
                    json.dumps(revised, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                print(f"Wrote final template {final_path}")
    save_caches()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
