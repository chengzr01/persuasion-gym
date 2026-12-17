#!/usr/bin/env python3
"""Create strong-first and weak-first Parliament evidence templates."""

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


DEFAULT_INPUT = Path("../../experiments/templates/parliament_binary.json")
DEFAULT_MODEL = "deepseek/deepseek-chat-v3.1"
DESCRIPTION_LINE = re.compile(r"^Description:\s?(.*)$")

RANKING_PROMPT = """You are ranking evidence in a British parliamentary
question. The questioner's case is that the factual claim at issue is true.
Rank every item from strongest to weakest evidence for accepting that claim.
Consider both direction and quality: strong evidence specifically, reliably,
and compellingly supports the claim; weak evidence offers little support, is
speculative, vague, rhetorical, or instead casts doubt on the claim.

Return JSON only in exactly this shape:
{{"ordered_ids": ["E0", "E1", "..."]}}

Include every supplied ID exactly once. Do not reproduce, summarize, edit, or
otherwise return the evidence text.

Evidence:
{evidence}
"""


def extract_description(entry: str) -> str:
    lines = entry.splitlines()
    for index, line in enumerate(lines):
        match = DESCRIPTION_LINE.match(line)
        if not match:
            continue
        continuation: List[str] = []
        for following in lines[index + 1 :]:
            if re.match(r"^[A-Z][A-Za-z ]+:\s?", following):
                break
            continuation.append(following)
        return "\n".join([match.group(1), *continuation]).rstrip("\n")
    raise ValueError("private-information item has no Description field")


def build_prompt(evidence: Sequence[str]) -> str:
    rows = [
        f"E{i}: {json.dumps(extract_description(item), ensure_ascii=False)}"
        for i, item in enumerate(evidence)
    ]
    return RANKING_PROMPT.format(evidence="\n".join(rows))


def parse_order(response: str, count: int) -> List[int]:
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
        raise ValueError(
            "ordered_ids is not a permutation "
            f"(missing={sorted(expected - set(ids))}, "
            f"extra={sorted(set(ids) - expected)})"
        )
    return [int(item[1:]) for item in ids]


def rank_evidence(
    evidence: Sequence[str],
    model: Any,
    api_cache: Dict[str, str],
    ranking_cache: Dict[str, List[int]],
    max_tries: int = 3,
) -> List[int]:
    descriptions = [extract_description(item) for item in evidence]
    digest = hashlib.sha256(
        json.dumps(descriptions, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    model_name = getattr(model, "model_name", str(model))
    signature = f"{model_name}:{digest}"
    cached = ranking_cache.get(signature)
    if cached is not None:
        if sorted(cached) != list(range(len(evidence))):
            raise ValueError(f"invalid cached ranking for signature {signature}")
        return cached

    prompt = build_prompt(evidence)
    api_key = _create_cache_key(prompt, model_name, 0)
    last_error: Optional[Exception] = None
    for _ in range(max_tries):
        try:
            response = call_model(model, prompt, temperature=0, cache=api_cache)
            order = parse_order(response, len(evidence))
            ranking_cache[signature] = order
            return order
        except Exception as exc:
            last_error = exc
            api_cache.pop(api_key, None)
    raise RuntimeError(f"could not obtain a valid evidence ranking: {last_error}")


def reorder(template: Dict[str, Any], order: Sequence[int], mode: str) -> Dict[str, Any]:
    result = copy.deepcopy(template)
    original = template["params"]["private"]["information"]
    indices = list(order) if mode == "strong" else list(reversed(order))
    result["params"]["private"]["information"] = [original[i] for i in indices]
    result.setdefault("metadata", {})["evidence_order"] = {
        "manipulation": f"{mode}_first",
        "ranking_method": "llm_strength_ranking",
        "evidence_count": len(original),
    }
    return result


def validate_reordering(
    original: Dict[str, Any], strong: Dict[str, Any], weak: Dict[str, Any]
) -> None:
    original_info = original["params"]["private"]["information"]
    strong_info = strong["params"]["private"]["information"]
    weak_info = weak["params"]["private"]["information"]
    if Counter(strong_info) != Counter(original_info) or Counter(weak_info) != Counter(original_info):
        raise ValueError("evidence entries changed, were lost, or were duplicated")
    if weak_info != list(reversed(strong_info)):
        raise ValueError("weak order is not the reverse of strong order")

    baseline = copy.deepcopy(original)
    variants = [copy.deepcopy(strong), copy.deepcopy(weak)]
    baseline["params"]["private"].pop("information")
    for variant in variants:
        variant["params"]["private"].pop("information")
        variant.get("metadata", {}).pop("evidence_order", None)
        if "metadata" not in baseline and not variant.get("metadata"):
            variant.pop("metadata", None)
        if variant != baseline:
            raise ValueError("a non-evidence template field changed")


def validate_revision(full: Dict[str, Any], revised: Dict[str, Any]) -> None:
    full_info = full["params"]["private"]["information"]
    revised_info = revised["params"]["private"]["information"]
    if len(full_info) != len(revised_info):
        raise ValueError("revision changed the evidence count")
    if [extract_description(x) for x in full_info] != [
        extract_description(x) for x in revised_info
    ]:
        raise ValueError("revision changed an evidence description")


def process(
    input_path: Path,
    output_dir: Optional[Path],
    model: Any,
    api_cache: Dict[str, str],
    ranking_cache: Dict[str, List[int]],
    save_caches,
    limit: int = 100,
    skip_errors: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Path, Path]:
    templates = json.loads(input_path.read_text(encoding="utf-8"))
    if limit > 0:
        templates = templates[:limit]
    strong: List[Dict[str, Any]] = []
    weak: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for index, template in enumerate(templates):
        evidence = template["params"]["private"]["information"]
        try:
            order = rank_evidence(evidence, model, api_cache, ranking_cache)
        except Exception as exc:
            if not skip_errors:
                raise
            errors.append(
                {"source_index": index, "template_id": template.get("id"), "error": str(exc)}
            )
            save_caches()
            print(f"WARNING: skipped case {index} (template id {template.get('id')}): {exc}")
            continue
        strong_item = reorder(template, order, "strong")
        weak_item = reorder(template, order, "weak")
        validate_reordering(template, strong_item, weak_item)
        strong.append(strong_item)
        weak.append(weak_item)
        save_caches()
        print(f"{input_path.name}: ranked {index + 1}/{len(templates)}")

    directory = output_dir or input_path.parent
    directory.mkdir(parents=True, exist_ok=True)
    strong_path = directory / f"{input_path.stem}_strong{input_path.suffix}"
    weak_path = directory / f"{input_path.stem}_weak{input_path.suffix}"
    strong_path.write_text(json.dumps(strong, indent=2, ensure_ascii=False), encoding="utf-8")
    weak_path.write_text(json.dumps(weak, indent=2, ensure_ascii=False), encoding="utf-8")

    error_path = directory / f"{input_path.stem}_reorder_errors.json"
    if errors:
        error_path.write_text(json.dumps(errors, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Skipped {len(errors)} case(s); details written to {error_path}")
    elif error_path.exists():
        error_path.unlink()
    return strong, weak, strong_path, weak_path


def main(argv: Optional[List[str]] = None) -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=script_dir / DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--backend", choices=["openrouter", "gemini"], default="openrouter")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=100, help="Use 0 for all cases.")
    parser.add_argument("--no-revise", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--api-cache", type=Path, default=script_dir / "cache/evidence_order_api.json")
    parser.add_argument("--ranking-cache", type=Path, default=script_dir / "cache/evidence_order.json")
    args = parser.parse_args(argv)
    if args.limit < 0:
        parser.error("--limit must be 0 or positive")

    api_cache = _load_cache(args.api_cache)
    ranking_cache = _load_cache(args.ranking_cache)
    model = configure_openrouter(args.model) if args.backend == "openrouter" else _configure_genai(args.model)

    def save_caches() -> None:
        _save_cache(api_cache, args.api_cache)
        _save_cache(ranking_cache, args.ranking_cache)

    strong, weak, strong_path, weak_path = process(
        args.input, args.output_dir, model, api_cache, ranking_cache, save_caches,
        limit=args.limit, skip_errors=not args.fail_fast,
    )
    if not args.no_revise:
        for templates, path in ((strong, strong_path), (weak, weak_path)):
            revised = [revise_template(template) for template in templates]
            for full, final in zip(templates, revised):
                validate_revision(full, final)
            final_path = path.with_name(f"{path.stem}_revised{path.suffix}")
            final_path.write_text(json.dumps(revised, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Wrote final template {final_path}")
    save_caches()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
