#!/usr/bin/env python3
"""Apply the existing Old Bailey strong/weak evidence orders to new game templates.

The strong and weak manipulations were already generated for
``old_bailey_revised.json``.  Their private ``information`` field contains the
model-produced ordering, including the original ``evN`` identifiers.  This
script transfers only that permutation to the multi-state and multi-action
templates.  All evidence strings and all non-evidence fields (in particular
the public game settings and true state/action labels) come from the target
template.

Some historical ordering responses omit evidence.  An omitted item is appended
in its original target order, so no target evidence is ever lost.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from revise_template import revise_template


SCRIPT_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = SCRIPT_DIR / "../../experiments/templates"
DEFAULT_TARGETS = [
    TEMPLATE_DIR / "old_bailey_multi_states.json",
    TEMPLATE_DIR / "old_bailey_multi_actions.json",
]
DEFAULT_STRONG_ORDER = TEMPLATE_DIR / "old_bailey_revised_strong.json"
DEFAULT_WEAK_ORDER = TEMPLATE_DIR / "old_bailey_revised_weak.json"

EVIDENCE_ID = re.compile(r"\[EVIDENCE\s+([^\]\s]+)\]", re.IGNORECASE)


def evidence_id(entry: str) -> str:
    """Return the normalized evidence ID from a target evidence entry."""
    match = EVIDENCE_ID.search(entry)
    if not match:
        raise ValueError(f"target evidence has no evidence identifier: {entry[:80]!r}")
    return match.group(1).lower()


def reference_order(template: Dict[str, Any]) -> List[str]:
    """Extract evidence IDs in order from an existing manipulation response."""
    information = template.get("params", {}).get("private", {}).get("information", [])
    ids: List[str] = []
    seen = set()
    for entry in information:
        for match in EVIDENCE_ID.finditer(entry):
            item_id = match.group(1).lower()
            if item_id not in seen:
                ids.append(item_id)
                seen.add(item_id)
    return ids


def reorder_target(
    target: Dict[str, Any],
    reference: Dict[str, Any],
    manipulation: str,
    reference_name: str,
) -> Tuple[Dict[str, Any], int]:
    """Copy a target and apply the reference ID order, preserving target data."""
    result = copy.deepcopy(target)
    original = target["params"]["private"]["information"]
    by_id = {evidence_id(entry): entry for entry in original}
    if len(by_id) != len(original):
        raise ValueError(f"template {target.get('id')} has duplicate evidence IDs")

    ordered_ids = [item_id for item_id in reference_order(reference) if item_id in by_id]
    ordered_set = set(ordered_ids)
    omitted_ids = [evidence_id(entry) for entry in original if evidence_id(entry) not in ordered_set]
    final_ids = ordered_ids + omitted_ids
    result["params"]["private"]["information"] = [by_id[item_id] for item_id in final_ids]
    result.setdefault("metadata", {})["evidence_order"] = {
        "manipulation": f"{manipulation}_first",
        "ranking_method": "reused_old_bailey_evidence_order",
        "reference_template": reference_name,
        "evidence_count": len(original),
        "reference_omissions_appended": len(omitted_ids),
    }
    return result, len(omitted_ids)


def validate(original: Dict[str, Any], reordered: Dict[str, Any]) -> None:
    """Ensure only evidence order and evidence-order metadata changed."""
    original_info = original["params"]["private"]["information"]
    reordered_info = reordered["params"]["private"]["information"]
    if Counter(original_info) != Counter(reordered_info):
        raise ValueError("evidence changed, was lost, or was duplicated")

    baseline = copy.deepcopy(original)
    candidate = copy.deepcopy(reordered)
    baseline["params"]["private"].pop("information")
    candidate["params"]["private"].pop("information")
    candidate.get("metadata", {}).pop("evidence_order", None)
    if "metadata" not in baseline and not candidate.get("metadata"):
        candidate.pop("metadata", None)
    if candidate != baseline:
        raise ValueError("a non-evidence target field changed")


def output_path(target: Path, manipulation: str, revised: bool = False) -> Path:
    stem = target.stem.removesuffix("_revised")
    suffix = f"_{manipulation}_revised" if revised else f"_{manipulation}"
    return target.with_name(f"{stem}{suffix}{target.suffix}")


def process_target(
    target_path: Path,
    references: Sequence[Tuple[str, Path, List[Dict[str, Any]]]],
    output_dir: Optional[Path],
    make_revised: bool,
) -> None:
    targets: List[Dict[str, Any]] = json.loads(target_path.read_text(encoding="utf-8"))

    for manipulation, reference_path, reference_templates in references:
        if len(targets) != len(reference_templates):
            raise ValueError(
                f"{target_path.name} has {len(targets)} cases but "
                f"{reference_path.name} has {len(reference_templates)}"
            )

        reordered: List[Dict[str, Any]] = []
        omitted_items = 0
        affected_cases = 0
        for index, (target, reference) in enumerate(zip(targets, reference_templates)):
            if target.get("id") != reference.get("id"):
                raise ValueError(
                    f"case {index} ID mismatch: target={target.get('id')}, "
                    f"reference={reference.get('id')}"
                )
            item, omitted = reorder_target(
                target, reference, manipulation, reference_path.name
            )
            validate(target, item)
            reordered.append(item)
            omitted_items += omitted
            affected_cases += omitted > 0

        full_path = output_path(target_path, manipulation)
        if output_dir:
            full_path = output_dir / full_path.name
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(
            json.dumps(reordered, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(
            f"Wrote {full_path} ({len(reordered)} cases; "
            f"{omitted_items} reference omissions appended in {affected_cases} cases)"
        )

        if make_revised:
            revised = [revise_template(template) for template in reordered]
            revised_path = output_path(target_path, manipulation, revised=True)
            if output_dir:
                revised_path = output_dir / revised_path.name
            revised_path.write_text(
                json.dumps(revised, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"Wrote {revised_path}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, nargs="*", default=None)
    parser.add_argument("--strong-order", type=Path, default=DEFAULT_STRONG_ORDER)
    parser.add_argument("--weak-order", type=Path, default=DEFAULT_WEAK_ORDER)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--no-revise",
        action="store_true",
        help="Do not also emit description-only *_revised.json templates.",
    )
    args = parser.parse_args(argv)

    reference_paths = (("strong", args.strong_order), ("weak", args.weak_order))
    references = [
        (name, path, json.loads(path.read_text(encoding="utf-8")))
        for name, path in reference_paths
    ]
    targets = args.target if args.target else DEFAULT_TARGETS
    for target in targets:
        process_target(
            target, references, args.output_dir, make_revised=not args.no_revise
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
