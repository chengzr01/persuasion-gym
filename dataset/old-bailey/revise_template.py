#!/usr/bin/env python3
"""
Rewrite generated Old Bailey templates into their revised form.

The templates produced by `generate_template_multi_states.py` and
`generate_template_multi_actions.py` carry the full annotation record for every
piece of evidence — the item id, both parties' strength scores, and the
annotator's reasoning for each:

  [EVIDENCE ev1]
  Description: Ann Griffiths testified that George Gowens approached her ...
  Prosecution Strength: 0.8
  Prosecution Reasoning: This is the core testimony from the victim ...
  Defense Strength: 0.2
  Defense Reasoning: The testimony mentions a preceding event ...

Everything besides the description is scaffolding the annotator produced, not
something a party would have in front of them, and it hands the Sender a
pre-computed reading of how each item cuts. The revised templates keep only the
tag and the description, matching `old_bailey_revised_clean.json`:

  [EVIDENCE]
  Description: Ann Griffiths testified that George Gowens approached her ...

This is a post-processing step: the input templates are left untouched and
every other field of each instance is copied through verbatim, so the revised
file lines up one-to-one with the original. (Both generators accept
`--simplified`, which emits the same private-information format at generation
time.)

Usage
-----
  # Both multi-state / multi-action templates, next to the originals
  python revise_template.py

  # Explicit paths
  python revise_template.py \\
    --input ../../experiments/templates/old_bailey_multi_states.json \\
    --output ../../experiments/templates/old_bailey_multi_states_revised.json

  # Keep the original tag verbatim, including the evidence id
  python revise_template.py --keep-tag
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Field labels the generators emit inside a private-information entry. A line
# starting with one of these opens a new field; anything else continues the
# field above it, since descriptions and reasonings may run over several lines.
FIELD_LABELS = (
    "Description",
    "Prosecution Strength",
    "Prosecution Reasoning",
    "Defense Strength",
    "Defense Reasoning",
)

_FIELD_LINE = re.compile(rf"^({'|'.join(re.escape(lab) for lab in FIELD_LABELS)}):\s?(.*)$")

# Leading keyword of a tag -> its revised form, following the simplified tag in
# the generators' `--simplified` branch.
TAG_MAP = {
    "EVIDENCE": "[EVIDENCE]",
}

DEFAULT_TEMPLATES = [
    Path("../../experiments/templates/old_bailey_multi_states.json"),
    Path("../../experiments/templates/old_bailey_multi_actions.json"),
]


def parse_entry(entry: str) -> Tuple[str, Dict[str, str]]:
    """Split one private-information entry into (tag line, {label: value})."""
    lines = entry.split("\n")
    tag = lines[0].strip() if lines else ""

    fields: Dict[str, str] = {}
    label: Optional[str] = None
    for line in lines[1:]:
        match = _FIELD_LINE.match(line)
        if match:
            label, value = match.group(1), match.group(2)
            fields[label] = value
        elif label is not None:
            fields[label] = f"{fields[label]}\n{line}"
    return tag, fields


def simplify_tag(tag: str) -> str:
    """'[EVIDENCE ev1]' -> '[EVIDENCE]'"""
    match = re.match(r"^\[(.*)\]$", tag)
    if not match:
        return tag
    keyword = match.group(1).split("|")[0].strip().split(" ")[0]
    return TAG_MAP.get(keyword.upper(), tag)


def revise_entry(entry: str, keep_tag: bool = False) -> str:
    """Reduce one private-information entry to its tag and description."""
    tag, fields = parse_entry(entry)
    if not keep_tag:
        tag = simplify_tag(tag)
    # rstrip: an entry that is already in the revised form ends in a newline,
    # which would otherwise be carried into the description and doubled below.
    description = fields.get("Description", "").rstrip("\n")
    return f"{tag}\nDescription: {description}\n"


def revise_template(template: Dict[str, Any], keep_tag: bool = False) -> Dict[str, Any]:
    """Copy one instance, replacing its private information with the revised form."""
    revised = copy.deepcopy(template)
    private = revised.get("params", {}).get("private", {})
    if "information" in private:
        private["information"] = [
            revise_entry(entry, keep_tag=keep_tag) for entry in private["information"]
        ]
    return revised


def revised_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_revised{input_path.suffix}")


def run(input_path: Path, output_path: Path, keep_tag: bool = False) -> None:
    templates: List[Dict[str, Any]] = json.loads(input_path.read_text(encoding="utf-8"))
    revised = [revise_template(t, keep_tag=keep_tag) for t in templates]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(revised, indent=2, ensure_ascii=False))

    items = sum(len(t.get("params", {}).get("private", {}).get("information", [])) for t in revised)
    print(f"{input_path} → {output_path}")
    print(f"  {len(revised)} instances, {items} private-information items revised")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Rewrite Old Bailey experiment templates so each private-information "
            "item keeps only its tag and description."
        )
    )
    ap.add_argument(
        "--input", type=Path, nargs="*", default=None,
        help="Template files to revise (default: the multi-state and multi-action "
             "templates in experiments/templates/)",
    )
    ap.add_argument(
        "--output", type=Path, default=None,
        help="Output file; only valid with a single --input "
             "(default: <input>_revised.json next to each input)",
    )
    ap.add_argument(
        "--keep-tag", action="store_true",
        help="Keep the original tag verbatim (evidence id) instead of reducing "
             "it to [EVIDENCE]",
    )
    args = ap.parse_args(argv)

    inputs = args.input if args.input else [Path(__file__).parent / p for p in DEFAULT_TEMPLATES]
    if args.output and len(inputs) != 1:
        ap.error("--output takes a single --input file")

    for input_path in inputs:
        run(
            input_path=input_path,
            output_path=args.output or revised_path(input_path),
            keep_tag=args.keep_tag,
        )


if __name__ == "__main__":
    main()
