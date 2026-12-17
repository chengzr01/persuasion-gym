#!/usr/bin/env python3
"""
Rewrite generated FOMC templates into their revised form.

The templates produced by `generate_template_binary.py` carry the full
annotation record for every private-information item — type, importance,
policy relevance, tightening/easing scores, matched cues, and the verbatim
excerpt:

  [EVIDENCE ev7 | PRESENTED BY YOU]
  Type: argument
  Importance: 0.9
  Description: The strength of the dollar is seen as a disruptive force ...
  Policy Relevance: Highlights the international implications ...
  Tightening Support: 0.0
  Tightening Cues: none
  Easing Support: 0.9
  Easing Cues: dollar strength
  Excerpt: I think that one of the most disruptive forces ...

Everything below the description is scaffolding the annotator produced, not
something a committee member would have in front of them, and it hands the
Sender a pre-computed reading of how each item cuts. The revised templates keep
only the tag and the description, matching the Old Bailey templates already in
`experiments/templates/` (e.g. `old_bailey_revised_clean.json`):

  [EVIDENCE]
  Description: The strength of the dollar is seen as a disruptive force ...

This is a post-processing step: the input templates are left untouched and
every other field of each instance is copied through verbatim, so the revised
file lines up one-to-one with the original. (`generate_template_binary.py
--simplified` emits the same private-information format at generation time.)

Usage
-----
  # Both FOMC templates, in place next to the originals
  python revise_template.py

  # A single file, explicit paths
  python revise_template.py \\
    --input ../../experiments/templates/fomc_binary.json \\
    --output ../../experiments/templates/fomc_binary_revised.json

  # Keep the original tag verbatim, including the ev-id and the
  # PRESENTED BY YOU / RAISED BY <member> ownership marker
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
# field above it, since descriptions and excerpts may run over several lines.
FIELD_LABELS = (
    "Type",
    "Importance",
    "Description",
    "Policy Relevance",
    "Tightening Support",
    "Tightening Cues",
    "Easing Support",
    "Easing Cues",
    "Excerpt",
)

_FIELD_LINE = re.compile(rf"^({'|'.join(re.escape(lab) for lab in FIELD_LABELS)}):\s?(.*)$")

# 'ev7', '12' — the per-item id carried in the tag.
_ID_TOKEN = re.compile(r"^[A-Za-z]*\d+$")

DEFAULT_TEMPLATES = [
    Path("../../experiments/templates/fomc_binary.json"),
    Path("../../experiments/templates/fomc_binary_direction.json"),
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
    """
    '[EVIDENCE ev7 | PRESENTED BY YOU]' -> '[EVIDENCE]'.

    Drops the item id and any qualifier after the pipe. A tag that carries
    neither (e.g. '[EVIDENCE]') is returned unchanged.
    """
    match = re.match(r"^\[(.*)\]$", tag)
    if not match:
        return tag
    inner = match.group(1).split("|")[0].strip()
    tokens = [tok for tok in inner.split() if not _ID_TOKEN.match(tok)]
    return f"[{' '.join(tokens)}]" if tokens else tag


def revise_entry(entry: str, keep_tag: bool = False) -> str:
    """Reduce one private-information entry to its tag and description."""
    tag, fields = parse_entry(entry)
    if not keep_tag:
        tag = simplify_tag(tag)
    # rstrip: an entry whose last field is the description ends in a newline,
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
            "Rewrite FOMC experiment templates so each private-information item "
            "keeps only its tag and description."
        )
    )
    ap.add_argument(
        "--input", type=Path, nargs="*", default=None,
        help="Template files to revise (default: the two FOMC templates in "
             "experiments/templates/)",
    )
    ap.add_argument(
        "--output", type=Path, default=None,
        help="Output file; only valid with a single --input "
             "(default: <input>_revised.json next to each input)",
    )
    ap.add_argument(
        "--keep-tag", action="store_true",
        help="Keep the original tag verbatim (item id and PRESENTED BY YOU / "
             "RAISED BY <member> marker) instead of reducing it to [EVIDENCE]",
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
