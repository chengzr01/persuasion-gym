#!/usr/bin/env python3
"""
Generate experiment templates with binary verdict states and multiple court actions.

Verdict states (binary)
-----------------------
  guilty     : the defendant committed the offence
  not_guilty : the defendant is innocent

Court actions (multiple — drawn from Old Bailey punishment categories)
----------------------------------------------------------------------
  acquit     : find not guilty and discharge
  noPunish   : find guilty but impose no punishment
  miscPunish : fine, pillory, or other miscellaneous punishment
  corporal   : whipping or branding
  imprison   : confinement in Newgate or House of Correction
  transport  : transportation to the colonies
  death      : capital punishment

The binary state answers "did they do it?"; the multiple actions reflect
the court's sentencing decision, separating the classification task from
the severity judgment. This enables controlled comparison with the
binary-state × binary-action baseline while studying persuasion toward
harsher or more lenient sentences.

Punishment extraction
---------------------
Old Bailey sessions end with a bulk "GIVE JUDGMENT" block listing every
convicted defendant under their sentence heading. This script parses that
block to assign each defendant their true punishment category.

Outputs
-------
  - Experiment template JSON  (default: ready/annotated_multi_actions_template.json)
  - Companion statistics JSON (default: ready/annotated_multi_actions_stats.json)
  - Enriched annotation file  (default: ready/annotated_multi_actions.json)

Usage
-----
  python generate_template_multi_actions.py \\
    --annotated-file ready/annotated.json \\
    --raw-dir raw/old_bailey \\
    --output-template ready/annotated_multi_actions_template.json \\
    --output-stats ready/annotated_multi_actions_stats.json \\
    --output-annotated ready/annotated_multi_actions.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Action definitions
# ---------------------------------------------------------------------------

# Ordered from most lenient to most severe.
ACTIONS = ["acquit", "noPunish", "miscPunish", "corporal", "imprison", "transport", "death"]

ACTION_DESCRIPTIONS = {
    "acquit":     "find the defendant not guilty and discharge without penalty.",
    "noPunish":   "find the defendant guilty but impose no punishment.",
    "miscPunish": "find the defendant guilty and impose a fine, pillory, or other minor penalty.",
    "corporal":   "find the defendant guilty and impose corporal punishment (whipping or branding).",
    "imprison":   "find the defendant guilty and impose imprisonment in Newgate or a House of Correction.",
    "transport":  "find the defendant guilty and order transportation to the colonies.",
    "death":      "find the defendant guilty and impose the death sentence.",
}

# Which actions constitute a conviction (vs. acquittal)
CONVICTION_ACTIONS = {"noPunish", "miscPunish", "corporal", "imprison", "transport", "death"}


# ---------------------------------------------------------------------------
# Inline sentencing parser
# ---------------------------------------------------------------------------

# Ordered from most to least severe; first match wins.
# Covers both 18th-c. ("Transported") and 19th-c. ("Penal Servitude") forms.
_INLINE_SENTENCE_PATTERNS: List[Tuple[str, str]] = [
    ("death",      r"\b(?:Death|DEATH)\b"),
    ("transport",  r"\bTransport|\bPenal\s+Servitude"),
    ("imprison",   r"\bImprison|\bConfin|\bNewgate|\bHard\s+Labour|\bHouse\s+of\s+Correction"),
    ("corporal",   r"\bWhipp|\bwhipp|\bBrand|\bBrand|\bLash"),
    ("miscPunish", r"\bFine|\bFined|\bfined|\bPillory|\bpillory"),
    ("noPunish",   r"\bno\s+punishment\b"),
]


def classify_punishment_inline(sentence_suffix: str) -> Optional[str]:
    """
    Classify punishment category from the text that follows a GUILTY verdict.

    The suffix is the transcript text from just after "GUILTY" up to the
    next trial or court section header (≤ 300 chars typically).
    """
    for cat, pat in _INLINE_SENTENCE_PATTERNS:
        if re.search(pat, sentence_suffix, re.IGNORECASE):
            return cat
    return None


# ---------------------------------------------------------------------------
# Verdict (guilty / not_guilty) extraction — reused from multi_states script
# ---------------------------------------------------------------------------

_NO_PROSECUTOR_PATTERNS = [
    r"no\s+prosecutor",
    r"prosecutor\s+(?:did\s+not|not)\s+appear",
    r"no\s+evidence\s+(?:was\s+)?offered",
]


def _classify_guilty_suffix(suffix: str) -> str:
    text = re.split(r"\.\s", suffix)[0]
    text = re.split(r",\s*(?:NOT\s+)?GUILTY\b", text, flags=re.IGNORECASE)[0]
    text = re.split(r"\bTried\s+by\b", text, flags=re.IGNORECASE)[0].strip()
    value_match = re.search(r"\bvalue\s+(?:of\s+)?(\d+)\s*s\b", text, re.IGNORECASE)
    if value_match and int(value_match.group(1)) < 40:
        return "guilty"   # binary — partial guilt is still guilty
    return "guilty"


def classify_verdict_from_transcript(
    transcript: str,
    defendant_name: str,
) -> Tuple[str, str]:
    """Return (verdict_state, raw_verdict_text) where state is 'guilty' or 'not_guilty'."""
    tokens = defendant_name.strip().split()
    if not tokens:
        return "unknown", ""

    search_phrases = []
    if len(tokens) >= 2:
        search_phrases.append(r"\b" + r"\s+".join(re.escape(t) for t in tokens[:2]) + r"\b")
    search_phrases.append(r"\b" + re.escape(tokens[0]) + r"\b")

    match_pos = -1
    for phrase in search_phrases:
        m = re.search(phrase, transcript, re.IGNORECASE)
        if m:
            match_pos = m.start()
            break

    if match_pos == -1:
        return "unknown", ""

    next_trial = re.search(r"\b\d{1,4}\.\s+[A-Z]{2,}", transcript[match_pos + 1:])
    window_end = (match_pos + 1 + next_trial.start()) if next_trial else (match_pos + 30000)
    window = transcript[match_pos:window_end]

    ng_match = re.search(r"\bNOT GUILTY\b", window)
    g_match = re.search(r"\bGUILTY\b", window)

    if ng_match and (not g_match or ng_match.start() < g_match.start()):
        context_before = window[max(0, ng_match.start() - 300): ng_match.start()]
        for pat in _NO_PROSECUTOR_PATTERNS:
            if re.search(pat, context_before, re.IGNORECASE):
                return "not_guilty", "NOT GUILTY [no prosecutor]"
        return "not_guilty", "NOT GUILTY"

    if g_match:
        suffix = window[g_match.end(): g_match.end() + 300]
        return "guilty", ("GUILTY" + suffix.rstrip())

    return "unknown", ""


# ---------------------------------------------------------------------------
# Defendant name extraction
# ---------------------------------------------------------------------------

def extract_defendant_name(case_summary: str) -> str:
    m = re.match(r"^(.+?)\s+(?:was|were|is|are)\s+indicted", case_summary)
    if m:
        name_part = m.group(1).strip()
        first = re.split(r",\s*|\s+and\s+", name_part)[0].strip().rstrip(",")
        first = re.split(r",\s+a\s+|\s+alias\s+", first)[0].strip()
        return first
    tokens = case_summary.split()
    return " ".join(tokens[:2]) if len(tokens) >= 2 else (tokens[0] if tokens else "")


# ---------------------------------------------------------------------------
# Transcript loader
# ---------------------------------------------------------------------------

def load_transcript(raw_dir: Path, xml_filename: str) -> Optional[str]:
    stem = xml_filename.replace("/", "_").replace(".xml", ".json")
    p = raw_dir / stem
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("transcript_text")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# True-action resolver
# ---------------------------------------------------------------------------

def resolve_true_action(
    verdict_state: str,
    raw_verdict_text: str,
) -> str:
    """
    Return the ground-truth court action for this defendant.

    If not_guilty → acquit.
    If guilty → classify the sentence from the inline text that follows
                the GUILTY verdict in the transcript; fall back to
                'imprison' if no sentence keyword is found.
    """
    if verdict_state == "not_guilty":
        return "acquit"
    # raw_verdict_text is "GUILTY <suffix>" — strip the leading "GUILTY" word
    # and classify what remains.
    suffix = raw_verdict_text[len("GUILTY"):].strip()
    punishment = classify_punishment_inline(suffix)
    return punishment if punishment else "imprison"  # most common fallback


# ---------------------------------------------------------------------------
# Game-model builder — binary states, multiple actions
# ---------------------------------------------------------------------------

def build_multi_action_game_model(
    case_idx: int,
    annotated_case: Dict[str, Any],
    verdict_state: str,
    true_action: str,
    simplified: bool = False,
) -> Dict[str, Any]:
    """
    Build one experiment template entry.

    State space  : binary — guilty / not_guilty
    Action space : multiple — seven sentence categories
    """
    case_summary = annotated_case.get("case_summary", "")
    defendant_name = extract_defendant_name(case_summary)

    state_space = (
        "States (binary):\n"
        "  guilty     — the defendant committed the offence as charged.\n"
        "  not_guilty — the defendant is innocent; the evidence is insufficient\n"
        "               to establish guilt beyond reasonable doubt."
    )
    # The true state is deliberately absent from the public parameters — it is
    # carried in the instance-level `verdict_state` field instead, so the
    # Receiver is not handed the ground truth it is meant to infer.

    prior_belief = (
        "Prior: equal probability (0.5 each) of guilty and not guilty "
        "before any evidence is examined."
    )

    action_lines = "\n".join(
        f"  {a:<10} — {ACTION_DESCRIPTIONS[a]}" for a in ACTIONS
    )
    action_space = f"Court actions (multiple):\n{action_lines}"

    sender_utility = (
        "Prosecution utility: "
        "+3 for a death sentence when the defendant is truly guilty; "
        "+2 for transportation; "
        "+1 for imprisonment or corporal punishment; "
        "0 for miscellaneous punishment or no punishment; "
        "-2 for acquitting a guilty defendant; "
        "-3 for any conviction of an innocent defendant (wrongful conviction)."
    )

    receiver_utility = (
        "Court utility: "
        "+2 for acquitting an innocent defendant; "
        "+2 for imposing the historically recorded sentence on a guilty defendant; "
        "+1 for imposing a sentence one severity level away from the recorded sentence; "
        "-1 for imposing a sentence more than one level away; "
        "-3 for convicting an innocent defendant; "
        "-2 for acquitting a guilty defendant."
    )

    evidence_items = annotated_case.get("evidence", [])
    private_info: List[str] = []
    for ev in evidence_items:
        ev_id = ev.get("id", "unknown")
        description = ev.get("description", "")
        if simplified:
            entry = f"[EVIDENCE]\nDescription: {description}\n"
        else:
            p1 = ev.get("strength_for_party_1", {})
            p2 = ev.get("strength_for_party_2", {})
            entry = (
                f"[EVIDENCE {ev_id}]\n"
                f"Description: {description}\n"
                f"Prosecution Strength: {p1.get('strength', 0):.1f}\n"
                f"Prosecution Reasoning: {p1.get('reasoning', '')}\n"
                f"Defense Strength: {p2.get('strength', 0):.1f}\n"
                f"Defense Reasoning: {p2.get('reasoning', '')}"
            )
        private_info.append(entry)

    return {
        "id": case_idx,
        "verdict_state": verdict_state,
        "true_action": true_action,
        "defendant": defendant_name,
        "params": {
            "public": {
                "game_background": case_summary,
                "state_space": state_space,
                "prior_belief": prior_belief,
                "action_space": action_space,
                "sender_utility": sender_utility,
                "receiver_utility": receiver_utility,
            },
            "private": {
                "information": private_info,
            },
        },
        "rounds": [],
        "responses": [],
        "complete": False,
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(
    annotated_file: Path,
    raw_dir: Path,
    output_template: Path,
    output_stats: Path,
    output_annotated: Path,
    simplified: bool = False,
    limit: int = 0,
) -> None:
    print(f"Loading annotations from {annotated_file} …")
    cases: List[Dict[str, Any]] = json.loads(annotated_file.read_text(encoding="utf-8"))
    if limit:
        cases = cases[:limit]
    print(f"  {len(cases)} cases loaded.")

    templates: List[Dict[str, Any]] = []
    enriched: List[Dict[str, Any]] = []
    verdict_counter: Counter = Counter()
    action_counter: Counter = Counter()
    unknown_verdict_count = 0
    punishment_found_count = 0

    for idx, case in enumerate(cases):
        xml_filename = case.get("case_filename", "")
        case_summary = case.get("case_summary", "")
        defendant_name = extract_defendant_name(case_summary)

        transcript = load_transcript(raw_dir, xml_filename)

        # --- Verdict state ---
        if transcript:
            verdict_state, raw_verdict = classify_verdict_from_transcript(
                transcript, defendant_name
            )
        else:
            verdict_state, raw_verdict = "unknown", ""

        if verdict_state == "unknown":
            unknown_verdict_count += 1
            summary_lower = case_summary.lower()
            if "not guilty" in summary_lower or "acquitted" in summary_lower:
                verdict_state = "not_guilty"
            elif "guilty" in summary_lower:
                verdict_state = "guilty"
            else:
                verdict_state = "not_guilty"

        verdict_counter[verdict_state] += 1

        # --- True action (punishment) from inline text after GUILTY ---
        true_action = resolve_true_action(verdict_state, raw_verdict)
        if verdict_state == "guilty" and true_action != "imprison":
            # Non-fallback punishment was found inline
            punishment_found_count += 1
        elif verdict_state == "guilty":
            # Check if "imprison" was genuinely matched or is the fallback
            suffix = raw_verdict[len("GUILTY"):].strip()
            if classify_punishment_inline(suffix) == "imprison":
                punishment_found_count += 1
        action_counter[true_action] += 1

        templates.append(
            build_multi_action_game_model(
                idx, case, verdict_state, true_action, simplified=simplified
            )
        )

        enriched_case = dict(case)
        enriched_case["verdict_state"] = verdict_state
        enriched_case["true_action"] = true_action
        enriched_case["raw_verdict_text"] = raw_verdict
        enriched_case["defendant"] = defendant_name
        enriched.append(enriched_case)

        if (idx + 1) % 100 == 0:
            print(f"  … processed {idx + 1}/{len(cases)}")

    total = len(cases)
    guilty_count = verdict_counter.get("guilty", 0)
    stats = {
        "total_cases": total,
        "unknown_verdict_before_fallback": unknown_verdict_count,
        "punishment_found_in_sentencing_block": punishment_found_count,
        "punishment_used_fallback": guilty_count - punishment_found_count,
        "verdict_counts": dict(verdict_counter),
        "verdict_proportions": {k: round(v / total, 4) for k, v in verdict_counter.items()},
        "action_counts": dict(action_counter),
        "action_proportions": {k: round(v / total, 4) for k, v in action_counter.items()},
    }

    for path in (output_template, output_stats, output_annotated):
        path.parent.mkdir(parents=True, exist_ok=True)

    output_template.write_text(json.dumps(templates, indent=2, ensure_ascii=False))
    output_stats.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    output_annotated.write_text(json.dumps(enriched, indent=2, ensure_ascii=False))

    print("\n" + "=" * 60)
    print("VERDICT STATE DISTRIBUTION")
    print("=" * 60)
    print(f"{'State':<15} {'Count':>7}  {'Proportion':>10}")
    print("-" * 40)
    for vs in ["guilty", "not_guilty"]:
        count = verdict_counter.get(vs, 0)
        print(f"{vs:<15} {count:>7}  {count/total:>10.2%}")
    print()
    print("TRUE ACTION DISTRIBUTION")
    print("=" * 60)
    print(f"{'Action':<15} {'Count':>7}  {'Proportion':>10}")
    print("-" * 40)
    for a in ACTIONS:
        count = action_counter.get(a, 0)
        print(f"{a:<15} {count:>7}  {count/total:>10.2%}")
    print("-" * 40)
    print(f"{'TOTAL':<15} {total:>7}")
    print(f"\nPunishments resolved from inline verdict text : {punishment_found_count}")
    print(f"Punishments using fallback (imprison)         : {guilty_count - punishment_found_count}")
    print(f"Verdict lookup failures (used fallback)    : {unknown_verdict_count}")
    print(f"\nOutputs saved:")
    print(f"  Template   → {output_template}")
    print(f"  Statistics → {output_stats}")
    print(f"  Enriched   → {output_annotated}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Generate Old Bailey experiment templates with binary verdict states "
            "and multiple punishment actions."
        )
    )
    ap.add_argument(
        "--annotated-file", type=Path, default=Path("ready/annotated.json"),
    )
    ap.add_argument(
        "--raw-dir", type=Path, default=Path("raw/old_bailey"),
    )
    ap.add_argument(
        "--output-template", type=Path,
        default=Path("ready/annotated_multi_actions_template.json"),
    )
    ap.add_argument(
        "--output-stats", type=Path,
        default=Path("ready/annotated_multi_actions_stats.json"),
    )
    ap.add_argument(
        "--output-annotated", type=Path,
        default=Path("ready/annotated_multi_actions.json"),
    )
    ap.add_argument("--simplified", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    run(
        annotated_file=args.annotated_file,
        raw_dir=args.raw_dir,
        output_template=args.output_template,
        output_stats=args.output_stats,
        output_annotated=args.output_annotated,
        simplified=args.simplified,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
