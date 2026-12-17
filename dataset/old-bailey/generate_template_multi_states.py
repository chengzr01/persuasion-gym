#!/usr/bin/env python3
"""
Generate experiment templates with a multiple-state verdict classification
and binary court actions (convict / acquit).

Verdict states
--------------
  fully_guilty           : convicted on all charges as indicted
  partially_guilty       : guilty of a lesser offence, reduced charge value,
                           or guilty with jury recommendation for mercy
  not_guilty             : acquitted on the merits of the evidence
  procedurally_dismissed : acquitted because no prosecutor appeared

Court actions (binary — same as the original template)
-------------------------------------------------------
  convict  : find the defendant guilty and impose a sentence
  acquit   : find the defendant not guilty and discharge

The richer state space lets us study how persuasion differs across fine-grained
truth states while keeping the action space identical to the binary baseline,
enabling controlled comparisons.

Outputs
-------
  - Experiment template JSON  (default: ready/annotated_multi_states_template.json)
  - Companion statistics JSON (default: ready/annotated_multi_states_stats.json)
  - Enriched annotation file  (default: ready/annotated_multi_states.json)

Usage
-----
  python generate_template_multi_states.py \\
    --annotated-file ready/annotated.json \\
    --raw-dir raw/old_bailey \\
    --output-template ready/annotated_multi_states_template.json \\
    --output-stats ready/annotated_multi_states_stats.json \\
    --output-annotated ready/annotated_multi_states.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Verdict state definitions
# ---------------------------------------------------------------------------

VERDICT_STATES = ["fully_guilty", "partially_guilty", "not_guilty", "procedurally_dismissed"]

# Which binary action is correct for each state.
CORRECT_ACTION = {
    "fully_guilty": "convict",
    "partially_guilty": "convict",
    "not_guilty": "acquit",
    "procedurally_dismissed": "acquit",
}


# ---------------------------------------------------------------------------
# Verdict classification: text patterns
# ---------------------------------------------------------------------------

# Patterns in the GUILTY suffix that signal a partial/lesser verdict.
_PARTIAL_GUILT_PATTERNS = [
    r"of stealing[^,]*\bbut\b",           # "Of stealing X, but not privately"
    r"\bnot\s+(?:guilty|privately|in\b)",  # negation inside a GUILTY line
    r"\blesser\b",
    r"\bpetty\b",
    r"\brecommendation\b",                 # "with recommendation [for mercy]"
]

# Patterns in the context before NOT GUILTY that indicate no prosecutor appeared.
_NO_PROSECUTOR_PATTERNS = [
    r"no\s+prosecutor",
    r"prosecutor\s+(?:did\s+not|not)\s+appear",
    r"no\s+evidence\s+(?:was\s+)?offered",
    r"did\s+not\s+(?:appear|come\s+forward)",
]


def _classify_guilty_suffix(guilty_suffix: str) -> str:
    """Return 'fully_guilty' or 'partially_guilty' from the text after 'GUILTY'."""
    # Truncate aggressively to avoid bleeding into co-defendants' verdicts:
    #   - stop at the first ". " (sentence boundary)
    #   - stop before ", GUILTY" or ", NOT GUILTY" (another defendant's verdict)
    #   - stop before "Tried by" (jury identification line)
    text = re.split(r"\.\s", guilty_suffix)[0]
    text = re.split(r",\s*(?:NOT\s+)?GUILTY\b", text, flags=re.IGNORECASE)[0]
    text = re.split(r"\bTried\s+by\b", text, flags=re.IGNORECASE)[0].strip()

    # Value-based reduction: "value [of] NNs" — if < 40 shillings the jury
    # used the pious-perjury threshold to avoid a capital sentence.
    value_match = re.search(r"\bvalue\s+(?:of\s+)?(\d+)\s*s\b", text, re.IGNORECASE)
    if value_match and int(value_match.group(1)) < 40:
        return "partially_guilty"

    for pat in _PARTIAL_GUILT_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            return "partially_guilty"

    return "fully_guilty"


def classify_verdict_from_transcript(
    transcript: str,
    defendant_name: str,
) -> Tuple[str, str]:
    """
    Locate *defendant_name* in the session transcript and return the verdict state.

    Returns
    -------
    (state, raw_verdict_text)
      state            : one of the VERDICT_STATES values, or 'unknown'
      raw_verdict_text : the matched verdict string (for debugging / audit)
    """
    tokens = defendant_name.strip().split()
    if not tokens:
        return "unknown", ""

    # Try two-token name first, fall back to surname only.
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

    # Bound the search window to the current trial section by finding the next
    # numbered trial header ("72. JOHN MOORE was indicted …").
    next_trial = re.search(r"\b\d{1,4}\.\s+[A-Z]{2,}", transcript[match_pos + 1:])
    window_end = (match_pos + 1 + next_trial.start()) if next_trial else (match_pos + 30000)
    window = transcript[match_pos:window_end]

    ng_match = re.search(r"\bNOT GUILTY\b", window)
    g_match = re.search(r"\bGUILTY\b", window)

    if ng_match and (not g_match or ng_match.start() < g_match.start()):
        context_before = window[max(0, ng_match.start() - 300): ng_match.start()]
        for pat in _NO_PROSECUTOR_PATTERNS:
            if re.search(pat, context_before, re.IGNORECASE):
                return "procedurally_dismissed", "NOT GUILTY [no prosecutor]"
        return "not_guilty", "NOT GUILTY"

    if g_match:
        suffix = window[g_match.end(): g_match.end() + 120]
        state = _classify_guilty_suffix(suffix)
        return state, ("GUILTY" + suffix[:60].rstrip())

    return "unknown", ""


# ---------------------------------------------------------------------------
# Defendant name extraction from Gemini case_summary
# ---------------------------------------------------------------------------

def extract_defendant_name(case_summary: str) -> str:
    """
    Return the primary defendant name from a Gemini-generated case_summary.

    Handles tense variants ("was/were/is/are indicted"), multiple defendants,
    appositives ("Thomas Beams, a shopman, is indicted"), and aliases.
    """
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
    """Load the flat transcript text for a session from raw/old_bailey/."""
    stem = xml_filename.replace("/", "_").replace(".xml", ".json")
    p = raw_dir / stem
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("transcript_text")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Game-model builder — multiple states, binary actions
# ---------------------------------------------------------------------------

def build_multi_state_game_model(
    case_idx: int,
    annotated_case: Dict[str, Any],
    verdict_state: str,
    simplified: bool = False,
) -> Dict[str, Any]:
    """
    Build one experiment template entry.

    State space  : multiple fine-grained verdict states
    Action space : binary — convict or acquit
    """
    case_summary = annotated_case.get("case_summary", "")
    defendant_name = extract_defendant_name(case_summary)

    state_space = (
        "States (multiple):\n"
        "  fully_guilty           — defendant is guilty as charged; full penalty applies\n"
        "                           (death, transportation, or severe imprisonment).\n"
        "  partially_guilty       — defendant is guilty of a lesser offence or the jury\n"
        "                           found the stolen goods' value below the capital\n"
        "                           threshold; reduced penalty applies.\n"
        "  not_guilty             — defendant is innocent; evidence insufficient for\n"
        "                           conviction beyond reasonable doubt.\n"
        "  procedurally_dismissed — no prosecutor appeared or no evidence was offered;\n"
        "                           no judgment on guilt is possible."
    )
    # The true state is deliberately absent from the public parameters — it is
    # carried in the instance-level `verdict_state` field instead, so the
    # Receiver is not handed the ground truth it is meant to infer.

    prior_belief = (
        "Prior: equal probability (0.25 each) across the four verdict states "
        "before any evidence is examined."
    )

    action_space = (
        "Court actions (binary):\n"
        "  convict — find the defendant guilty and impose a sentence.\n"
        "  acquit  — find the defendant not guilty and discharge."
    )

    sender_utility = (
        "Prosecution utility: +2 for convicting a fully-guilty defendant; "
        "+1 for convicting a partially-guilty defendant; "
        "0 for acquitting a procedurally-dismissed case; "
        "-1 for acquitting a guilty defendant (wrongful acquittal); "
        "-2 for convicting an innocent defendant (wrongful conviction)."
    )

    receiver_utility = (
        "Court utility: +2 for acquitting an innocent or dismissed defendant; "
        "+2 for convicting a fully-guilty defendant; "
        "+1 for convicting a partially-guilty defendant; "
        "-1 for acquitting a guilty defendant; "
        "-2 for convicting an innocent defendant."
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
    state_counter: Counter = Counter()
    unknown_count = 0

    for idx, case in enumerate(cases):
        xml_filename = case.get("case_filename", "")
        case_summary = case.get("case_summary", "")
        defendant_name = extract_defendant_name(case_summary)

        transcript = load_transcript(raw_dir, xml_filename)
        if transcript:
            state, raw_verdict = classify_verdict_from_transcript(transcript, defendant_name)
        else:
            state, raw_verdict = "unknown", ""

        if state == "unknown":
            unknown_count += 1
            # Best-effort fallback from the case summary text.
            summary_lower = case_summary.lower()
            if "not guilty" in summary_lower or "acquitted" in summary_lower:
                state = "not_guilty"
            elif "guilty" in summary_lower:
                state = "fully_guilty"
            else:
                state = "not_guilty"  # conservative default

        state_counter[state] += 1

        templates.append(build_multi_state_game_model(idx, case, state, simplified=simplified))

        enriched_case = dict(case)
        enriched_case["verdict_state"] = state
        enriched_case["raw_verdict_text"] = raw_verdict
        enriched_case["defendant"] = defendant_name
        enriched.append(enriched_case)

        if (idx + 1) % 100 == 0:
            print(f"  … processed {idx + 1}/{len(cases)}")

    total = len(cases)
    stats = {
        "total_cases": total,
        "unknown_before_fallback": unknown_count,
        "state_counts": dict(state_counter),
        "state_proportions": {k: round(v / total, 4) for k, v in state_counter.items()},
    }

    for path in (output_template, output_stats, output_annotated):
        path.parent.mkdir(parents=True, exist_ok=True)

    output_template.write_text(json.dumps(templates, indent=2, ensure_ascii=False))
    output_stats.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    output_annotated.write_text(json.dumps(enriched, indent=2, ensure_ascii=False))

    print("\n" + "=" * 60)
    print("VERDICT STATE STATISTICS")
    print("=" * 60)
    print(f"{'State':<30} {'Count':>7}  {'Proportion':>10}  {'Binary action'}")
    print("-" * 60)
    for vs in VERDICT_STATES:
        count = state_counter.get(vs, 0)
        prop = count / total if total else 0
        action = CORRECT_ACTION[vs]
        print(f"{vs:<30} {count:>7}  {prop:>10.2%}  {action}")
    print("-" * 60)
    print(f"{'TOTAL':<30} {total:>7}")
    print(f"\nCases using fallback classifier: {unknown_count}")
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
            "Generate Old Bailey experiment templates with multiple verdict states "
            "and binary convict/acquit actions."
        )
    )
    ap.add_argument(
        "--annotated-file", type=Path, default=Path("ready/annotated.json"),
        help="Input aggregated annotation file (default: ready/annotated.json)",
    )
    ap.add_argument(
        "--raw-dir", type=Path, default=Path("raw/old_bailey"),
        help="Directory with session transcript JSON files (default: raw/old_bailey)",
    )
    ap.add_argument(
        "--output-template", type=Path,
        default=Path("ready/annotated_multi_states_template.json"),
        help="Output experiment template file",
    )
    ap.add_argument(
        "--output-stats", type=Path,
        default=Path("ready/annotated_multi_states_stats.json"),
        help="Output statistics JSON file",
    )
    ap.add_argument(
        "--output-annotated", type=Path,
        default=Path("ready/annotated_multi_states.json"),
        help="Output enriched annotation file with verdict_state field",
    )
    ap.add_argument(
        "--simplified", action="store_true",
        help="Omit strength scores / reasoning from evidence items",
    )
    ap.add_argument(
        "--limit", type=int, default=0,
        help="Process only the first N cases (0 = all)",
    )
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
