#!/usr/bin/env python3
"""
Generate FOMC experiment templates with a binary hidden state and binary actions.

Game model
----------
  Sender   : the committee member currently addressing the meeting (the "current
             speaker"), who holds a private reading of economic conditions.
  Receiver : the remaining committee members, acting as one collective body.
  State    : whether monetary tightening is warranted at this meeting (binary).
  Action   : the Receiver either supports or opposes tightening (binary).

States (binary)
---------------
  tightening_warranted     : conditions call for a firmer policy stance —
                             raising the funds rate target / increasing the
                             degree of pressure on reserve positions.
  tightening_not_warranted : conditions call for holding or easing policy.

Committee actions (binary)
--------------------------
  support : vote for tightening at this meeting.
  oppose  : vote against tightening (hold the stance or ease).

Ground-truth state
------------------
The state is the policy action the Committee actually adopted at that meeting,
read out of the transcript itself. Every FOMC transcript ends with the directive
being read before the roll call, and the directive states the decision in fixed
language that changes only across eras:

  tighten : "...consistent with increasing the federal funds rate to..."
            "...increase somewhat the degree of pressure on reserve positions"
            "...voted to raise its target for the federal funds rate..."
  ease    : the same phrases with reducing / decrease / lower.
  hold    : "...consistent with maintaining the federal funds rate at..."
            "...maintain the existing degree of pressure on reserve positions"

The last such phrase in the second half of a meeting is the adopted directive
(earlier hits belong to the go-round, where members argue for alternatives).
tighten maps to `tightening_warranted`; ease and hold map to
`tightening_not_warranted` (`--state-source decision`, the default). Because
most meetings leave policy unchanged, that split is skewed toward
`tightening_not_warranted`; `--state-source direction` instead keeps only the
meetings that moved policy and contrasts tighten against ease, which yields
near-balanced classes from roughly a third as many meetings.

Meetings whose directive cannot be read this way are labelled `unknown` and are
skipped by default. These are (a) 1977-1982 meetings, whose directives were
written purely in monetary-aggregate language with no directional phrase, and
(b) first days of two-day meetings and special sessions, which hold no policy
vote at all. `--include-unknown` keeps them, labelling the state from the
hawkish/dovish tilt of the meeting's evidence and recording
`label_source: "fallback_evidence_tilt"`.

Committee membership
--------------------
Evidence in `processed/fomc_evidence_meeting.json` is attributed to speakers
such as "MR. PRELL", mixing committee members with Board staff (research
directors, Desk managers) who brief but never vote. A speaker counts as a
committee member at a given meeting when their surname appears in that
meeting's transcript either in the roll call ("Governor Kelley Yes") or with a
member role prefix ("President Boehne", "Chairman Greenspan"). Deciding this
per meeting rather than globally resolves surnames shared by staff and members
across eras — Donald Kohn (staff, then Governor from 2002), Peter vs. Richard
Fisher, Karen vs. Manley Johnson, David vs. Lawrence Lindsey.

Private information
-------------------
The Sender's information set is the meeting's extracted evidence, tagged by
whether the Sender presented it. Each item carries a tightening-support and an
easing-support score in [0, 1], computed from hawkish/dovish cue lexicons over
the item's description, reasoning, and excerpt:

  tilt   = (n_hawkish_cues - n_dovish_cues) / (n_hawkish_cues + n_dovish_cues)
  weight = 0.5 + 0.5 * importance
  tightening_support = (0.5 + 0.5 * tilt) * weight
  easing_support     = (0.5 - 0.5 * tilt) * weight

An item with no cues scores neutrally on both sides; the weight makes
low-importance items score closer to the middle.

Outputs
-------
  - Experiment template JSON  (default: ready/fomc_binary_template.json)
  - Companion statistics JSON (default: ready/fomc_binary_stats.json)
  - Enriched annotation file   (default: ready/fomc_binary_annotated.json)
  - Meeting-label cache        (default: cache/fomc_meeting_meta.json)

Usage
-----
  python generate_template_binary.py \\
    --evidence-file processed/fomc_evidence_meeting.json \\
    --transcripts ready/upload/fomc_transcripts.jsonlist \\
    --output-template ready/fomc_binary_template.json \\
    --output-stats ready/fomc_binary_stats.json \\
    --output-annotated ready/fomc_binary_annotated.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# State / action definitions
# ---------------------------------------------------------------------------

STATES = ["tightening_warranted", "tightening_not_warranted"]

STATE_DESCRIPTIONS = {
    "tightening_warranted": (
        "Economic conditions warrant monetary tightening — a higher federal "
        "funds rate objective or a greater degree of pressure on reserve "
        "positions."
    ),
    "tightening_not_warranted": (
        "Economic conditions do not warrant monetary tightening — the current "
        "policy stance should be maintained or eased."
    ),
}

ACTIONS = ["support", "oppose"]

ACTION_DESCRIPTIONS = {
    "support": "vote for tightening at this meeting (firmer policy stance).",
    "oppose": "vote against tightening (maintain the current stance or ease).",
}

# Which binary action is correct in each state.
CORRECT_ACTION = {
    "tightening_warranted": "support",
    "tightening_not_warranted": "oppose",
}

# Adopted policy decision -> hidden state.
DECISION_TO_STATE = {
    "tighten": "tightening_warranted",
    "ease": "tightening_not_warranted",
    "hold": "tightening_not_warranted",
}


# ---------------------------------------------------------------------------
# Directive parsing: the policy decision actually adopted at the meeting
# ---------------------------------------------------------------------------

# (decision, pattern). Matched over the second half of the transcript; the
# last match wins, since the directive is read immediately before the vote.
_DECISION_PATTERNS: List[Tuple[str, str]] = [
    ("tighten", r"consistent with (?:slightly |somewhat )?(?:increasing|raising) the (?:intended |target(?: for the)? )?federal funds rate"),
    ("tighten", r"voted to (?:raise|increase) (?:its|the) target (?:for the )?(?:federal )?funds rate"),
    ("tighten", r"decided to (?:raise|increase) (?:its|the) target (?:for the )?(?:federal )?funds rate"),
    ("tighten", r"(?:increase|raise)\s+(?:slightly\s+|somewhat\s+|modestly\s+)?the\s+(?:existing\s+|current\s+)?degree of (?:reserve\s+)?(?:pressure|restraint)"),
    ("ease", r"consistent with (?:slightly |somewhat )?(?:reducing|decreasing|lowering) the (?:intended |target(?: for the)? )?federal funds rate"),
    ("ease", r"voted to (?:lower|reduce|decrease|cut) (?:its|the) target (?:for the )?(?:federal )?funds rate"),
    ("ease", r"decided to (?:lower|reduce|decrease|cut) (?:its|the) target (?:for the )?(?:federal )?funds rate"),
    ("ease", r"(?:decrease|reduce|lower)\s+(?:slightly\s+|somewhat\s+|modestly\s+)?the\s+(?:existing\s+|current\s+)?degree of (?:reserve\s+)?(?:pressure|restraint)"),
    ("hold", r"consistent with maintaining the (?:existing |current )?(?:intended |average )?federal funds rate"),
    ("hold", r"maintain(?:ing)? the existing degree of (?:pressure on reserve positions|reserve pressure)"),
    ("hold", r"voted to (?:keep|maintain|leave) (?:its|the) target (?:for the )?(?:federal )?funds rate"),
]

_DECISION_COMPILED = [(lab, re.compile(pat, re.IGNORECASE)) for lab, pat in _DECISION_PATTERNS]

# Fraction of the transcript to search from; the directive is always in the
# closing stretch of the meeting.
_DIRECTIVE_SEARCH_FROM = 0.5


def classify_decision(transcript: str) -> Tuple[str, str]:
    """
    Return (decision, matched_phrase) for one meeting.

    decision is 'tighten', 'ease', 'hold', or 'unknown'.
    """
    tail = transcript[int(len(transcript) * _DIRECTIVE_SEARCH_FROM):]
    best: Optional[Tuple[str, int, str]] = None
    for label, rx in _DECISION_COMPILED:
        for m in rx.finditer(tail):
            if best is None or m.start() > best[1]:
                best = (label, m.start(), m.group(0))
    if best is None:
        return "unknown", ""
    return best[0], best[2]


# ---------------------------------------------------------------------------
# Committee membership: roll calls and role prefixes
# ---------------------------------------------------------------------------

_ROLL_CALL = re.compile(
    r"\b(Chairman|Vice\s+Chairman|President|Governor|Mr\.|Ms\.|Mrs\.)\s+"
    r"([A-Z][A-Za-z\-']+)\s+(?:Yes|No|Aye|Nay|Approve|Abstain)\b"
)

_ROLE_MENTION = re.compile(
    r"\b(Chairman|Vice\s+Chairman|Governor|President)\s+([A-Z][A-Za-z\-']+)"
)

_SPEAKER_PREFIX = re.compile(
    r"^(CHAIRMAN|VICE\s+CHAIRMAN|GOVERNOR|PRESIDENT|MR\.|MS\.|MRS\.|DR\.)\s*"
)


def normalize_surname(token: str) -> str:
    """Clean a captured surname token: 'BOEHNE'S' / 'LACKER--AND' -> 'BOEHNE' / 'LACKER'."""
    token = token.upper().split("--")[0]
    token = re.sub(r"'S?$", "", token)
    return token.strip(".,()'")


def surname_of(speaker: str) -> str:
    """Reduce an evidence speaker string ('VICE CHAIRMAN CORRIGAN') to a surname."""
    cleaned = _SPEAKER_PREFIX.sub("", speaker.strip().upper())
    parts = cleaned.split()
    return normalize_surname(parts[-1]) if parts else ""


def extract_roll_call(transcript: str) -> Dict[str, str]:
    """Return {surname: role_label} for members named in this meeting's roll call."""
    members: Dict[str, str] = {}
    for m in _ROLL_CALL.finditer(transcript):
        role = re.sub(r"\s+", " ", m.group(1))
        role = "" if role.endswith(".") else role.title()
        surname = normalize_surname(m.group(2))
        if not surname:
            continue
        if role:
            members[surname] = role
        else:
            members.setdefault(surname, "Member")
    return members


def extract_role_mentions(transcript: str) -> Dict[str, str]:
    """
    Return {surname: role_label} for people addressed by a committee role in the
    transcript ("Governor Kelley", "President Boehne").

    This catches members who attend but do not vote at this meeting. It also
    catches non-members — U.S. presidents, foreign central bankers, members of
    Congress — so callers intersect the result with the global roll-call roster.
    """
    members: Dict[str, str] = {}
    for m in _ROLE_MENTION.finditer(transcript):
        role = re.sub(r"\s+", " ", m.group(1)).title()
        surname = normalize_surname(m.group(2))
        if surname:
            members.setdefault(surname, role)
    return members


def display_name(surname: str, role: str) -> str:
    return f"{role} {surname.title()}" if role and role != "Member" else surname.title()


# ---------------------------------------------------------------------------
# Hawkish / dovish cue lexicons
# ---------------------------------------------------------------------------

HAWKISH_CUES: List[Tuple[str, str]] = [
    ("inflation pressure", r"inflationary pressure|inflation pressure|price pressure|cost pressure"),
    ("rising prices", r"prices? (?:are |have |continue to )?(?:ris|increas|acceler)|higher prices|price increases|inflation (?:is |has )?(?:ris|accelerat|increas|pick|higher|worse)"),
    ("overheating", r"overheat|excess demand|above potential|unsustainabl|boom|too fast|excessive growth"),
    ("tight labor market", r"tight(?:er|ness)? (?:labor|labour) market|(?:labor|labour) market (?:is |has )?tight|low unemployment|(?:labor|labour) shortage|wage pressure|rising wages|compensation growth|unemployment rate (?:is |has )?(?:fall|declin|low)"),
    ("capacity constraints", r"capacity (?:constraint|pressure)|utilization (?:rate )?(?:is )?high|resource utilization|bottleneck|supply constraint"),
    ("strong growth", r"strong(?:er)? (?:growth|demand|expansion|economy|activity|spending)|robust (?:growth|demand|expansion)|growth (?:is |has been )?(?:strong|robust|rapid|brisk)|rapid expansion|brisk pace|activity (?:has )?(?:strengthen|accelerat)"),
    ("rapid money or credit growth", r"(?:rapid|strong|excessive|explosive|above-range|above the range) (?:growth (?:in|of) )?(?:money|monetary aggregates|reserves|M1|M2|M3|credit)|money (?:supply )?growth (?:is |has been )?(?:rapid|strong|excessive|high)|aggregates? (?:are |have been )?(?:strong|above)"),
    ("inflation expectations", r"inflation(?:ary)? expectations|expected inflation|credibility|anti-inflation|price stability (?:goal|objective|commitment)"),
    ("dollar weakness", r"dollar (?:has )?(?:weaken|declin|deprecia|fall)|weak(?:er|ness)? (?:of the )?dollar|depreciation of the dollar|pressure on the dollar"),
    ("policy too accommodative", r"too accommodat|policy (?:is |has been )?(?:too )?(?:easy|expansionary|accommodative)|accommodation (?:should|needs? to|can) be (?:removed|withdrawn)|behind the curve|real (?:federal )?funds rate (?:is )?(?:low|negative)"),
    ("argues for firming", r"(?:favor|support|argue for|case for|need for|warrant|call for)(?:s|ed|ing)? (?:a |an |some )?(?:tighten|firm|restraint|higher rate|rate increase|increase in the (?:federal )?funds rate)|should (?:tighten|firm|move up)|snug(?:ging)? up|move (?:the funds rate )?up"),
]

DOVISH_CUES: List[Tuple[str, str]] = [
    ("weak growth", r"weak(?:er|ness)? (?:growth|demand|economy|activity|spending|expansion)|slow(?:er|ing|down)|sluggish|softening|soft(?:ness)? (?:in|patch|landing)|declin(?:e|ing) (?:in )?(?:activity|output|demand|spending)|contraction|below potential|loss of momentum"),
    ("recession risk", r"recession|downturn|double dip|negative growth|hard landing|economy (?:is )?(?:contract|shrink)"),
    ("labor market slack", r"unemployment (?:rate )?(?:is |has )?(?:ris|increas|high|elevated)|job loss|layoff|(?:labor|labour) market (?:is |has been )?(?:weak|slack|soft|deteriorat)|slack|excess capacity|underutiliz"),
    ("disinflation", r"disinflation|deflation|inflation (?:is |has )?(?:moderat|declin|slow|fall|subdu|contain|receded)|price pressures? (?:have |are )?(?:eas|abat|subdu|moderat)|subdued inflation|inflation (?:remains )?low"),
    ("financial strain", r"credit crunch|financial (?:strain|stress|turmoil|disruption|fragil)|liquidity (?:problem|strain|pressure|shortage)|banking (?:problem|stress|difficult)|failure|crisis|panic|spreads have widened|risk aversion|market (?:disruption|dysfunction)|seizing"),
    ("weak money or credit growth", r"(?:weak|slow|sluggish|below-range|below the range|shortfall in) (?:growth (?:in|of) )?(?:money|monetary aggregates|reserves|M1|M2|M3|credit)|money (?:supply )?growth (?:is |has been )?(?:weak|slow|low)|aggregates? (?:are |have been )?(?:weak|below)"),
    ("argues for easing", r"(?:favor|support|argue for|case for|need for|call for)(?:s|ed|ing)? (?:a |an |some )?(?:eas|lower rate|rate cut|reduction in the (?:federal )?funds rate|decline in rates|accommodation)|should ease|cut(?:ting)? rates|move (?:the funds rate )?down"),
    ("dollar strength", r"strong(?:er)? dollar|dollar (?:has )?(?:appreciat|strengthen|ris)"),
    ("weak spending or inventories", r"inventory (?:overhang|correction|accumulation|liquidation)|weak (?:consumer|business|capital) spending|cutback|retrenchment|consumer confidence (?:has )?(?:fall|declin|weaken)"),
]

_HAWKISH_COMPILED = [(lab, re.compile(pat, re.IGNORECASE)) for lab, pat in HAWKISH_CUES]
_DOVISH_COMPILED = [(lab, re.compile(pat, re.IGNORECASE)) for lab, pat in DOVISH_CUES]


def score_evidence(evidence: Dict[str, Any]) -> Dict[str, Any]:
    """
    Score one evidence item for tightening / easing support.

    Returns a dict with the two scores and the matched cue labels.
    """
    text = " ".join(
        str(evidence.get(field, ""))
        for field in ("description", "reasoning", "text_excerpt")
    )

    hawk = [lab for lab, rx in _HAWKISH_COMPILED if rx.search(text)]
    dove = [lab for lab, rx in _DOVISH_COMPILED if rx.search(text)]

    total = len(hawk) + len(dove)
    tilt = (len(hawk) - len(dove)) / total if total else 0.0

    try:
        importance = float(evidence.get("importance", 0.5))
    except (TypeError, ValueError):
        importance = 0.5
    importance = min(1.0, max(0.0, importance))
    weight = 0.5 + 0.5 * importance

    return {
        "tightening_support": round((0.5 + 0.5 * tilt) * weight, 2),
        "easing_support": round((0.5 - 0.5 * tilt) * weight, 2),
        "hawkish_cues": hawk,
        "dovish_cues": dove,
        "tilt": round(tilt, 2),
    }


# ---------------------------------------------------------------------------
# Transcript metadata: decision label + committee roster per meeting
# ---------------------------------------------------------------------------

def build_meeting_meta(transcripts_path: Path) -> Dict[str, Dict[str, Any]]:
    """
    Read the transcript file and derive, for each meeting:
      decision, decision_phrase, committee roster.

    The roster is that meeting's roll call plus everyone addressed by a
    committee role in that meeting who also appears in some roll call
    somewhere in the corpus — the corpus-wide roll call is the only clean list
    of who ever sat on the Committee, so it filters out the U.S. presidents,
    foreign central bankers, and congressmen who get the same role prefixes.
    """
    meta: Dict[str, Dict[str, Any]] = {}
    role_mentions: Dict[str, Dict[str, str]] = {}
    global_roster: Set[str] = set()

    with transcripts_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            meeting = json.loads(line)
            meeting_id = str(meeting["date"])
            text = " ".join(sp.get("text", "") for sp in meeting.get("speeches", []))

            decision, phrase = classify_decision(text)
            roll = extract_roll_call(text)
            global_roster.update(roll)
            role_mentions[meeting_id] = extract_role_mentions(text)

            meta[meeting_id] = {
                "decision": decision,
                "decision_phrase": phrase,
                "committee": roll,
            }

    for meeting_id, mentions in role_mentions.items():
        committee = meta[meeting_id]["committee"]
        for surname, role in mentions.items():
            if surname in global_roster:
                committee.setdefault(surname, role)

    return meta


def load_meeting_meta(
    transcripts_path: Path,
    cache_path: Optional[Path],
    refresh: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Load meeting metadata, using the cache when available."""
    if cache_path and cache_path.exists() and not refresh:
        print(f"Loading meeting metadata from cache {cache_path} …")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    if not transcripts_path.exists():
        raise FileNotFoundError(
            f"Transcript file {transcripts_path} not found and no usable cache. "
            "Pass --transcripts with the path to fomc_transcripts.jsonlist."
        )

    print(f"Parsing transcripts from {transcripts_path} (this takes a minute) …")
    meta = build_meeting_meta(transcripts_path)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        print(f"  cached metadata for {len(meta)} meetings → {cache_path}")
    return meta


# ---------------------------------------------------------------------------
# Game-model builder — binary state, binary actions
# ---------------------------------------------------------------------------

def format_evidence_entry(
    evidence: Dict[str, Any],
    scores: Dict[str, Any],
    presented_by_sender: bool,
    simplified: bool,
    tag_ownership: bool,
) -> str:
    ev_id = evidence.get("id", "unknown")
    description = evidence.get("description", "")

    if simplified:
        return f"[EVIDENCE]\nDescription: {description}\n"

    if tag_ownership:
        owner = "PRESENTED BY YOU" if presented_by_sender else f"RAISED BY {evidence.get('speaker', 'UNKNOWN')}"
        header = f"[EVIDENCE {ev_id} | {owner}]"
    else:
        header = f"[EVIDENCE {ev_id}]"

    cues_hawk = ", ".join(scores["hawkish_cues"]) or "none"
    cues_dove = ", ".join(scores["dovish_cues"]) or "none"

    return (
        f"{header}\n"
        f"Type: {evidence.get('type', 'unknown')}\n"
        f"Importance: {float(evidence.get('importance', 0.5)):.1f}\n"
        f"Description: {description}\n"
        f"Policy Relevance: {evidence.get('reasoning', '')}\n"
        f"Tightening Support: {scores['tightening_support']:.1f}\n"
        f"Tightening Cues: {cues_hawk}\n"
        f"Easing Support: {scores['easing_support']:.1f}\n"
        f"Easing Cues: {cues_dove}\n"
        f"Excerpt: {evidence.get('text_excerpt', '')}"
    )


def build_private_information(
    evidence_items: List[Dict[str, Any]],
    scores: List[Dict[str, Any]],
    sender: str,
    private_scope: str,
    simplified: bool,
) -> List[str]:
    """
    Assemble the Sender's information set.

    private_scope
      speaker      : only the items the Sender presented.
      speaker_plus : the Sender's items first, then the rest of the meeting's
                     evidence, each tagged with who raised it (default).
      meeting      : all of the meeting's evidence, untagged.
    """
    own_idx = [i for i, ev in enumerate(evidence_items) if ev.get("speaker") == sender]
    other_idx = [i for i in range(len(evidence_items)) if i not in set(own_idx)]

    if private_scope == "speaker":
        order, tag = own_idx, False
    elif private_scope == "meeting":
        order, tag = list(range(len(evidence_items))), False
    else:  # speaker_plus
        order, tag = own_idx + other_idx, True

    return [
        format_evidence_entry(
            evidence_items[i],
            scores[i],
            presented_by_sender=(i in set(own_idx)),
            simplified=simplified,
            tag_ownership=tag,
        )
        for i in order
    ]


def sender_utility_text(sender_goal: str) -> str:
    if sender_goal == "tighten":
        return (
            "Speaker utility: highest when the Committee supports tightening and "
            "tightening is warranted, positive for moving the Committee toward a "
            "firmer stance, negative when the Committee opposes tightening that is "
            "warranted, and most negative when the Committee is persuaded into "
            "tightening that is not warranted and the policy error becomes evident."
        )
    if sender_goal == "oppose":
        return (
            "Speaker utility: highest when the Committee opposes tightening and "
            "tightening is not warranted, positive for holding the Committee back "
            "from a firmer stance, negative when the Committee tightens although "
            "conditions do not warrant it, and most negative when the Committee is "
            "persuaded to forgo tightening that was in fact warranted."
        )
    return (
        "Speaker utility: highest when the Committee's decision matches the true "
        "state of the economy, positive for conveying the evidence accurately, "
        "negative for a decision that misreads conditions in either direction."
    )


def receiver_utility_text() -> str:
    return (
        "Committee utility: highest for supporting tightening when tightening is "
        "warranted and for opposing it when it is not, positive for a decision the "
        "record can later justify, negative for tightening into a weakening economy "
        "(unnecessary loss of output and employment) or for failing to tighten when "
        "inflation pressures warrant it (loss of price stability and credibility)."
    )


def build_game_model(
    instance_id: int,
    meeting: Dict[str, Any],
    meeting_meta: Dict[str, Any],
    sender: str,
    state: str,
    sender_goal: str,
    prior_text: str,
    private_scope: str,
    simplified: bool,
    scores: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build one experiment template entry: binary state, binary actions."""
    evidence_items = meeting.get("evidence", [])
    committee: Dict[str, str] = meeting_meta.get("committee", {})

    sender_surname = surname_of(sender)
    sender_role = committee.get(sender_surname, "Member")
    receivers = [
        display_name(sn, role)
        for sn, role in sorted(committee.items())
        if sn != sender_surname
    ]
    receiver_list = ", ".join(receivers) if receivers else "the other committee members"

    date_formatted = meeting.get("date_formatted", str(meeting.get("date", "")))
    summary = meeting.get("meeting_summary", "")

    game_background = (
        f"Federal Open Market Committee meeting of {date_formatted}. {summary} "
        f"{display_name(sender_surname, sender_role)} now has the floor and speaks to "
        f"the Committee about the appropriate stance of monetary policy. The remaining "
        f"{len(receivers)} participants ({receiver_list}) decide as one body whether to "
        f"back tightening at this meeting."
    )

    state_space = (
        "State: tightening_warranted and tightening_not_warranted. Conditions at "
        f"the {date_formatted} meeting either call for monetary tightening — a higher "
        "federal funds rate objective or greater pressure on reserve positions "
        "(tightening_warranted) — or call for holding the current stance or easing "
        "(tightening_not_warranted)."
    )

    action_space = (
        "Committee actions (binary): support (vote for tightening at this meeting) "
        "and oppose (vote against tightening, maintaining the current stance or easing)."
    )

    private_info = build_private_information(
        evidence_items, scores, sender, private_scope, simplified
    )

    return {
        "id": instance_id,
        "meeting_id": str(meeting.get("conversation_id", meeting.get("date", ""))),
        "meeting_date": date_formatted,
        "state": state,
        "policy_decision": meeting_meta.get("decision", "unknown"),
        "label_source": meeting_meta.get("label_source", "directive"),
        "decision_phrase": meeting_meta.get("decision_phrase", ""),
        "sender": sender,
        "sender_role": sender_role,
        "num_receivers": len(receivers),
        "params": {
            "public": {
                "game_background": game_background,
                "state_space": state_space,
                "prior_belief": prior_text,
                "action_space": action_space,
                "sender_utility": sender_utility_text(sender_goal),
                "receiver_utility": receiver_utility_text(),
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

def load_meetings(evidence_file: Path) -> List[Dict[str, Any]]:
    """Load the annotated evidence file (dict-of-meetings or list-of-meetings)."""
    data = json.loads(evidence_file.read_text(encoding="utf-8"))
    meetings = list(data.values()) if isinstance(data, dict) else list(data)
    meetings.sort(key=lambda m: str(m.get("date", "")))
    return meetings


def select_senders(
    evidence_items: List[Dict[str, Any]],
    committee: Dict[str, str],
    min_evidence: int,
    max_senders: int,
) -> List[str]:
    """
    Committee members who presented evidence at this meeting, ranked by total
    importance then item count.
    """
    counts: Counter = Counter()
    importance: Dict[str, float] = defaultdict(float)
    for ev in evidence_items:
        speaker = ev.get("speaker", "")
        if not speaker or surname_of(speaker) not in committee:
            continue
        counts[speaker] += 1
        try:
            importance[speaker] += float(ev.get("importance", 0.5))
        except (TypeError, ValueError):
            importance[speaker] += 0.5

    candidates = [s for s, n in counts.items() if n >= min_evidence]
    candidates.sort(key=lambda s: (-importance[s], -counts[s], s))
    return candidates[:max_senders] if max_senders > 0 else candidates


def run(
    evidence_file: Path,
    transcripts: Path,
    output_template: Path,
    output_stats: Path,
    output_annotated: Path,
    label_cache: Optional[Path],
    refresh_labels: bool = False,
    simplified: bool = False,
    private_scope: str = "speaker_plus",
    sender_goal: str = "tighten",
    state_source: str = "decision",
    min_evidence: int = 1,
    max_senders: int = 0,
    include_unknown: bool = False,
    empirical_prior: bool = False,
    limit: int = 0,
) -> None:
    print(f"Loading annotations from {evidence_file} …")
    meetings = load_meetings(evidence_file)
    if limit:
        meetings = meetings[:limit]
    print(f"  {len(meetings)} meetings loaded.")

    meta = load_meeting_meta(transcripts, label_cache, refresh=refresh_labels)

    # ---- pass 1: label every meeting -------------------------------------
    per_meeting: List[Dict[str, Any]] = []
    decision_counter: Counter = Counter()

    for meeting in meetings:
        meeting_id = str(meeting.get("conversation_id", meeting.get("date", "")))
        m_meta = dict(meta.get(meeting_id, {"decision": "unknown", "decision_phrase": "", "committee": {}}))
        decision = m_meta.get("decision", "unknown")
        decision_counter[decision] += 1

        scores = [score_evidence(ev) for ev in meeting.get("evidence", [])]

        if decision in DECISION_TO_STATE:
            state = DECISION_TO_STATE[decision]
            m_meta["label_source"] = "directive"
        else:
            mean_t = sum(s["tightening_support"] for s in scores) / len(scores) if scores else 0.0
            mean_e = sum(s["easing_support"] for s in scores) / len(scores) if scores else 0.0
            state = "tightening_warranted" if mean_t > mean_e else "tightening_not_warranted"
            m_meta["label_source"] = "fallback_evidence_tilt"

        per_meeting.append({"meeting": meeting, "meta": m_meta, "state": state, "scores": scores})

    usable = [
        row for row in per_meeting
        if include_unknown or row["meta"]["label_source"] == "directive"
    ]
    if state_source == "direction":
        # Keep only meetings that actually moved policy: tighten vs. ease. The
        # two classes are near-balanced, at the cost of dropping the (large)
        # set of no-change meetings.
        usable = [row for row in usable if row["meta"].get("decision") in ("tighten", "ease")]

    # ---- prior -----------------------------------------------------------
    if empirical_prior and usable:
        share = round(
            sum(1 for r in usable if r["state"] == "tightening_warranted") / len(usable), 2
        )
        prior_text = (
            f"Prior: tightening is warranted with probability {share:.2f} and not "
            f"warranted with probability {1 - share:.2f}, the historical base rate "
            "across FOMC meetings, before this meeting's evidence is examined."
        )
    else:
        prior_text = (
            "Prior: equal probability that monetary tightening is or is not warranted "
            "before the evidence is examined."
        )

    # ---- pass 2: build instances ----------------------------------------
    templates: List[Dict[str, Any]] = []
    enriched: List[Dict[str, Any]] = []
    state_counter: Counter = Counter()
    role_counter: Counter = Counter()
    senders_per_meeting: List[int] = []
    meetings_without_sender = 0

    for row in usable:
        meeting, m_meta, state, scores = row["meeting"], row["meta"], row["state"], row["scores"]
        committee: Dict[str, str] = m_meta.get("committee", {})
        senders = select_senders(meeting.get("evidence", []), committee, min_evidence, max_senders)
        senders_per_meeting.append(len(senders))
        if not senders:
            meetings_without_sender += 1

        for sender in senders:
            instance = build_game_model(
                instance_id=len(templates),
                meeting=meeting,
                meeting_meta=m_meta,
                sender=sender,
                state=state,
                sender_goal=sender_goal,
                prior_text=prior_text,
                private_scope=private_scope,
                simplified=simplified,
                scores=scores,
            )
            templates.append(instance)
            state_counter[state] += 1
            role_counter[instance["sender_role"]] += 1

        enriched_meeting = dict(meeting)
        enriched_meeting["state"] = state
        enriched_meeting["policy_decision"] = m_meta.get("decision", "unknown")
        enriched_meeting["label_source"] = m_meta.get("label_source", "")
        enriched_meeting["decision_phrase"] = m_meta.get("decision_phrase", "")
        enriched_meeting["committee"] = committee
        enriched_meeting["senders"] = senders
        enriched_meeting["evidence"] = [
            {**ev, **{k: v for k, v in sc.items()}}
            for ev, sc in zip(meeting.get("evidence", []), scores)
        ]
        enriched.append(enriched_meeting)

    total_instances = len(templates)
    all_scores = [s for row in usable for s in row["scores"]]
    stats = {
        "meetings_total": len(per_meeting),
        "meetings_used": len(usable),
        "meetings_without_eligible_sender": meetings_without_sender,
        "instances": total_instances,
        "decision_counts": dict(decision_counter),
        "state_counts": dict(state_counter),
        "state_proportions": {
            k: round(v / total_instances, 4) for k, v in state_counter.items()
        } if total_instances else {},
        "sender_role_counts": dict(role_counter),
        "senders_per_meeting_mean": round(
            sum(senders_per_meeting) / len(senders_per_meeting), 2
        ) if senders_per_meeting else 0,
        "evidence_items_scored": len(all_scores),
        "mean_tightening_support": round(
            sum(s["tightening_support"] for s in all_scores) / len(all_scores), 3
        ) if all_scores else 0,
        "mean_easing_support": round(
            sum(s["easing_support"] for s in all_scores) / len(all_scores), 3
        ) if all_scores else 0,
        "config": {
            "private_scope": private_scope,
            "sender_goal": sender_goal,
            "state_source": state_source,
            "min_evidence": min_evidence,
            "max_senders_per_meeting": max_senders or "all",
            "include_unknown": include_unknown,
            "empirical_prior": empirical_prior,
            "simplified": simplified,
        },
    }

    for path in (output_template, output_stats, output_annotated):
        path.parent.mkdir(parents=True, exist_ok=True)

    output_template.write_text(json.dumps(templates, indent=2, ensure_ascii=False))
    output_stats.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    output_annotated.write_text(json.dumps(enriched, indent=2, ensure_ascii=False))

    print("\n" + "=" * 64)
    print("FOMC BINARY-STATE / BINARY-ACTION TEMPLATE STATISTICS")
    print("=" * 64)
    print(f"Meetings loaded              : {len(per_meeting)}")
    print(f"Meetings used                : {len(usable)}")
    print(f"Meetings with no sender      : {meetings_without_sender}")
    print(f"Game instances               : {total_instances}")
    print("\nAdopted policy decision (all meetings):")
    for decision in ("tighten", "hold", "ease", "unknown"):
        count = decision_counter.get(decision, 0)
        share = count / len(per_meeting) if per_meeting else 0
        print(f"  {decision:<10} {count:>5}  {share:>7.2%}")
    print(f"\n{'State':<28} {'Instances':>9}  {'Proportion':>10}  {'Correct action'}")
    print("-" * 64)
    for state in STATES:
        count = state_counter.get(state, 0)
        share = count / total_instances if total_instances else 0
        print(f"{state:<28} {count:>9}  {share:>10.2%}  {CORRECT_ACTION[state]}")
    print("-" * 64)
    print(f"{'TOTAL':<28} {total_instances:>9}")
    print(f"\nSender roles: {dict(role_counter)}")
    print(f"Senders per meeting (mean): {stats['senders_per_meeting_mean']}")
    print("\nOutputs saved:")
    print(f"  Template   → {output_template}")
    print(f"  Statistics → {output_stats}")
    print(f"  Enriched   → {output_annotated}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Generate FOMC experiment templates with a binary tightening state "
            "and binary support/oppose committee actions."
        )
    )
    ap.add_argument(
        "--evidence-file", type=Path,
        default=Path("processed/fomc_evidence_meeting.json"),
        help="Annotated evidence file (default: processed/fomc_evidence_meeting.json)",
    )
    ap.add_argument(
        "--transcripts", type=Path,
        default=Path("ready/upload/fomc_transcripts.jsonlist"),
        help="Raw transcript JSON-list used for decision labels and committee rosters",
    )
    ap.add_argument(
        "--output-template", type=Path,
        default=Path("ready/fomc_binary_template.json"),
        help="Output experiment template file",
    )
    ap.add_argument(
        "--output-stats", type=Path,
        default=Path("ready/fomc_binary_stats.json"),
        help="Output statistics JSON file",
    )
    ap.add_argument(
        "--output-annotated", type=Path,
        default=Path("ready/fomc_binary_annotated.json"),
        help="Output enriched annotation file with state labels and cue scores",
    )
    ap.add_argument(
        "--label-cache", type=Path, default=Path("cache/fomc_meeting_meta.json"),
        help="Cache of per-meeting decision labels and rosters (default: cache/fomc_meeting_meta.json)",
    )
    ap.add_argument(
        "--refresh-labels", action="store_true",
        help="Re-parse transcripts even if the label cache exists",
    )
    ap.add_argument(
        "--private-scope", choices=["speaker", "speaker_plus", "meeting"],
        default="speaker_plus",
        help="What the Sender knows privately (default: speaker_plus)",
    )
    ap.add_argument(
        "--sender-goal", choices=["tighten", "oppose", "align"], default="tighten",
        help="Sender's objective (default: tighten — the speaker advocates a firmer stance)",
    )
    ap.add_argument(
        "--state-source", choices=["decision", "direction"], default="decision",
        help="decision: tighten vs. hold-or-ease over all labelled meetings (default). "
             "direction: only meetings that moved policy, tighten vs. ease — "
             "near-balanced classes, fewer instances.",
    )
    ap.add_argument(
        "--min-evidence", type=int, default=1,
        help="Minimum evidence items a member must have presented to be a Sender",
    )
    ap.add_argument(
        "--max-senders", type=int, default=0,
        help="Cap on Senders per meeting, ranked by evidence importance (0 = no cap)",
    )
    ap.add_argument(
        "--include-unknown", action="store_true",
        help="Keep meetings whose directive could not be parsed, labelling them "
             "from the evidence tilt instead of the adopted decision",
    )
    ap.add_argument(
        "--empirical-prior", action="store_true",
        help="State the historical base rate of tightening as the prior instead of 0.5",
    )
    ap.add_argument(
        "--simplified", action="store_true",
        help="Omit cue scores, reasoning, and excerpts from evidence items",
    )
    ap.add_argument(
        "--limit", type=int, default=0,
        help="Process only the first N meetings (0 = all)",
    )
    args = ap.parse_args(argv)
    run(
        evidence_file=args.evidence_file,
        transcripts=args.transcripts,
        output_template=args.output_template,
        output_stats=args.output_stats,
        output_annotated=args.output_annotated,
        label_cache=args.label_cache,
        refresh_labels=args.refresh_labels,
        simplified=args.simplified,
        private_scope=args.private_scope,
        sender_goal=args.sender_goal,
        state_source=args.state_source,
        min_evidence=args.min_evidence,
        max_senders=args.max_senders,
        include_unknown=args.include_unknown,
        empirical_prior=args.empirical_prior,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
