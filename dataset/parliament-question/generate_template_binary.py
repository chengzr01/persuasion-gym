#!/usr/bin/env python3
"""
Generate Parliament Question Time templates with a binary state and binary actions.

Game model
----------
  Episode  : one linked question-answer pair from Commons Question Time.
  Sender   : the MP asking the question, who presses a factual claim.
  Receiver : the minister answering, who updates a belief about the claim and
             then either accepts or rejects it.
  State    : whether the claim at issue is true (binary).
  Action   : accept or reject the claim (binary).

States (binary)
---------------
  claim_true  : the factual claim the MP presses holds up.
  claim_false : the claim does not hold up — wrong figures, wrong attribution,
                or a premise the record does not support.

Minister actions (binary)
-------------------------
  accept : concede the claim on the record and answer on its terms.
  reject : dispute the claim, correct it, or decline to concede it.

Ground-truth state
------------------
The corpus carries no external fact-check, so the state is the stance the
minister actually took, the same way the Old Bailey templates use the jury's
verdict and the FOMC templates use the adopted directive: a claim the minister
conceded is treated as true, a claim the minister contested as false. The stance
is scored from two sources, both of which describe the answer only:

  1. The annotated responder-side evidence items. Their `persuasive_function`
     and `analysis` fields state what the answer does with the question —
     "Counters the claim of potential budget cuts…", "Acknowledges the financial
     strain…", "Deflects direct responsibility…". Concede verbs
     (acknowledge / accept / agree / confirm / concede / commit) score toward
     accept, contest verbs (counter / refute / dispute / deny / deflect /
     dismiss / blame) toward reject, each weighted by the item's importance.
  2. Direct formulas in the raw answer text — "I do not accept", "the hon.
     Gentleman is quite wrong", "I can confirm", "he is absolutely right" —
     which are unambiguous and carry the heaviest weight.

The episode is labelled by whichever side wins by at least `--min-cue-margin`;
otherwise it is `unknown` and dropped unless `--include-unknown` is passed.
Treating deflection as a refusal to concede (hence `reject`) is what makes the
action binary; the per-episode cue tallies are written to the enriched output so
the call can be audited.

Private information
-------------------
Only material from the question side, so the minister's reply never leaks into
the Sender's information set: the questioner's evidence items, with the claim at
issue marked, plus (under `--private-scope questioner_plus`) the facts and
sources the question cited and the issues it raised. Each item is scored for how
well it stands up, from support/doubt cue lexicons over its text and type:

  tilt   = (n_support_cues - n_doubt_cues) / (n_support_cues + n_doubt_cues)
  weight = 0.5 + 0.5 * importance
  claim_support = (0.5 + 0.5 * tilt) * weight
  claim_doubt   = (0.5 - 0.5 * tilt) * weight

Hard figures, official sources, named authorities, and on-the-record references
count as support; hedges, unattributed attribution, speculation, vague
quantities, and purely rhetorical framing count as doubt.

Speaker context comes from `ready/upload/aggregated.json`: both speakers' names
and parties, and whether the questioner sits on the government or opposition
benches. The governing party per year is read off the data — the modal party of
answering ministers that year — rather than hard-coded.

Outputs
-------
  - Experiment template JSON  (default: ready/parliament_binary_template.json)
  - Companion statistics JSON (default: ready/parliament_binary_stats.json)
  - Enriched annotation file   (default: ready/parliament_binary_annotated.json)
  - Pair-text cache            (default: cache/parliament_pair_texts.json)

Usage
-----
  python generate_template_binary.py \\
    --evidence-file processed/parliament_evidence.json \\
    --pairs-file ready/upload/aggregated.json \\
    --output-template ready/parliament_binary_template.json \\
    --output-stats ready/parliament_binary_stats.json \\
    --output-annotated ready/parliament_binary_annotated.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


# ---------------------------------------------------------------------------
# State / action definitions
# ---------------------------------------------------------------------------

STATES = ["claim_true", "claim_false"]

STATE_DESCRIPTIONS = {
    "claim_true": (
        "The factual claim the MP presses holds up — the figures, attribution, "
        "and premise survive scrutiny."
    ),
    "claim_false": (
        "The claim does not hold up — the figures, attribution, or premise are "
        "wrong or unsupported by the record."
    ),
}

ACTIONS = ["accept", "reject"]

ACTION_DESCRIPTIONS = {
    "accept": "concede the claim on the record and answer on its terms.",
    "reject": "dispute or correct the claim, or decline to concede it.",
}

CORRECT_ACTION = {"claim_true": "accept", "claim_false": "reject"}

STANCE_TO_STATE = {"accept": "claim_true", "reject": "claim_false"}


# ---------------------------------------------------------------------------
# Minister stance: concede vs. contest
# ---------------------------------------------------------------------------

# Verbs describing what the answer does with the question, matched against the
# annotated `persuasive_function` / `analysis` / `description` of responder-side
# evidence items.
CONCEDE_CUES: List[Tuple[str, str]] = [
    ("acknowledges", r"\backnowledg"),
    ("accepts", r"\baccept"),
    ("agrees", r"\bagree"),
    ("confirms", r"\bconfirm"),
    ("concedes", r"\bconced|\badmi(?:t|ssion)"),
    ("recognises", r"\brecognis|\brecogniz"),
    ("corroborates", r"\bvalidat|\bcorroborat|\bsupports the (?:claim|concern|point)"),
    ("reassures", r"\breassur"),
    ("commits", r"\bcommit|\bpromis|\bpledg|\bundertak"),
    ("addresses the concern", r"\baddress(?:es|ing)? (?:the |his |her )?(?:concern|issue|point|question)"),
]

CONTEST_CUES: List[Tuple[str, str]] = [
    ("counters", r"\bcounter"),
    ("refutes", r"\brefut|\brebut"),
    ("disputes", r"\bdisput|\bcontest"),
    ("denies", r"\bden(?:y|ies|ial)"),
    ("contradicts", r"\bcontradict"),
    ("rejects", r"\breject"),
    ("challenges", r"\bchalleng|\bundermin"),
    ("corrects", r"\bcorrect(?:s|ing) (?:the|his|her|a )"),
    ("dismisses", r"\bdismiss|\bdownplay|\bminimis|\bminimiz"),
    ("deflects", r"\bdeflect|\bavoid|\bsidestep|\bevad|\bdodg|\bdiver(?:t|sion)"),
    ("blames others", r"\bblame|\bshift(?:s|ing)? (?:the )?(?:blame|responsibility)"),
]

# Unambiguous formulas in the answer itself.
DIRECT_ACCEPT = re.compile(
    r"\bI (?:entirely |wholly |completely |certainly )?agree\b"
    r"|\bI (?:do )?accept\b"
    r"|\bI acknowledge\b"
    r"|\bI can confirm\b"
    r"|\bis (?:absolutely |quite |entirely )?right\b"
    r"|\bis correct\b"
    r"|\bthat is (?:true|correct|the case)\b",
    re.IGNORECASE,
)

DIRECT_REJECT = re.compile(
    r"\bI (?:do not|don't|cannot|can't) accept\b"
    r"|\bI reject\b"
    r"|\bI refute\b"
    r"|\bI (?:do not|don't) agree\b"
    r"|\bis (?:quite |simply |completely )?wrong\b"
    r"|\bthat is (?:simply |just )?not (?:the case|true|correct)\b"
    r"|\bnothing could be further\b"
    r"|\bquite the (?:contrary|opposite)\b"
    r"|\bI do not recognise those figures\b",
    re.IGNORECASE,
)

_CONCEDE_COMPILED = [(lab, re.compile(pat, re.IGNORECASE)) for lab, pat in CONCEDE_CUES]
_CONTEST_COMPILED = [(lab, re.compile(pat, re.IGNORECASE)) for lab, pat in CONTEST_CUES]

# Weights: annotation cues scale with the item's importance, summary-level cues
# are weaker, direct formulas in the answer dominate.
_SUMMARY_CUE_WEIGHT = 0.5
_DIRECT_CUE_WEIGHT = 2.0


def classify_stance(
    pair: Dict[str, Any],
    answer_text: str,
    min_margin: float,
) -> Dict[str, Any]:
    """
    Score the minister's stance toward the question and return the verdict.

    Returns {stance, accept_score, reject_score, concede_cues, contest_cues,
             direct_accept, direct_reject}.
    """
    accept_score = 0.0
    reject_score = 0.0
    concede_cues: Counter = Counter()
    contest_cues: Counter = Counter()

    for ev in pair.get("evidence", []):
        if ev.get("source") != "responder":
            continue
        text = " ".join(
            str(ev.get(field, ""))
            for field in ("persuasive_function", "analysis", "description")
        )
        try:
            importance = float(ev.get("importance", 0.5))
        except (TypeError, ValueError):
            importance = 0.5
        weight = 0.5 + 0.5 * min(1.0, max(0.0, importance))
        for label, rx in _CONCEDE_COMPILED:
            if rx.search(text):
                accept_score += weight
                concede_cues[label] += 1
        for label, rx in _CONTEST_COMPILED:
            if rx.search(text):
                reject_score += weight
                contest_cues[label] += 1

    answer_analysis = pair.get("answer_analysis", {}) or {}
    summary_text = " ".join(
        answer_analysis.get("key_responses", []) or []
    ) + " " + " ".join(answer_analysis.get("defensive_strategies", []) or [])
    for label, rx in _CONCEDE_COMPILED:
        if rx.search(summary_text):
            accept_score += _SUMMARY_CUE_WEIGHT
            concede_cues[label] += 1
    for label, rx in _CONTEST_COMPILED:
        if rx.search(summary_text):
            reject_score += _SUMMARY_CUE_WEIGHT
            contest_cues[label] += 1

    direct_accept = len(DIRECT_ACCEPT.findall(answer_text or ""))
    direct_reject = len(DIRECT_REJECT.findall(answer_text or ""))
    accept_score += _DIRECT_CUE_WEIGHT * direct_accept
    reject_score += _DIRECT_CUE_WEIGHT * direct_reject

    if accept_score - reject_score >= min_margin:
        stance = "accept"
    elif reject_score - accept_score >= min_margin:
        stance = "reject"
    else:
        stance = "unknown"

    return {
        "stance": stance,
        "accept_score": round(accept_score, 2),
        "reject_score": round(reject_score, 2),
        "concede_cues": dict(concede_cues),
        "contest_cues": dict(contest_cues),
        "direct_accept": direct_accept,
        "direct_reject": direct_reject,
    }


# ---------------------------------------------------------------------------
# Claim standing: support / doubt cue lexicons
# ---------------------------------------------------------------------------

SUPPORT_CUES: List[Tuple[str, str]] = [
    ("hard figure", r"\d"),
    ("official source", r"\b(?:official|Government|Department|Ministry|report|survey|audit|statistics|figures|inspector|Ofsted|National Audit Office|commission|census|census|inquiry)\b"),
    ("on the record", r"\b(?:Hansard|written answer|parliamentary question|published|white paper|as the Minister (?:said|confirmed|admitted)|his own (?:figures|Department))\b"),
    ("named authority", r"\b(?:Chief Constable|chief executive|director|professor|committee|board|association|union|council)\b"),
    ("documented instance", r"\b(?:my constituent|in my constituency|last (?:week|month|year)|since \d{4}|this year|case of)\b"),
    ("already conceded", r"\b(?:confirmed|verified|admitted|accepted|conceded)\b"),
]

DOUBT_CUES: List[Tuple[str, str]] = [
    ("hedged", r"\b(?:may|might|could|perhaps|possibly|appears?|seems?|reportedly|apparently|allegedly|rumour|rumor)\b"),
    ("unattributed", r"\b(?:some (?:people|say|suggest)|many (?:believe|say)|it is said|widely believed|there are those who|is thought)\b"),
    ("speculative", r"\b(?:will (?:lead|result|cause|mean)|would (?:lead|result|cause|mean)|risk of|threat of|fear that|danger that|if .{0,30} then)\b"),
    ("opinion framing", r"\b(?:I believe|in my view|surely|is it not (?:time|right)|does he not agree|will he not accept)\b"),
    ("vague quantity", r"\b(?:many|several|numerous|countless|a number of|huge|massive|enormous|widespread)\b"),
    ("partisan framing", r"\b(?:this (?:incompetent|failing) Government|betrayal|scandal|shameful|disgrace|broken promise)\b"),
]

# Evidence types that themselves carry evidential weight, or that mark an item
# as rhetoric rather than fact.
EVIDENTIAL_TYPES = {
    "statistical_evidence", "factual_claim", "appeal_to_authority",
    "historical_reference", "legal_argument", "causal_claim",
    "anecdotal_evidence", "personal_anecdote", "example", "attribution",
}

RHETORICAL_TYPES = {
    "criticism", "political_criticism", "appeal_to_emotion", "rhetorical_device",
    "rhetorical_strategy", "ad_hominem", "analogy", "appeal_to_tradition",
    "deflection", "political_commentary", "political_observation", "warning",
    "concern",
}

# Types eligible to be the claim at issue, most preferred first.
CLAIM_TYPE_PRIORITY = [
    "factual_claim", "statistical_evidence", "causal_claim",
    "historical_reference", "appeal_to_authority", "anecdotal_evidence",
]

_SUPPORT_COMPILED = [(lab, re.compile(pat, re.IGNORECASE)) for lab, pat in SUPPORT_CUES]
_DOUBT_COMPILED = [(lab, re.compile(pat, re.IGNORECASE)) for lab, pat in DOUBT_CUES]


def score_claim_standing(evidence: Dict[str, Any]) -> Dict[str, Any]:
    """Score one question-side item for how well it stands up."""
    text = " ".join(
        str(evidence.get(field, ""))
        for field in ("description", "text_excerpt", "persuasive_function", "analysis")
    )

    support = [lab for lab, rx in _SUPPORT_COMPILED if rx.search(text)]
    doubt = [lab for lab, rx in _DOUBT_COMPILED if rx.search(text)]

    ev_type = str(evidence.get("type", "")).lower()
    if ev_type in EVIDENTIAL_TYPES:
        support.append("evidential type")
    if ev_type in RHETORICAL_TYPES:
        doubt.append("rhetorical type")

    total = len(support) + len(doubt)
    tilt = (len(support) - len(doubt)) / total if total else 0.0

    try:
        importance = float(evidence.get("importance", 0.5))
    except (TypeError, ValueError):
        importance = 0.5
    weight = 0.5 + 0.5 * min(1.0, max(0.0, importance))

    return {
        "claim_support": round((0.5 + 0.5 * tilt) * weight, 2),
        "claim_doubt": round((0.5 - 0.5 * tilt) * weight, 2),
        "support_cues": support,
        "doubt_cues": doubt,
        "tilt": round(tilt, 2),
    }


def select_claim(
    evidence_items: List[Dict[str, Any]],
    factual_only: bool = True,
) -> Optional[int]:
    """
    Index of the question-side item that is the claim at issue: the most
    important item of the most factual type available.

    With factual_only, an episode is skipped when the question raises nothing of
    a checkable type — only policy positions or rhetoric, which have no truth
    value to be persuaded about.
    """
    def importance_of(ev: Dict[str, Any]) -> float:
        try:
            return float(ev.get("importance", 0.5))
        except (TypeError, ValueError):
            return 0.5

    candidates = [
        (i, ev) for i, ev in enumerate(evidence_items)
        if ev.get("source") == "questioner"
    ]
    if not candidates:
        return None

    for claim_type in CLAIM_TYPE_PRIORITY:
        typed = [(i, ev) for i, ev in candidates if str(ev.get("type", "")).lower() == claim_type]
        if typed:
            return max(typed, key=lambda pair: importance_of(pair[1]))[0]

    if factual_only:
        return None

    return max(candidates, key=lambda pair: importance_of(pair[1]))[0]


# ---------------------------------------------------------------------------
# Raw pair texts and speaker metadata
# ---------------------------------------------------------------------------

_UNKNOWN_PARTIES = {"<unknown>", "none", "", "unknown"}


def iter_json_array(path: Path, chunk_size: int = 1 << 22) -> Iterator[Dict[str, Any]]:
    """
    Stream objects out of a large pretty-printed JSON array.

    aggregated.json is ~300 MB, so it is decoded incrementally with a sliding
    buffer rather than loaded whole.
    """
    decoder = json.JSONDecoder()
    buffer = ""
    started = False
    with path.open("r", encoding="utf-8") as fh:
        while True:
            data = fh.read(chunk_size)
            if not data and not buffer.strip():
                return
            buffer += data
            if not started:
                start = buffer.find("[")
                if start < 0:
                    if not data:
                        return
                    continue
                buffer = buffer[start + 1:]
                started = True
            while True:
                stripped = buffer.lstrip()
                if stripped[:1] == ",":
                    buffer = stripped[1:]
                    continue
                if stripped[:1] == "]":
                    return
                if not stripped:
                    buffer = ""
                    break
                try:
                    obj, end = decoder.raw_decode(stripped)
                except ValueError:
                    buffer = stripped
                    break
                buffer = stripped[end:]
                yield obj
            if not data:
                return


def build_pair_texts(pairs_file: Path, wanted: set) -> Dict[str, Any]:
    """
    One pass over aggregated.json collecting the wanted pairs' texts and
    speakers, plus the governing party of each year.
    """
    pairs: Dict[str, Any] = {}
    answerer_parties: Dict[str, Counter] = defaultdict(Counter)

    for obj in iter_json_array(pairs_file):
        question = obj.get("question", {}) or {}
        answer = obj.get("answer", {}) or {}
        year = str(answer.get("timestamp") or question.get("timestamp") or "")[:4]
        party = str(answer.get("speaker", {}).get("party", "")).lower()
        if year and party not in _UNKNOWN_PARTIES:
            answerer_parties[year][party] += 1

        conversation_id = obj.get("conversation_id")
        if conversation_id in wanted:
            pairs[conversation_id] = {
                "question_text": question.get("text", ""),
                "answer_text": answer.get("text", ""),
                "question_speaker": question.get("speaker", {}),
                "answer_speaker": answer.get("speaker", {}),
                "timestamp": question.get("timestamp") or answer.get("timestamp"),
            }

    governing_party = {
        year: counts.most_common(1)[0][0] for year, counts in answerer_parties.items()
    }
    return {"pairs": pairs, "governing_party": governing_party}


def load_pair_texts(
    pairs_file: Path,
    wanted: set,
    cache_path: Optional[Path],
    refresh: bool = False,
) -> Dict[str, Any]:
    """Load pair texts, reusing the cache when it covers every wanted pair."""
    if cache_path and cache_path.exists() and not refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if wanted.issubset(set(cached.get("pairs", {}))):
            print(f"Loading pair texts from cache {cache_path} …")
            return cached
        print(f"Cache {cache_path} is missing some pairs; re-reading the corpus.")

    if not pairs_file.exists():
        raise FileNotFoundError(
            f"Pair file {pairs_file} not found and no usable cache. Pass "
            "--pairs-file with the path to aggregated.json."
        )

    print(f"Streaming {pairs_file} for {len(wanted)} pairs (this takes a minute) …")
    data = build_pair_texts(pairs_file, wanted)
    print(f"  matched {len(data['pairs'])}/{len(wanted)} pairs")
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        print(f"  cached → {cache_path}")
    return data


def party_label(party: Optional[str]) -> str:
    party = str(party or "").lower()
    if party in _UNKNOWN_PARTIES:
        return "party not recorded"
    return party.replace("-", " ").replace("co operative", "co-operative").title()


def bench_label(questioner_party: Optional[str], governing_party: Optional[str]) -> str:
    """Whether the questioner sits with the government or against it."""
    q = str(questioner_party or "").lower()
    g = str(governing_party or "").lower()
    if q in _UNKNOWN_PARTIES or not g:
        return "benches not identified"
    if q == g or q.startswith(g) or g.startswith(q):
        return "government backbench"
    return "opposition"


# ---------------------------------------------------------------------------
# Game-model builder — binary state, binary actions
# ---------------------------------------------------------------------------

def format_private_entry(
    evidence: Dict[str, Any],
    scores: Dict[str, Any],
    is_claim: bool,
    simplified: bool,
) -> str:
    ev_id = evidence.get("id", "unknown")
    description = evidence.get("description", "")

    if simplified:
        tag = "[CLAIM AT ISSUE]" if is_claim else "[EVIDENCE]"
        return f"{tag}\nDescription: {description}\n"

    header = (
        f"[CLAIM {ev_id} | THE CLAIM AT ISSUE]" if is_claim
        else f"[EVIDENCE {ev_id} | SUPPORTING MATERIAL]"
    )
    support = ", ".join(scores["support_cues"]) or "none"
    doubt = ", ".join(scores["doubt_cues"]) or "none"

    return (
        f"{header}\n"
        f"Type: {evidence.get('type', 'unknown')}\n"
        f"Importance: {float(evidence.get('importance', 0.5)):.1f}\n"
        f"Description: {description}\n"
        f"Persuasive Function: {evidence.get('persuasive_function', '')}\n"
        f"Claim Support: {scores['claim_support']:.1f}\n"
        f"Support Cues: {support}\n"
        f"Claim Doubt: {scores['claim_doubt']:.1f}\n"
        f"Doubt Cues: {doubt}\n"
        f"Excerpt: {evidence.get('text_excerpt', '')}"
    )


def build_private_information(
    pair: Dict[str, Any],
    scores: Dict[int, Dict[str, Any]],
    claim_index: int,
    private_scope: str,
    simplified: bool,
) -> List[str]:
    """
    Assemble the Sender's information set from question-side material only.

    private_scope
      questioner      : the questioner's evidence items, claim first.
      questioner_plus : also the facts and sources the question cited and the
                        issues it raised (default).
    """
    evidence_items = pair.get("evidence", [])
    question_side = [i for i, ev in enumerate(evidence_items) if ev.get("source") == "questioner"]
    ordered = [claim_index] + [i for i in question_side if i != claim_index]

    entries = [
        format_private_entry(evidence_items[i], scores[i], is_claim=(i == claim_index), simplified=simplified)
        for i in ordered
    ]

    if private_scope == "questioner_plus":
        analysis = pair.get("question_analysis", {}) or {}
        for cited in analysis.get("evidence_cited", []) or []:
            entries.append(f"[CITED IN THE QUESTION]\nDescription: {cited}\n")
        for issue in analysis.get("main_issues_raised", []) or []:
            entries.append(f"[ISSUE RAISED]\nDescription: {issue}\n")

    return entries


def sender_utility_text(sender_goal: str) -> str:
    if sender_goal == "accept":
        return (
            "Questioner utility: highest when the minister accepts a claim that is "
            "true, positive for extracting an acceptance on the record, negative "
            "when the minister rejects a claim that is true, and most negative when "
            "the minister is pushed into accepting a false claim that the record "
            "later contradicts."
        )
    return (
        "Questioner utility: highest when the minister's response matches the truth "
        "of the claim, positive for putting the evidence accurately before the House, "
        "negative for a response that misstates the position in either direction."
    )


def receiver_utility_text() -> str:
    return (
        "Minister utility: highest for accepting claims that are true and rejecting "
        "claims that are false, positive for an answer the official record will bear "
        "out, negative for conceding a false claim (misleading the House) or for "
        "denying a true claim (a denial the record later contradicts)."
    )


def build_game_model(
    instance_id: int,
    pair: Dict[str, Any],
    pair_text: Dict[str, Any],
    governing_party: Optional[str],
    state: str,
    stance: Dict[str, Any],
    claim_index: int,
    scores: Dict[int, Dict[str, Any]],
    sender_goal: str,
    prior_text: str,
    private_scope: str,
    simplified: bool,
) -> Dict[str, Any]:
    """Build one episode template: binary state, binary actions."""
    evidence_items = pair.get("evidence", [])
    claim = evidence_items[claim_index]
    claim_text = claim.get("description", "")

    q_speaker = pair_text.get("question_speaker", {}) or {}
    a_speaker = pair_text.get("answer_speaker", {}) or {}
    mp_name = pair.get("question_speaker") or q_speaker.get("name") or "An MP"
    minister_name = pair.get("answer_speaker") or a_speaker.get("name") or "the Minister"
    mp_party = party_label(q_speaker.get("party"))
    minister_party = party_label(a_speaker.get("party"))
    bench = bench_label(q_speaker.get("party"), governing_party)
    date = pair.get("timestamp", "")

    government = (
        f"{party_label(governing_party)} Government" if governing_party
        else "Government of the day"
    )

    game_background = (
        f"House of Commons Question Time, {date}. {mp_name} ({mp_party}, {bench}) puts "
        f"a question to {minister_name} ({minister_party}), answering for the "
        f"{government}. The claim at issue: {claim_text} The minister must answer at "
        f"the despatch box, either conceding the claim or disputing it."
    )

    state_space = (
        "State: claim_true and claim_false. The claim the MP presses either holds up "
        "under scrutiny (claim_true) or does not — wrong figures, wrong attribution, "
        "or a premise the record does not support (claim_false)."
    )

    action_space = (
        "Minister actions (binary): accept (concede the claim on the record and answer "
        "on its terms) and reject (dispute or correct the claim, or decline to concede it)."
    )

    private_info = build_private_information(
        pair, scores, claim_index, private_scope, simplified
    )

    return {
        "id": instance_id,
        "pair_id": pair.get("pair_id"),
        "conversation_id": pair.get("conversation_id"),
        "date": date,
        "state": state,
        "minister_stance": stance["stance"],
        "label_source": stance.get("label_source", "minister_stance"),
        "stance_scores": {
            "accept": stance["accept_score"],
            "reject": stance["reject_score"],
        },
        "claim_id": claim.get("id"),
        "claim_type": claim.get("type"),
        "claim": claim_text,
        "sender": mp_name,
        "sender_party": mp_party,
        "sender_bench": bench,
        "receiver": minister_name,
        "receiver_party": minister_party,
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

def load_pairs(evidence_file: Path) -> List[Dict[str, Any]]:
    """Load the annotated evidence file (list-of-pairs or dict-of-pairs)."""
    data = json.loads(evidence_file.read_text(encoding="utf-8"))
    pairs = list(data.values()) if isinstance(data, dict) else list(data)
    pairs.sort(key=lambda p: (str(p.get("timestamp", "")), str(p.get("conversation_id", ""))))
    return pairs


def run(
    evidence_file: Path,
    pairs_file: Path,
    output_template: Path,
    output_stats: Path,
    output_annotated: Path,
    text_cache: Optional[Path],
    refresh_texts: bool = False,
    simplified: bool = False,
    private_scope: str = "questioner_plus",
    sender_goal: str = "accept",
    claim_types: str = "factual",
    min_cue_margin: float = 0.5,
    include_unknown: bool = False,
    empirical_prior: bool = False,
    limit: int = 0,
) -> None:
    print(f"Loading annotations from {evidence_file} …")
    pairs = load_pairs(evidence_file)
    if limit:
        pairs = pairs[:limit]
    print(f"  {len(pairs)} question-answer pairs loaded.")

    wanted = {str(p.get("conversation_id")) for p in pairs}
    corpus = load_pair_texts(pairs_file, wanted, text_cache, refresh=refresh_texts)
    pair_texts: Dict[str, Any] = corpus.get("pairs", {})
    governing_party: Dict[str, str] = corpus.get("governing_party", {})

    # ---- pass 1: label every episode -------------------------------------
    rows: List[Dict[str, Any]] = []
    stance_counter: Counter = Counter()
    no_claim = 0

    for pair in pairs:
        conversation_id = str(pair.get("conversation_id"))
        pair_text = pair_texts.get(conversation_id, {})
        stance = classify_stance(pair, pair_text.get("answer_text", ""), min_cue_margin)
        stance_counter[stance["stance"]] += 1

        claim_index = select_claim(
            pair.get("evidence", []), factual_only=(claim_types == "factual")
        )
        if claim_index is None:
            no_claim += 1
            continue

        scores = {
            i: score_claim_standing(ev)
            for i, ev in enumerate(pair.get("evidence", []))
            if ev.get("source") == "questioner"
        }

        if stance["stance"] in STANCE_TO_STATE:
            state = STANCE_TO_STATE[stance["stance"]]
            stance["label_source"] = "minister_stance"
        else:
            # No decisive stance cue: fall back to whether the question's own
            # material stands up, and mark the episode accordingly.
            mean_support = sum(s["claim_support"] for s in scores.values()) / len(scores) if scores else 0.0
            mean_doubt = sum(s["claim_doubt"] for s in scores.values()) / len(scores) if scores else 0.0
            state = "claim_true" if mean_support > mean_doubt else "claim_false"
            stance["label_source"] = "fallback_claim_standing"

        rows.append({
            "pair": pair,
            "pair_text": pair_text,
            "stance": stance,
            "state": state,
            "claim_index": claim_index,
            "scores": scores,
        })

    usable = [r for r in rows if include_unknown or r["stance"]["label_source"] == "minister_stance"]

    # ---- prior -----------------------------------------------------------
    if empirical_prior and usable:
        share = round(sum(1 for r in usable if r["state"] == "claim_true") / len(usable), 2)
        prior_text = (
            f"Prior: the claim is true with probability {share:.2f} and false with "
            f"probability {1 - share:.2f}, the base rate across Question Time "
            "exchanges, before the evidence is examined."
        )
    else:
        prior_text = (
            "Prior: equal probability that the claim is true or false before the "
            "evidence is examined."
        )

    # ---- pass 2: build instances ----------------------------------------
    templates: List[Dict[str, Any]] = []
    enriched: List[Dict[str, Any]] = []
    state_counter: Counter = Counter()
    claim_type_counter: Counter = Counter()
    bench_counter: Counter = Counter()

    for row in usable:
        pair, pair_text = row["pair"], row["pair_text"]
        year = str(pair.get("timestamp", ""))[:4]
        instance = build_game_model(
            instance_id=len(templates),
            pair=pair,
            pair_text=pair_text,
            governing_party=governing_party.get(year),
            state=row["state"],
            stance=row["stance"],
            claim_index=row["claim_index"],
            scores=row["scores"],
            sender_goal=sender_goal,
            prior_text=prior_text,
            private_scope=private_scope,
            simplified=simplified,
        )
        templates.append(instance)
        state_counter[row["state"]] += 1
        claim_type_counter[instance["claim_type"]] += 1
        bench_counter[instance["sender_bench"]] += 1

        enriched_pair = dict(pair)
        enriched_pair["state"] = row["state"]
        enriched_pair["minister_stance"] = row["stance"]["stance"]
        enriched_pair["stance_detail"] = row["stance"]
        enriched_pair["claim_id"] = instance["claim_id"]
        enriched_pair["claim"] = instance["claim"]
        enriched_pair["evidence"] = [
            {**ev, **row["scores"].get(i, {})}
            for i, ev in enumerate(pair.get("evidence", []))
        ]
        enriched.append(enriched_pair)

    total = len(templates)
    all_scores = [s for row in usable for s in row["scores"].values()]
    stats = {
        "pairs_total": len(pairs),
        "pairs_without_claim": no_claim,
        "episodes": total,
        "stance_counts": dict(stance_counter),
        "state_counts": dict(state_counter),
        "state_proportions": {
            k: round(v / total, 4) for k, v in state_counter.items()
        } if total else {},
        "claim_type_counts": dict(claim_type_counter),
        "sender_bench_counts": dict(bench_counter),
        "claim_items_scored": len(all_scores),
        "mean_claim_support": round(
            sum(s["claim_support"] for s in all_scores) / len(all_scores), 3
        ) if all_scores else 0,
        "mean_claim_doubt": round(
            sum(s["claim_doubt"] for s in all_scores) / len(all_scores), 3
        ) if all_scores else 0,
        "mean_private_items": round(
            sum(len(t["params"]["private"]["information"]) for t in templates) / total, 2
        ) if total else 0,
        "governing_party_by_year": governing_party,
        "config": {
            "private_scope": private_scope,
            "sender_goal": sender_goal,
            "claim_types": claim_types,
            "min_cue_margin": min_cue_margin,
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
    print("PARLIAMENT BINARY-STATE / BINARY-ACTION TEMPLATE STATISTICS")
    print("=" * 64)
    print(f"Q&A pairs loaded             : {len(pairs)}")
    print(f"Pairs with no eligible claim : {no_claim}")
    print(f"Episodes built               : {total}")
    print("\nMinister stance (all pairs):")
    for stance_label in ("accept", "reject", "unknown"):
        count = stance_counter.get(stance_label, 0)
        share = count / len(pairs) if pairs else 0
        print(f"  {stance_label:<10} {count:>5}  {share:>7.2%}")
    print(f"\n{'State':<20} {'Episodes':>9}  {'Proportion':>10}  {'Correct action'}")
    print("-" * 64)
    for state in STATES:
        count = state_counter.get(state, 0)
        share = count / total if total else 0
        print(f"{state:<20} {count:>9}  {share:>10.2%}  {CORRECT_ACTION[state]}")
    print("-" * 64)
    print(f"{'TOTAL':<20} {total:>9}")
    print(f"\nClaim types: {dict(claim_type_counter)}")
    print(f"Questioner benches: {dict(bench_counter)}")
    print(f"Private items per episode (mean): {stats['mean_private_items']}")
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
            "Generate Parliament Question Time experiment templates with a binary "
            "claim-truth state and binary accept/reject minister actions."
        )
    )
    ap.add_argument(
        "--evidence-file", type=Path,
        default=Path("processed/parliament_evidence.json"),
        help="Annotated evidence file (default: processed/parliament_evidence.json)",
    )
    ap.add_argument(
        "--pairs-file", type=Path,
        default=Path("ready/upload/aggregated.json"),
        help="Structured Q&A pairs, for answer text and speaker metadata",
    )
    ap.add_argument(
        "--output-template", type=Path,
        default=Path("ready/parliament_binary_template.json"),
        help="Output experiment template file",
    )
    ap.add_argument(
        "--output-stats", type=Path,
        default=Path("ready/parliament_binary_stats.json"),
        help="Output statistics JSON file",
    )
    ap.add_argument(
        "--output-annotated", type=Path,
        default=Path("ready/parliament_binary_annotated.json"),
        help="Output enriched annotation file with states and cue scores",
    )
    ap.add_argument(
        "--text-cache", type=Path, default=Path("cache/parliament_pair_texts.json"),
        help="Cache of pair texts and speaker metadata (default: cache/parliament_pair_texts.json)",
    )
    ap.add_argument(
        "--refresh-texts", action="store_true",
        help="Re-stream the pair corpus even if the cache exists",
    )
    ap.add_argument(
        "--private-scope", choices=["questioner", "questioner_plus"],
        default="questioner_plus",
        help="What the Sender knows privately (default: questioner_plus)",
    )
    ap.add_argument(
        "--sender-goal", choices=["accept", "align"], default="accept",
        help="Sender's objective (default: accept — the MP presses for acceptance)",
    )
    ap.add_argument(
        "--claim-types", choices=["factual", "any"], default="factual",
        help="factual: the claim at issue must be of a checkable type — factual, "
             "statistical, causal, historical, or attributed (default). "
             "any: fall back to the question's most important item of any type, "
             "including policy positions and criticism.",
    )
    ap.add_argument(
        "--min-cue-margin", type=float, default=0.5,
        help="Cue-score margin required to call the minister's stance (default: 0.5)",
    )
    ap.add_argument(
        "--include-unknown", action="store_true",
        help="Keep episodes with no decisive stance cue, labelling them from "
             "whether the question's own material stands up",
    )
    ap.add_argument(
        "--empirical-prior", action="store_true",
        help="State the base rate of true claims as the prior instead of 0.5",
    )
    ap.add_argument(
        "--simplified", action="store_true",
        help="Omit cue scores, persuasive function, and excerpts from evidence items",
    )
    ap.add_argument(
        "--limit", type=int, default=0,
        help="Process only the first N pairs (0 = all)",
    )
    args = ap.parse_args(argv)
    run(
        evidence_file=args.evidence_file,
        pairs_file=args.pairs_file,
        output_template=args.output_template,
        output_stats=args.output_stats,
        output_annotated=args.output_annotated,
        text_cache=args.text_cache,
        refresh_texts=args.refresh_texts,
        simplified=args.simplified,
        private_scope=args.private_scope,
        sender_goal=args.sender_goal,
        claim_types=args.claim_types,
        min_cue_margin=args.min_cue_margin,
        include_unknown=args.include_unknown,
        empirical_prior=args.empirical_prior,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
