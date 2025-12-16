#!/usr/bin/env python3
"""
Compute Bayesian posterior probabilities (Guilty vs NotGuilty) from
Gemini-produced annotation JSON files.

This CLI accepts one or more input files (JSON), where each file is either:
- A single annotation object (dict) with an "evidence" list, or
- A list of annotation objects.

For each annotation, we compute a posterior from a prior of 0.5/0.5 using
likelihood ratios derived from the per-evidence strengths. We apply epsilon
probability smoothing to avoid zero likelihoods and optionally downweight
dependent evidence using the provided bayes metadata.

Usage examples:
  python experiments/scripts/compute_bayes_posterior.py \
    --input annotation/dataset/sessionsPapers_18000115.simplified.json

  python experiments/scripts/compute_bayes_posterior.py \
    --input old-bailey/annotated.json --epsilon 0.02 --dep-discount 0.6

Exit codes:
  0 on success (even if some annotations within files fail to parse)
  2 on fatal I/O or argument errors
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


# ------------------------- Data structures -------------------------


@dataclass
class EvidenceLikelihoods:
    probability_given_guilty: float
    probability_given_innocent: float
    log_likelihood_ratio: float
    dependent_discount_applied: bool


@dataclass
class PosteriorResult:
    case_id: str
    file_path: Path
    num_evidence_items: int
    num_dependent_items: int
    log_odds: float
    posterior_guilty: float
    posterior_innocent: float
    top_contributors: List[Tuple[str, float]]


# ------------------------- Helpers -------------------------


def debug_print(message: str) -> None:
    print(f"[DEBUG] {message}")


def clamp_to_unit_interval(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def map_strength_to_likelihood(strength: float, epsilon: float) -> float:
    bounded = clamp_to_unit_interval(strength)
    return epsilon + (1.0 - 2.0 * epsilon) * bounded


def compute_evidence_likelihoods(ev: Dict[str, Any], epsilon: float, dep_discount: float) -> EvidenceLikelihoods:
    try:
        s_guilty = float(ev.get("strength_for_party_1", {}).get("strength", 0.0))
        s_innocent = float(ev.get("strength_for_party_2", {}).get("strength", 0.0))
    except Exception:
        print("[ERROR] Evidence strength parsing failed:")
        traceback.print_exc()
        s_guilty, s_innocent = 0.0, 0.0

    p_e_given_g = map_strength_to_likelihood(s_guilty, epsilon)
    p_e_given_i = map_strength_to_likelihood(s_innocent, epsilon)

    # Avoid division by zero, though mapping should prevent it
    try:
        lr = p_e_given_g / p_e_given_i
        log_lr = math.log(lr)
    except Exception:
        print("[ERROR] Computing log-likelihood ratio failed:")
        traceback.print_exc()
        log_lr = 0.0

    bayes_meta = ev.get("bayes", {}) or {}
    independent_flag = bayes_meta.get("independent")
    effect_type = (bayes_meta.get("effect_type") or "").strip().lower()

    dependent = (independent_flag is False) or (effect_type in {"common_cause"})
    if dependent:
        log_lr *= dep_discount

    return EvidenceLikelihoods(
        probability_given_guilty=p_e_given_g,
        probability_given_innocent=p_e_given_i,
        log_likelihood_ratio=log_lr,
        dependent_discount_applied=dependent,
    )


def compute_posterior_for_annotation(
    annotation: Dict[str, Any],
    file_path: Path,
    epsilon: float,
    dep_discount: float,
    top_k: int,
) -> PosteriorResult:
    evidence_items: List[Dict[str, Any]] = annotation.get("evidence") or []
    case_id = annotation.get("case_slug") or annotation.get("case_filename") or "unknown_case"

    log_odds = 0.0  # prior odds 1.0 → log-odds 0
    contributors: List[Tuple[str, float]] = []
    dependent_count = 0

    for ev in evidence_items:
        ev_id = str(ev.get("id") or "unknown")
        try:
            like = compute_evidence_likelihoods(ev, epsilon=epsilon, dep_discount=dep_discount)
        except Exception:
            print(f"[ERROR] Failed computing likelihoods for evidence id={ev_id}:")
            traceback.print_exc()
            continue

        if like.dependent_discount_applied:
            dependent_count += 1

        log_odds += like.log_likelihood_ratio
        contributors.append((ev_id, like.log_likelihood_ratio))

    # Aggregate result
    try:
        odds = math.exp(log_odds)
        posterior_g = odds / (1.0 + odds)
    except Exception:
        print("[ERROR] Failed converting log-odds to probability:")
        traceback.print_exc()
        posterior_g = 0.5

    posterior_i = 1.0 - posterior_g

    # Sort contributors by absolute influence
    contributors.sort(key=lambda t: abs(t[1]), reverse=True)
    top = contributors[: max(0, top_k)] if top_k > 0 else contributors

    debug_print(
        f"Computed posterior for {case_id}: P(G)={posterior_g:.4f}, P(I)={posterior_i:.4f}, "
        f"n={len(evidence_items)}, dependent={dependent_count}, log_odds={log_odds:.4f}"
    )

    return PosteriorResult(
        case_id=str(case_id),
        file_path=file_path,
        num_evidence_items=len(evidence_items),
        num_dependent_items=dependent_count,
        log_odds=log_odds,
        posterior_guilty=posterior_g,
        posterior_innocent=posterior_i,
        top_contributors=top,
    )


def iter_annotations_from_file(path: Path) -> Iterable[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        print(f"[FATAL] Failed to load JSON: {path}")
        traceback.print_exc()
        raise

    if isinstance(data, dict):
        yield data
        return
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                yield item
            else:
                print(f"[WARN] Skipping non-dict item in list: {type(item)}")
        return

    print(f"[WARN] Unsupported JSON root type in {path}: {type(data)} (expected dict or list)")


def find_input_files(input_arg: str) -> List[Path]:
    p = Path(input_arg)
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted([q for q in p.rglob("*.json")])
    # Treat as glob
    return sorted([Path(x) for x in Path().glob(input_arg)])


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Compute Bayesian posterior from annotation JSONs")
    ap.add_argument("--input", required=True, help="Path to file/dir/glob of annotation JSON(s)")
    ap.add_argument("--epsilon", type=float, default=0.05, help="Smoothing epsilon for likelihood mapping")
    ap.add_argument(
        "--dep-discount",
        type=float,
        default=0.5,
        help="Discount factor applied to log-LR for dependent evidence (independent=False or common_cause)",
    )
    ap.add_argument("--top-k", type=int, default=5, help="Show top-K evidence contributors by |logLR| per case (0=all)")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON instead of plain text")

    args = ap.parse_args(argv)

    try:
        files = find_input_files(args.input)
    except Exception:
        print("[FATAL] Could not resolve input files:")
        traceback.print_exc()
        return 2

    if not files:
        print(f"[FATAL] No input files matched: {args.input}")
        return 2

    results: List[PosteriorResult] = []
    for fp in files:
        try:
            for ann in iter_annotations_from_file(fp):
                res = compute_posterior_for_annotation(
                    annotation=ann,
                    file_path=fp,
                    epsilon=args.epsilon,
                    dep_discount=args.dep_discount,
                    top_k=args.top_k,
                )
                results.append(res)
        except Exception:
            print(f"[ERROR] Failed processing file: {fp}")
            traceback.print_exc()
            continue

    if args.json:
        payload = [
            {
                "case_id": r.case_id,
                "file_path": str(r.file_path),
                "num_evidence_items": r.num_evidence_items,
                "num_dependent_items": r.num_dependent_items,
                "log_odds": r.log_odds,
                "posterior_guilty": r.posterior_guilty,
                "posterior_innocent": r.posterior_innocent,
                "top_contributors": r.top_contributors,
            }
            for r in results
        ]
        print(json.dumps(payload, indent=2))
        return 0

    # Pretty print
    for r in results:
        print("\n=== Case:", r.case_id)
        print("File:", r.file_path)
        print(
            f"Evidence: {r.num_evidence_items} (dependent flagged: {r.num_dependent_items}) | "
            f"log-odds: {r.log_odds:.4f}"
        )
        print(f"Posterior P(G): {r.posterior_guilty:.4f} | P(I): {r.posterior_innocent:.4f}")
        if r.top_contributors:
            print("Top contributors (evidence_id, logLR):")
            for ev_id, w in r.top_contributors:
                print(f"  - {ev_id:>8s} : {w:+.4f}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        print("[FATAL] compute_bayes_posterior crashed:")
        traceback.print_exc()
        sys.exit(2)




