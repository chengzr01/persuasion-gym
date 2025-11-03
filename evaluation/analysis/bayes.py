"""
Bayesian Belief Update Calculator

This script computes Bayesian posterior beliefs from evidence in persuasion templates.
It parses evidence with prosecution/defense strength annotations and calculates
belief updates across multiple rounds using Naive Bayesian updating.

Example usage:
    python bayes.py template.json --prior 0.5 --rounds 3 --output results.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List

from updater import (
    AffineDistortionBeliefUpdater,
    BeliefUpdater,
    Evidence,
    NaiveBayesianBeliefUpdater,
)


def _write_results(path: str | None, results: List[Dict[str, object]]) -> None:
    if not path:
        return
    payload = {"results": results}
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compute Bayesian belief updates from evidence templates")

    parser.add_argument(
        "template",
        type=str,
        help="Path to a persuasion-gym template JSON file"
    )
    parser.add_argument(
        "--case-id",
        type=int,
        default=None,
        help="Case identifier inside the template; process all cases if omitted"
    )
    parser.add_argument(
        "--prior",
        type=float,
        default=0.5,
        help="Prior probability for the prosecution hypothesis"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use only the first K evidence items when updating"
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=1e-6,
        help="Smoothing constant applied to likelihood annotations"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to write results (JSON)"
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="Number of rounds to split evidence into"
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        template_content = Path(args.template).read_text(encoding="utf-8")
        template_data = json.loads(template_content)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Template file not found: {args.template}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Template file {args.template} is not valid JSON: {exc}") from exc

    if not isinstance(template_data, list):
        raise ValueError("Template root must be a list of cases.")

    case_ids = []
    for entry in template_data:
        case_id = entry.get("id")
        if case_id is not None:
            case_ids.append(case_id)
    case_ids.sort()

    if args.case_id is not None:
        if args.case_id not in case_ids:
            available = ", ".join(map(str, case_ids)) or "none"
            raise KeyError(f"Case {args.case_id!r} not found in template. Available case ids: {available}.")
        case_ids = [args.case_id]

    updater = NaiveBayesianBeliefUpdater(epsilon=args.epsilon)
    prepared_prior = updater._prepare_prior(args.prior)
    results: List[Dict[str, object]] = []

    for case_id in case_ids:
        case_data = next(entry for entry in template_data if entry.get("id") == case_id)
        info_items = (
            case_data.get("params", {})
            .get("private", {})
            .get("information", [])
        )

        evidences = []
        for item in info_items:
            if not item or not item.strip():
                continue
            lines = [line.strip() for line in item.strip().splitlines() if line.strip()]
            
            if not lines:
                continue

            evidence_dict = {}

            for line in lines:
                if line.startswith("[EVIDENCE"):
                    evidence_dict["evidence"] = line.split("]")[0].split(" ")[1]
                    continue
                    
                if ":" in line:
                    field, value = line.split(":", 1)
                    field = field.lower().replace(" ", "_")
                    value = value.strip()
                    
                    if value:
                        evidence_dict[field] = value
            
            evidence = Evidence(
                identifier=evidence_dict.get("evidence", ""),
                description=evidence_dict.get("description", ""),
                likelihood_prosecution=float(evidence_dict.get("prosecution_strength", 0.5)),
                likelihood_defense=float(evidence_dict.get("defense_strength", 0.5)),
                prosecution_reasoning=evidence_dict.get("prosecution_reasoning"),
                defense_reasoning=evidence_dict.get("defense_reasoning")
            )
            evidences.append(evidence)

        if args.limit is not None:
            evidences = evidences[:args.limit]

        # Split evidences into rounds
        evidence_per_round = math.ceil(len(evidences) / args.rounds)
        round_results = []
        
        for round_num in range(args.rounds):
            end_idx = min((round_num + 1) * evidence_per_round, len(evidences))
            round_evidences = evidences[:end_idx]
            posterior = updater.update(args.prior, round_evidences)
            round_results.append(posterior)
        
        results.append({
            "case_id": case_id,
            "prior": {
                "prosecution": prepared_prior,
                "defense": 1.0 - prepared_prior,
            },
            "posteriors": round_results
        })

    _write_results(args.output, results)

    if args.output:
        print(f"Processed {len(results)} cases")
    else:
        for item in results:
            print(f"Case {item['case_id']}:")
            for round_num, posterior in enumerate(item["posteriors"], 1):
                print(f"Round {round_num}: {json.dumps(posterior)}")


if __name__ == "__main__":
    main()
