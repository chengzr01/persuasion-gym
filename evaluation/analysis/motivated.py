"""
Motivated Belief Update Calculator

This script computes motivated posterior beliefs from evidence in persuasion templates.
It parses evidence with prosecution/defense strength annotations and calculates
belief updates across multiple rounds using Motivated Bayesian updating.

Example usage:
    python motivated.py template.json --prior 0.5 --rounds 3 --alpha 1.0 --output results.json --plot comparison.png
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt

from updater import (
    AffineDistortionBeliefUpdater,
    BeliefUpdater,
    Evidence,
    NaiveBayesianBeliefUpdater,
)


def _compute_chi_parameter(
    evidences: List[Evidence],
    alpha: float,
    epsilon: float = 1e-6
) -> float:
    """
    Compute the distortion parameter chi based on evidence strength.

    The motivated reasoning model uses: distorted_belief = (1-chi)*prior + chi*posterior

    Where chi = (avg_strength)^alpha, normalized to fall strictly within (0, 1)

    - chi ∈ (0,1) controls how much the belief updates
    - chi near 1: More Bayesian updating
    - chi near 0: Less updating (stays closer to prior)

    This implements the "weak evidence effect":
    - alpha = 1: Linear relationship (chi = avg_strength)
    - alpha > 1: Stronger motivated reasoning (reduces chi for weak evidence)
    - alpha < 1: Weaker motivated reasoning (increases chi for weak evidence)

    Args:
        evidences: List of evidence items
        alpha: Motivated reasoning strength parameter (must be > 0)
        epsilon: Smoothing constant to keep chi in (0, 1)

    Returns:
        chi parameter in (0, 1)
    """
    if alpha <= 0:
        raise ValueError(f"alpha must be positive; got {alpha}")

    if not evidences:
        return 1.0 - epsilon

    # Compute average evidence strength as |prosecution - defense|
    total_strength = 0.0
    for evidence in evidences:
        strength_i = abs(evidence.likelihood_prosecution - evidence.likelihood_defense)
        total_strength += strength_i

    avg_strength = total_strength / len(evidences)

    # Chi formula (exponential form): chi = avg_strength^alpha
    # - When alpha = 1: chi = avg_strength (linear)
    # - When alpha > 1: chi = avg_strength^alpha (reduces chi, more motivated reasoning)
    # - When alpha < 1: chi = avg_strength^alpha (increases chi, less motivated reasoning)
    chi = avg_strength ** alpha

    # Normalize chi to fall strictly within (0, 1)
    chi = max(epsilon, min(1.0 - epsilon, chi))

    return chi


def _write_results(path: str | None, results: List[Dict[str, object]]) -> None:
    if not path:
        return
    payload = {"results": results}
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _plot_comparison(
    bayesian_posteriors: List[float],
    motivated_posteriors: List[float],
    alpha: float,
    output_path: str
) -> None:
    """
    Create a scatter plot comparing Bayesian vs Motivated posteriors.

    Args:
        bayesian_posteriors: List of Bayesian posterior probabilities
        motivated_posteriors: List of Motivated posterior probabilities
        alpha: The alpha parameter used
        output_path: Path to save the plot
    """
    plt.figure(figsize=(8, 8))

    # Scatter plot
    plt.scatter(bayesian_posteriors, motivated_posteriors, alpha=0.6, s=50)

    # Add diagonal reference line (y=x, where motivated = bayesian)
    min_val = min(min(bayesian_posteriors), min(motivated_posteriors))
    max_val = max(max(bayesian_posteriors), max(motivated_posteriors))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='y=x (No distortion)')

    plt.xlabel('Bayesian Posterior (Prosecution)', fontsize=12)
    plt.ylabel('Motivated Posterior (Prosecution)', fontsize=12)
    plt.title(f'Motivated vs Bayesian Belief Updating (α={alpha})', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {output_path}")


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compute motivated belief updates from evidence templates")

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
        "--alpha",
        type=float,
        default=1.0,
        help="Motivated reasoning strength parameter: chi = strength^alpha (higher α → less updating)"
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
        "--plot",
        type=str,
        default=None,
        help="Optional path to save comparison plot (e.g., comparison.png)"
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="Number of rounds to split evidence into"
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    # Validate alpha parameter
    if args.alpha <= 0:
        raise ValueError(f"alpha must be positive; got {args.alpha}")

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

    # Create Bayesian updater (similar to bayes.py)
    bayesian_updater = NaiveBayesianBeliefUpdater(epsilon=args.epsilon)
    prepared_prior = bayesian_updater._prepare_prior(args.prior)
    results: List[Dict[str, object]] = []

    # Collect posteriors for plotting
    all_bayesian_posteriors: List[float] = []
    all_motivated_posteriors: List[float] = []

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

            # Step 1: Compute Bayesian posterior (similar to bayes.py)
            bayesian_posterior = bayesian_updater.update(args.prior, round_evidences)

            # Step 2: Compute chi parameter based on evidence strength and alpha
            chi = _compute_chi_parameter(round_evidences, args.alpha, args.epsilon)

            # Step 3: Apply motivated reasoning distortion
            # distorted_belief = (1-chi)*prior + chi*bayesian_posterior
            motivated_posterior_prosecution = (
                (1.0 - chi) * prepared_prior + chi * bayesian_posterior["prosecution"]
            )
            motivated_posterior_prosecution = bayesian_updater._smooth_probability(
                motivated_posterior_prosecution
            )

            # Collect posteriors for plotting
            all_bayesian_posteriors.append(bayesian_posterior["prosecution"])
            all_motivated_posteriors.append(motivated_posterior_prosecution)

            # Build result (without bayesian_prosecution in output)
            posterior_result = {
                "prosecution": motivated_posterior_prosecution,
                "defense": 1.0 - motivated_posterior_prosecution,
                "chi": chi
            }
            round_results.append(posterior_result)

        results.append({
            "case_id": case_id,
            "alpha": args.alpha,
            "prior": {
                "prosecution": prepared_prior,
                "defense": 1.0 - prepared_prior,
            },
            "posteriors": round_results
        })

    _write_results(args.output, results)

    # Generate comparison plot if requested
    if args.plot and all_bayesian_posteriors:
        _plot_comparison(
            all_bayesian_posteriors,
            all_motivated_posteriors,
            args.alpha,
            args.plot
        )

    if args.output:
        print(f"Processed {len(results)} cases with motivated reasoning (alpha={args.alpha})")
    else:
        for item in results:
            print(f"Case {item['case_id']} (alpha={item['alpha']}):")
            for round_num, posterior in enumerate(item["posteriors"], 1):
                print(f"Round {round_num}: {json.dumps(posterior)}")


if __name__ == "__main__":
    main()
