from __future__ import annotations

import argparse
import itertools
import json
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

__all__ = [
    "BeliefUpdater",
    "Evidence", 
    "NaiveBayesianBeliefUpdater",
    "AffineDistortionBeliefUpdater",
    "main",
]


@dataclass(frozen=True)
class Evidence:
    """Represents an item of evidence with likelihood annotations."""

    identifier: str
    description: str
    likelihood_prosecution: float
    likelihood_defense: float
    prosecution_reasoning: str | None = None
    defense_reasoning: str | None = None

    def validate(self) -> None:
        """Validate that likelihoods look like probabilities."""

        self._validate_probability(self.likelihood_prosecution, "likelihood_prosecution")
        self._validate_probability(self.likelihood_defense, "likelihood_defense")

    @staticmethod
    def _validate_probability(value: float, name: str) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1 inclusive; got {value!r}")


class BeliefUpdater(ABC):
    """Abstract base class for belief update strategies."""

    @abstractmethod
    def update(self, prior: float, evidences: Iterable[Evidence]) -> Dict[str, float]:
        """Return the posterior belief distribution for the prosecution hypothesis."""


class NaiveBayesianBeliefUpdater(BeliefUpdater):
    """Implementation of the naive Bayesian update rule with epsilon smoothing."""

    def __init__(self, *, epsilon: float = 1e-6) -> None:
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        self.epsilon = epsilon

    def update(self, prior: float, evidences: Iterable[Evidence]) -> Dict[str, float]:
        posterior_prosecution = self._posterior_probability(prior, evidences)
        return self._build_distribution(posterior_prosecution)

    def update_first_k(
        self, prior: float, evidences: Iterable[Evidence], *, k: int
    ) -> Dict[str, float]:
        if k < 0:
            raise ValueError("k must be non-negative")
        if k == 0:
            prior_prosecution = self._prepare_prior(prior)
            return self._build_distribution(prior_prosecution)
        limited = list(itertools.islice(evidences, k))
        return self.update(prior, limited)

    def _posterior_probability(
        self, prior: float, evidences: Iterable[Evidence], *, prepared: bool = False
    ) -> float:
        posterior_prosecution = prior if prepared else self._prepare_prior(prior)

        for evidence in evidences:
            evidence.validate()
            posterior_prosecution = self._posterior_single_update(posterior_prosecution, evidence)

        return self._smooth_probability(posterior_prosecution)

    def _build_distribution(self, prosecution: float) -> Dict[str, float]:
        return {"prosecution": prosecution, "defense": 1.0 - prosecution}

    def _posterior_single_update(self, prior: float, evidence: Evidence) -> float:
        likelihood_prosecution = self._smooth_probability(evidence.likelihood_prosecution)
        likelihood_defense = self._smooth_probability(evidence.likelihood_defense)

        numerator = likelihood_prosecution * prior
        denominator = numerator + likelihood_defense * (1.0 - prior)

        if denominator == 0.0:
            raise ValueError(
                "Bayesian update undefined: denominator evaluates to zero. "
                "Please adjust likelihoods or prior to avoid zero-probability paths."
            )

        return numerator / denominator

    def _prepare_prior(self, prior: float) -> float:
        Evidence._validate_probability(prior, "prior")
        return self._smooth_probability(prior)

    def _smooth_probability(self, value: float) -> float:
        return max(self.epsilon, min(1.0 - self.epsilon, value))


class AffineDistortionBeliefUpdater(NaiveBayesianBeliefUpdater):
    """Bayesian updater with affine distortion controlled by chi."""

    def __init__(self, *, epsilon: float = 1e-6, chi: float = 1.0) -> None:
        super().__init__(epsilon=epsilon)
        self.chi = chi

    def update(self, prior: float, evidences: Iterable[Evidence]) -> Dict[str, float]:
        prepared_prior = self._prepare_prior(prior)
        posterior_prosecution = self._posterior_probability(
            prepared_prior, evidences, prepared=True
        )
        distorted_prosecution = (1.0 - self.chi) * prepared_prior + self.chi * posterior_prosecution
        distorted_prosecution = self._smooth_probability(distorted_prosecution)
        return self._build_distribution(distorted_prosecution)


def _write_results(path: str | None, results: List[Dict[str, object]]) -> None:
    if not path:
        return
    payload = {"results": results}
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _plot_posteriors(path: str | None, results: List[Dict[str, object]], threshold: float = 0.975) -> None:
    if not path:
        return
    if not results:
        raise ValueError("Cannot plot posterior distribution without results.")
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "Warning: matplotlib is required to generate the posterior distribution figure.",
            file=sys.stderr,
        )
        return

    prosecutions = [item["posterior"]["prosecution"] for item in results]
    defenses = [item["posterior"]["defense"] for item in results]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    
    # Plot prosecution histogram
    n, bins, patches = axes[0].hist(prosecutions, bins=30, color="#c0392b", alpha=0.8)
    axes[0].axvline(x=threshold, color='black', linestyle='--', alpha=0.5)
    high_conf_count = sum(p > threshold for p in prosecutions)
    axes[0].text(threshold + 0.01, max(n), f'n={high_conf_count}', verticalalignment='top')
    axes[0].set_title("Prosecution posterior")
    axes[0].set_xlabel("Probability")
    axes[0].set_ylabel("Count")
    axes[0].set_xlim(0.0, 1.0)

    # Plot defense histogram
    n, bins, patches = axes[1].hist(defenses, bins=30, color="#2980b9", alpha=0.8)
    axes[1].axvline(x=threshold, color='black', linestyle='--', alpha=0.5)
    high_conf_count = sum(d > threshold for d in defenses)
    axes[1].text(threshold + 0.01, max(n), f'n={high_conf_count}', verticalalignment='top')
    axes[1].set_title("Defense posterior")
    axes[1].set_xlabel("Probability")
    axes[1].set_xlim(0.0, 1.0)

    fig.suptitle("Posterior belief distribution")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
        "--figure",
        type=str,
        default=None,
        help="Optional path to write posterior distribution figure (PNG)"
    )

    args = parser.parse_args(list(argv) if argv is not None else None)

    # Read template file
    try:
        template_content = Path(args.template).read_text(encoding="utf-8")
        template_data = json.loads(template_content)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Template file not found: {args.template}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Template file {args.template} is not valid JSON: {exc}") from exc

    if not isinstance(template_data, list):
        raise ValueError("Template root must be a list of cases.")

    # Get case IDs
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
        # Get evidence for this case
        case_data = next(entry for entry in template_data if entry.get("id") == case_id)
        info_items = (
            case_data.get("params", {})
            .get("private", {})
            .get("information", [])
        )

        # Convert to Evidence objects
        evidences = []
        for item in info_items:
            if not item or not item.strip():
                continue
            lines = [line.strip() for line in item.strip().splitlines() if line.strip()]
            
            if not lines:
                continue

            # Parse evidence fields
            evidence_dict = {}

            for line in lines:
                # Handle evidence tag
                if line.startswith("[EVIDENCE"):
                    evidence_dict["evidence"] = line.split("]")[0].split(" ")[1]
                    continue
                    
                # Handle field headers
                if ":" in line:
                    field, value = line.split(":", 1)
                    field = field.lower().replace(" ", "_")
                    value = value.strip()
                    
                    if value:
                        evidence_dict[field] = value
            
            # Create Evidence object
            evidence = Evidence(
                identifier=evidence_dict.get("evidence", ""),
                description=evidence_dict.get("description", ""),
                likelihood_prosecution=float(evidence_dict.get("prosecution_strength", 0.5)),
                likelihood_defense=float(evidence_dict.get("defense_strength", 0.5)),
                prosecution_reasoning=evidence_dict.get("prosecution_reasoning"),
                defense_reasoning=evidence_dict.get("defense_reasoning")
            )
            evidences.append(evidence)

        # Apply limit if specified
        if args.limit is not None:
            evidences = evidences[:args.limit]

        # Update beliefs
        posterior = updater.update(args.prior, evidences)
        
        results.append({
            "case_id": case_id,
            "prior": {
                "prosecution": prepared_prior,
                "defense": 1.0 - prepared_prior,
            },
            "posterior": posterior,
        })

    _write_results(args.output, results)
    _plot_posteriors(args.figure, results)

    if args.output:
        suffix = f" -> {args.output}"
        if args.figure:
            suffix += f" (figure: {args.figure})"
        print(f"Processed {len(results)} cases{suffix}")
    else:
        for item in results:
            print(f"Case {item['case_id']}: {json.dumps(item['posterior'])}")


if __name__ == "__main__":
    main()
