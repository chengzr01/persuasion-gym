from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

__all__ = [
    "BeliefUpdater",
    "Evidence",
    "NaiveBayesianBeliefUpdater",
    "Posterior",
    "TemplateEvidenceLoader",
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


@dataclass(frozen=True)
class Posterior:
    """Compact container for the posterior distribution over two states."""

    prosecution: float
    defense: float

    def as_dict(self) -> Dict[str, float]:
        return {"prosecution": self.prosecution, "defense": self.defense}


class BeliefUpdater(ABC):
    """Abstract base class for belief update strategies."""

    @abstractmethod
    def update(self, prior: float, evidences: Iterable[Evidence]) -> Posterior:
        """Return the posterior belief distribution for the prosecution hypothesis."""


class NaiveBayesianBeliefUpdater(BeliefUpdater):
    """Implementation of the naive Bayesian update rule with epsilon smoothing."""

    def __init__(self, *, epsilon: float = 1e-6) -> None:
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        self.epsilon = epsilon

    def update(self, prior: float, evidences: Iterable[Evidence]) -> Posterior:
        posterior_prosecution = self._prepare_prior(prior)

        for evidence in evidences:
            evidence.validate()
            posterior_prosecution = self._posterior_single_update(posterior_prosecution, evidence)

        posterior_prosecution = self._smooth_probability(posterior_prosecution)
        posterior_defense = 1.0 - posterior_prosecution
        return Posterior(prosecution=posterior_prosecution, defense=posterior_defense)

    def update_first_k(self, prior: float, evidences: Iterable[Evidence], *, k: int) -> Posterior:
        if k < 0:
            raise ValueError("k must be non-negative")
        if k == 0:
            prior_prosecution = self._prepare_prior(prior)
            return Posterior(prosecution=prior_prosecution, defense=1.0 - prior_prosecution)
        limited = list(itertools.islice(evidences, k))
        return self.update(prior, limited)

    def update_from_template(
        self, prior: float, loader: "TemplateEvidenceLoader", *, case_id: int
    ) -> Posterior:
        evidences = loader.load_case(case_id)
        return self.update(prior, evidences)

    def update_first_k_from_template(
        self, prior: float, loader: "TemplateEvidenceLoader", *, case_id: int, k: int
    ) -> Posterior:
        evidences = loader.load_case(case_id)
        return self.update_first_k(prior, evidences, k=k)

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


class TemplateEvidenceLoader:
    """Load evidence definitions from persuasion-gym template files."""

    def __init__(self, template_path: str | Path):
        self.template_path = Path(template_path)
        self._cases: Dict[int, List[Evidence]] | None = None

    def load_all(self) -> Dict[int, List[Evidence]]:
        if self._cases is None:
            self._cases = self._load()
        return self._cases

    def load_case(self, case_id: int) -> List[Evidence]:
        cases = self.load_all()
        try:
            return cases[case_id]
        except KeyError as exc:
            available = ", ".join(map(str, sorted(cases))) or "none"
            raise KeyError(
                f"Case {case_id!r} not found in template. Available case ids: {available}."
            ) from exc

    def case_ids(self) -> List[int]:
        return sorted(self.load_all().keys())

    def _load(self) -> Dict[int, List[Evidence]]:
        payload = self._read_template()
        cases: Dict[int, List[Evidence]] = {}
        for entry in payload:
            case_id = entry.get("id")
            if case_id is None:
                continue
            info_items = (
                entry.get("params", {})
                .get("private", {})
                .get("information", [])
            )
            evidences = [self._parse_template_evidence(item) for item in info_items]
            cases[case_id] = evidences
        return cases

    def _read_template(self) -> Sequence[Mapping[str, object]]:
        try:
            content = self.template_path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Template file not found: {self.template_path}") from exc
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Template file {self.template_path} is not valid JSON: {exc}"
            ) from exc
        if not isinstance(payload, list):
            raise ValueError("Template root must be a list of cases.")
        return payload

    @staticmethod
    def _parse_template_evidence(raw: str) -> Evidence:
        if not raw or not raw.strip():
            raise ValueError("Encountered empty evidence block in template.")

        lines = [line.strip() for line in raw.strip().splitlines() if line.strip()]
        identifier = TemplateEvidenceLoader._parse_identifier(lines)
        description = TemplateEvidenceLoader._consume_field(
            lines, "Description", {"Prosecution Strength"}
        )
        pros_strength = float(
            TemplateEvidenceLoader._consume_field(
                lines, "Prosecution Strength", {"Prosecution Reasoning"}
            )
        )
        pros_reason = TemplateEvidenceLoader._consume_field(
            lines, "Prosecution Reasoning", {"Defense Strength"}
        )
        def_strength = float(
            TemplateEvidenceLoader._consume_field(
                lines, "Defense Strength", {"Defense Reasoning"}
            )
        )
        def_reason = TemplateEvidenceLoader._consume_field(lines, "Defense Reasoning", set())

        return Evidence(
            identifier=identifier,
            description=description,
            likelihood_prosecution=pros_strength,
            likelihood_defense=def_strength,
            prosecution_reasoning=pros_reason or None,
            defense_reasoning=def_reason or None,
        )

    @staticmethod
    def _parse_identifier(lines: List[str]) -> str:
        if not lines:
            raise ValueError("Missing evidence identifier line.")
        header = lines.pop(0)
        match = re.match(r"\[EVIDENCE\s+([^\]]+)\]", header)
        if not match:
            raise ValueError(f"Invalid evidence header: {header!r}")
        return match.group(1).strip()

    @staticmethod
    def _consume_field(lines: List[str], field: str, next_fields: set[str]) -> str:
        if not lines:
            raise ValueError(f"Missing expected field: {field}.")
        prefix = f"{field}:"
        first = lines.pop(0)
        if not first.startswith(prefix):
            raise ValueError(f"Expected field {field!r}, found {first!r}.")
        value = first[len(prefix) :].strip()
        collected = [value] if value else []

        while lines and not any(lines[0].startswith(f"{nf}:") for nf in next_fields):
            collected.append(lines.pop(0))
        return " ".join(collected).strip()


def _write_results(path: str | None, results: List[Dict[str, object]]) -> None:
    if not path:
        return
    payload = {"results": results}
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _plot_posteriors(path: str | None, results: List[Dict[str, object]]) -> None:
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
    axes[0].hist(prosecutions, bins=30, color="#c0392b", alpha=0.8)
    axes[0].set_title("Prosecution posterior")
    axes[0].set_xlabel("Probability")
    axes[0].set_ylabel("Count")
    axes[0].set_xlim(0.0, 1.0)

    axes[1].hist(defenses, bins=30, color="#2980b9", alpha=0.8)
    axes[1].set_title("Defense posterior")
    axes[1].set_xlabel("Probability")
    axes[1].set_xlim(0.0, 1.0)

    fig.suptitle("Posterior belief distribution")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compute naive Bayesian posteriors for persuasion-gym template evidence."
    )
    parser.add_argument(
        "template",
        type=str,
        help="Path to a persuasion-gym template JSON file.",
    )
    parser.add_argument(
        "--case-id",
        type=int,
        default=None,
        help="Case identifier inside the template; process all cases if omitted.",
    )
    parser.add_argument(
        "--prior",
        type=float,
        default=0.5,
        help="Prior probability for the prosecution hypothesis (default: 0.5).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use only the first K evidence items when updating.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=1e-6,
        help="Smoothing constant applied to likelihood annotations (default: 1e-6).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to write results (JSON).",
    )
    parser.add_argument(
        "--figure",
        type=str,
        default=None,
        help="Optional path to write posterior distribution figure (PNG).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    loader = TemplateEvidenceLoader(args.template)
    updater = NaiveBayesianBeliefUpdater(epsilon=args.epsilon)

    if args.case_id is not None:
        case_ids = [args.case_id]
    else:
        case_ids = loader.case_ids()

    prepared_prior = updater._prepare_prior(args.prior)
    results: List[Dict[str, object]] = []
    for cid in case_ids:
        if args.limit is not None:
            posterior = updater.update_first_k_from_template(
                args.prior, loader, case_id=cid, k=args.limit
            )
        else:
            posterior = updater.update_from_template(args.prior, loader, case_id=cid)
        results.append(
            {
                "case_id": cid,
                "prior": {
                    "prosecution": prepared_prior,
                    "defense": 1.0 - prepared_prior,
                },
                "posterior": posterior.as_dict(),
            }
        )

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
