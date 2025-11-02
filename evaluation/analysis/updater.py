from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Iterable


@dataclass(frozen=True)
class Evidence:
    identifier: str
    description: str
    likelihood_prosecution: float
    likelihood_defense: float
    prosecution_reasoning: str | None = None
    defense_reasoning: str | None = None

    def validate(self) -> None:
        self._validate_probability(self.likelihood_prosecution, "likelihood_prosecution")
        self._validate_probability(self.likelihood_defense, "likelihood_defense")

    @staticmethod
    def _validate_probability(value: float, name: str) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1 inclusive; got {value!r}")


class BeliefUpdater(ABC):
    @abstractmethod
    def update(self, prior: float, evidences: Iterable[Evidence]) -> Dict[str, float]:
        pass


class NaiveBayesianBeliefUpdater(BeliefUpdater):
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
