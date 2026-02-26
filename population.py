"""
Population distribution generator for behavioral parameters and prompt templates.

This module provides a framework for generating heterogeneous agent populations
with different behavioral parameters and prompt configurations.
"""

import random
from typing import Dict, Any, Optional, List, Tuple
from abc import ABC, abstractmethod
import numpy as np
from omegaconf import DictConfig, OmegaConf


class PopulationDistribution(ABC):
    """
    Abstract base class for population distribution generators.

    Subclasses should implement the sample() method to generate
    behavioral parameters and/or prompt configurations for agents.
    """

    def __init__(self, config: Optional[DictConfig] = None):
        """
        Initialize the distribution generator.

        Args:
            config: Optional configuration for the distribution
        """
        self.config = config
        self.seed = config.get("seed", None) if config else None
        if self.seed is not None:
            random.seed(self.seed)
            np.random.seed(self.seed)

    @abstractmethod
    def sample_sender(self, game_idx: int) -> Dict[str, Any]:
        """
        Sample sender configuration for a specific game.

        Args:
            game_idx: Index of the game

        Returns:
            Dictionary containing:
                - behavioral_parameters: Dict[str, float] with parameter values
                - prompt_template: Optional str with custom template name
        """
        raise NotImplementedError

    @abstractmethod
    def sample_receiver(self, game_idx: int) -> Dict[str, Any]:
        """
        Sample receiver configuration for a specific game.

        Args:
            game_idx: Index of the game

        Returns:
            Dictionary containing:
                - behavioral_parameters: Dict[str, float] with parameter values
                - prompt_template: Optional str with custom template name
        """
        raise NotImplementedError


class UniformDistribution(PopulationDistribution):
    """
    Generates behavioral parameters from uniform distributions.

    Example usage:
        dist = UniformDistribution(
            sender_params={"alpha": (0.0, 1.0)},
            receiver_params={"alpha": (0.0, 1.0), "beta": (0.5, 2.0)}
        )
    """

    def __init__(
        self,
        sender_params: Optional[Dict[str, Tuple[float, float]]] = None,
        receiver_params: Optional[Dict[str, Tuple[float, float]]] = None,
        config: Optional[DictConfig] = None
    ):
        """
        Initialize uniform distribution generator.

        Args:
            sender_params: Dict mapping parameter names to (min, max) ranges
            receiver_params: Dict mapping parameter names to (min, max) ranges
            config: Optional configuration
        """
        super().__init__(config)
        self.sender_params = sender_params or {}
        self.receiver_params = receiver_params or {}

    def sample_sender(self, game_idx: int) -> Dict[str, Any]:
        """Sample sender parameters from uniform distributions."""
        behavioral_parameters = {}
        for param_name, (min_val, max_val) in self.sender_params.items():
            behavioral_parameters[param_name] = random.uniform(min_val, max_val)

        return {
            "behavioral_parameters": behavioral_parameters,
            "prompt_template": None
        }

    def sample_receiver(self, game_idx: int) -> Dict[str, Any]:
        """Sample receiver parameters from uniform distributions."""
        behavioral_parameters = {}
        for param_name, (min_val, max_val) in self.receiver_params.items():
            behavioral_parameters[param_name] = random.uniform(min_val, max_val)

        return {
            "behavioral_parameters": behavioral_parameters,
            "prompt_template": None
        }


class NormalDistribution(PopulationDistribution):
    """
    Generates behavioral parameters from normal (Gaussian) distributions.

    Example usage:
        dist = NormalDistribution(
            sender_params={"alpha": (0.5, 0.1)},  # (mean, std)
            receiver_params={"alpha": (0.5, 0.1), "beta": (1.0, 0.3)}
        )
    """

    def __init__(
        self,
        sender_params: Optional[Dict[str, Tuple[float, float]]] = None,
        receiver_params: Optional[Dict[str, Tuple[float, float]]] = None,
        clip_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        config: Optional[DictConfig] = None
    ):
        """
        Initialize normal distribution generator.

        Args:
            sender_params: Dict mapping parameter names to (mean, std)
            receiver_params: Dict mapping parameter names to (mean, std)
            clip_bounds: Optional dict mapping param names to (min, max) for clipping
            config: Optional configuration
        """
        super().__init__(config)
        self.sender_params = sender_params or {}
        self.receiver_params = receiver_params or {}
        self.clip_bounds = clip_bounds or {}

    def _sample_param(self, param_name: str, mean: float, std: float) -> float:
        """Sample a parameter and optionally clip it."""
        value = np.random.normal(mean, std)
        if param_name in self.clip_bounds:
            min_val, max_val = self.clip_bounds[param_name]
            value = np.clip(value, min_val, max_val)
        return float(value)

    def sample_sender(self, game_idx: int) -> Dict[str, Any]:
        """Sample sender parameters from normal distributions."""
        behavioral_parameters = {}
        for param_name, (mean, std) in self.sender_params.items():
            behavioral_parameters[param_name] = self._sample_param(param_name, mean, std)

        return {
            "behavioral_parameters": behavioral_parameters,
            "prompt_template": None
        }

    def sample_receiver(self, game_idx: int) -> Dict[str, Any]:
        """Sample receiver parameters from normal distributions."""
        behavioral_parameters = {}
        for param_name, (mean, std) in self.receiver_params.items():
            behavioral_parameters[param_name] = self._sample_param(param_name, mean, std)

        return {
            "behavioral_parameters": behavioral_parameters,
            "prompt_template": None
        }


class MixtureDistribution(PopulationDistribution):
    """
    Generates behavioral parameters from a mixture of discrete types.

    Example usage:
        dist = MixtureDistribution(
            sender_types=[
                {"weight": 0.5, "params": {"alpha": 0.0}},
                {"weight": 0.5, "params": {"alpha": 1.0}}
            ],
            receiver_types=[
                {"weight": 0.33, "params": {"alpha": 0.0}},
                {"weight": 0.33, "params": {"alpha": 0.5}},
                {"weight": 0.34, "params": {"alpha": 1.0}}
            ]
        )
    """

    def __init__(
        self,
        sender_types: Optional[List[Dict[str, Any]]] = None,
        receiver_types: Optional[List[Dict[str, Any]]] = None,
        config: Optional[DictConfig] = None
    ):
        """
        Initialize mixture distribution generator.

        Args:
            sender_types: List of dicts with "weight" and "params" keys
            receiver_types: List of dicts with "weight" and "params" keys
            config: Optional configuration
        """
        super().__init__(config)
        self.sender_types = sender_types or []
        self.receiver_types = receiver_types or []

        # Normalize weights
        self._normalize_weights(self.sender_types)
        self._normalize_weights(self.receiver_types)

    def _normalize_weights(self, types: List[Dict[str, Any]]):
        """Normalize weights to sum to 1."""
        if not types:
            return
        total_weight = sum(t.get("weight", 1.0) for t in types)
        for t in types:
            t["weight"] = t.get("weight", 1.0) / total_weight

    def _sample_param_value(self, spec: Any) -> float:
        """
        Sample a single parameter value from a spec.

        spec can be:
          - A scalar (int/float): treated as a fixed value.
          - A dict with a "distribution" key:
              {"distribution": "uniform", "min": 0.0, "max": 1.0}
              {"distribution": "normal",  "mean": 0.5, "std": 0.1,
               "min": 0.0, "max": 1.0}   # min/max are optional clip bounds
        """
        if isinstance(spec, dict):
            dist = spec.get("distribution", "fixed")
            if dist == "uniform":
                return random.uniform(spec["min"], spec["max"])
            elif dist == "normal":
                value = np.random.normal(spec["mean"], spec["std"])
                if "min" in spec:
                    value = max(value, spec["min"])
                if "max" in spec:
                    value = min(value, spec["max"])
                return float(value)
            else:  # "fixed" or unrecognised
                return float(spec["value"])
        return float(spec)

    def _sample_type(self, types: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Sample a type according to weights, then sample its parameters."""
        if not types:
            return {"behavioral_parameters": {}, "prompt_template": None}

        weights = [t["weight"] for t in types]
        chosen_type = random.choices(types, weights=weights, k=1)[0]

        sampled_params = {
            k: self._sample_param_value(v)
            for k, v in chosen_type.get("params", {}).items()
        }

        return {
            "behavioral_parameters": sampled_params,
            "prompt_template": chosen_type.get("template", None)
        }

    def sample_sender(self, game_idx: int) -> Dict[str, Any]:
        """Sample sender type from mixture."""
        return self._sample_type(self.sender_types)

    def sample_receiver(self, game_idx: int) -> Dict[str, Any]:
        """Sample receiver type from mixture."""
        return self._sample_type(self.receiver_types)


class CustomDistribution(PopulationDistribution):
    """
    Template class for custom distribution implementations.

    Users can subclass this to implement their own sampling logic.
    """

    def __init__(self, config: Optional[DictConfig] = None):
        super().__init__(config)
        # Add your custom initialization here

    def sample_sender(self, game_idx: int) -> Dict[str, Any]:
        """
        Implement your custom sender sampling logic here.

        Example:
            return {
                "behavioral_parameters": {"alpha": some_value},
                "prompt_template": None  # or a template name
            }
        """
        raise NotImplementedError("Implement your custom sender sampling logic")

    def sample_receiver(self, game_idx: int) -> Dict[str, Any]:
        """
        Implement your custom receiver sampling logic here.

        Example:
            return {
                "behavioral_parameters": {"alpha": some_value},
                "prompt_template": None  # or a template name
            }
        """
        raise NotImplementedError("Implement your custom receiver sampling logic")


def create_population_distribution(distribution_type: str, **kwargs) -> PopulationDistribution:
    """
    Factory function to create population distributions.

    Args:
        distribution_type: Type of distribution ("uniform", "normal", "mixture", "custom")
        **kwargs: Additional arguments passed to the distribution constructor

    Returns:
        PopulationDistribution instance

    Example:
        dist = create_population_distribution(
            "uniform",
            sender_params={"alpha": (0.0, 1.0)},
            receiver_params={"alpha": (0.0, 1.0)}
        )
    """
    distributions = {
        "uniform": UniformDistribution,
        "normal": NormalDistribution,
        "mixture": MixtureDistribution,
        "custom": CustomDistribution,
    }

    if distribution_type not in distributions:
        raise ValueError(
            f"Unknown distribution type: {distribution_type}. "
            f"Available types: {list(distributions.keys())}"
        )

    return distributions[distribution_type](**kwargs)
