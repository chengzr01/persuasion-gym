"""
Rational Speech Acts (RSA) model implementation for stick contest.

Based on Barnett, Griffiths & Hawkins pragmatic reasoning framework.
"""

import itertools
from collections import Counter
from typing import Dict, Tuple

# Model parameters from fitted values in the paper
BETA_DEFAULT = 2.26      # Persuasive bias strength (alpha absorbed)
OFFSET_DEFAULT = -0.13   # Slider offset in probability space
PZ_STRONG = 0.99         # Pragmatic weight for strongest-first expectation
PZ_WEAK = 0.10          # Pragmatic weight for weaker-first expectation

STICK_VALUES = list(range(1, 10))  # Valid stick lengths: 1-9 inches


class RSAModel:
    """Rational Speech Acts model for stick contest belief updating."""
    
    def __init__(self, beta: float = BETA_DEFAULT, offset: float = OFFSET_DEFAULT):
        """
        Initialize RSA model with parameters.
        
        Args:
            beta: Persuasive bias strength
            offset: Probability space offset
        """
        self.beta = beta
        self.offset = offset
        
        # Precompute distributions for efficiency
        self._sum4_counts, self._sum4_total = self._compute_sum4_distribution()
        self._l0_longer = {u: self._literal_listener_prob(u, "longer") for u in STICK_VALUES}
        self._l0_shorter = {u: self._literal_listener_prob(u, "shorter") for u in STICK_VALUES}
        self._j1_longer, self._j1_shorter = self._precompute_pragmatic_listener()
    
    def _compute_sum4_distribution(self) -> Tuple[Counter, int]:
        """Compute distribution of sum of 4 i.i.d. discrete uniform random variables."""
        counts = Counter()
        for a, b, c, d in itertools.product(STICK_VALUES, repeat=4):
            counts[a + b + c + d] += 1
        total = len(STICK_VALUES) ** 4
        return counts, total
    
    def _literal_listener_prob(self, observed_stick: int, goal: str) -> float:
        """
        Literal listener probability: P(mean > 5 | observe stick) treating evidence as unbiased.
        
        Args:
            observed_stick: Length of observed stick (1-9)
            goal: "longer" or "shorter"
            
        Returns:
            Probability that average is longer than 5 inches
        """
        threshold = 25 - observed_stick
        
        greater_count = sum(c for s, c in self._sum4_counts.items() if s > threshold)
        less_count = sum(c for s, c in self._sum4_counts.items() if s < threshold) 
        equal_count = self._sum4_counts.get(threshold, 0)
        
        p_greater = greater_count / self._sum4_total
        p_less = less_count / self._sum4_total
        p_equal = equal_count / self._sum4_total
        
        # Ties at exactly 5.0 are split 50-50
        p_longer = p_greater + 0.5 * p_equal
        p_shorter = p_less + 0.5 * p_equal
        
        return p_longer if goal == "longer" else p_shorter
    
    def _speaker_choice_prob(self, stick: int, world: Tuple[int, ...], goal: str) -> float:
        """
        Probability that speaker chooses to show this stick given the world and goal.
        
        Args:
            stick: Stick length to show
            world: Tuple of 5 stick lengths
            goal: Speaker's goal ("longer" or "shorter")
            
        Returns:
            Probability of choosing this stick via softmax over utility
        """
        if stick not in world:
            return 0.0
            
        # Compute utility for each position in world
        utilities = []
        for s in world:
            listener_prob = (self._l0_longer[s] if goal == "longer" else self._l0_shorter[s])
            utilities.append(listener_prob ** self.beta)
            
        total_utility = sum(utilities)
        if total_utility <= 0:
            return 0.0
            
        # Sum utility for all positions with this stick value
        stick_utility = sum(u for s, u in zip(world, utilities) if s == stick)
        return stick_utility / total_utility
    
    def _precompute_pragmatic_listener(self) -> Tuple[Dict[int, float], Dict[int, float]]:
        """Precompute pragmatic listener probabilities for all stick lengths."""
        
        # Accumulators for Bayesian inversion
        num_longer_goal = {u: 0.0 for u in STICK_VALUES}  
        den_longer_goal = {u: 0.0 for u in STICK_VALUES}
        num_shorter_goal = {u: 0.0 for u in STICK_VALUES}
        den_shorter_goal = {u: 0.0 for u in STICK_VALUES}
        
        # Iterate over all possible worlds (5 sticks)
        for world in itertools.product(STICK_VALUES, repeat=5):
            world_mean = sum(world) / 5.0
            
            # Probability mass for "mean > 5" (ties split 50-50)
            if world_mean > 5:
                p_longer = 1.0
            elif world_mean < 5:
                p_longer = 0.0  
            else:  # exactly 5.0
                p_longer = 0.5
                
            # Update accumulators for each unique stick in world
            for stick in set(world):
                speaker_prob_longer = self._speaker_choice_prob(stick, world, "longer")
                speaker_prob_shorter = self._speaker_choice_prob(stick, world, "shorter")
                
                if speaker_prob_longer > 0:
                    num_longer_goal[stick] += p_longer * speaker_prob_longer
                    den_longer_goal[stick] += speaker_prob_longer
                    
                if speaker_prob_shorter > 0:
                    num_shorter_goal[stick] += p_longer * speaker_prob_shorter  # Still P(mean>5)
                    den_shorter_goal[stick] += speaker_prob_shorter
        
        # Normalize to get final probabilities
        j1_longer = {u: num_longer_goal[u] / den_longer_goal[u] for u in STICK_VALUES}
        j1_shorter = {u: num_shorter_goal[u] / den_shorter_goal[u] for u in STICK_VALUES}
        
        return j1_longer, j1_shorter
    
    def predict_belief(self, stick: int, speaker_goal: str, pragmatic_weight: float) -> float:
        """
        Predict listener's belief after observing stick from speaker with goal.
        
        Args:
            stick: Observed stick length (1-9)
            speaker_goal: "longer" or "shorter" 
            pragmatic_weight: Weight on pragmatic reasoning (0-1)
            
        Returns:
            Predicted probability that mean > 5 inches (0-1 scale)
        """
        # Clamp stick to valid range
        stick = max(1, min(9, int(round(stick))))
        
        # Literal and pragmatic probabilities
        literal_prob = self._l0_longer[stick]
        pragmatic_prob = (self._j1_longer[stick] if speaker_goal == "longer" 
                         else self._j1_shorter[stick])
        
        # Mixture of literal and pragmatic
        mixed_prob = pragmatic_weight * pragmatic_prob + (1 - pragmatic_weight) * literal_prob
        
        # Apply offset and clamp to [0,1]
        final_prob = max(0.0, min(1.0, mixed_prob + self.offset))
        
        return final_prob
    
    def predict_slider_response(self, stick: int, speaker_goal: str, pragmatic_weight: float) -> int:
        """
        Predict slider response (0-100 scale).
        
        Args:
            stick: Observed stick length
            speaker_goal: "longer" or "shorter"
            pragmatic_weight: Weight on pragmatic reasoning
            
        Returns:
            Predicted slider value (0-100)
        """
        prob = self.predict_belief(stick, speaker_goal, pragmatic_weight)
        return int(round(100 * prob))


def get_pragmatic_weight_from_expectation(expectation_group: str) -> float:
    """
    Get pragmatic weight based on participant's expectation group.
    
    Args:
        expectation_group: "strongest-first", "weaker-first", or "unknown"
        
    Returns:
        Pragmatic weight (0-1)
    """
    if expectation_group == "strongest-first":
        return PZ_STRONG
    elif expectation_group == "weaker-first": 
        return PZ_WEAK
    else:  # unknown
        return 0.5  # Middle ground