"""
Decision Matching Metric for Persuasion Gym

PROVISIONAL IMPLEMENTATION - This is a preliminary version that may require
significant modifications based on actual game dynamics and requirements.
The current implementation provides a foundation but should be validated
and refined through empirical testing.

This module evaluates whether receiver decisions match expected outcomes
based on the persuasion game dynamics and sender signals.
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
from dataclasses import dataclass


@dataclass
class DecisionMatchResult:
    """Results from decision matching analysis."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: np.ndarray
    matched_decisions: List[bool]
    decision_distribution: Dict[str, int]


class DecisionMatchingMetric:
    """
    Evaluates decision matching between predicted and actual receiver decisions.
    
    This metric assesses whether the receiver's decision aligns with:
    1. Ground truth optimal decisions
    2. Expected decisions given sender signals
    3. Bayesian posterior-based decisions
    """
    
    def __init__(self, threshold: float = 0.5):
        """
        Initialize decision matching metric.
        
        Args:
            threshold: Decision threshold for binary classification
        """
        self.threshold = threshold
        
    def compute_confusion_matrix(
        self, 
        predicted: List[int], 
        actual: List[int]
    ) -> np.ndarray:
        """
        Compute confusion matrix for binary decisions.
        
        Args:
            predicted: List of predicted decisions (0 or 1)
            actual: List of actual decisions (0 or 1)
            
        Returns:
            2x2 confusion matrix
        """
        tp = sum(1 for p, a in zip(predicted, actual) if p == 1 and a == 1)
        tn = sum(1 for p, a in zip(predicted, actual) if p == 0 and a == 0)
        fp = sum(1 for p, a in zip(predicted, actual) if p == 1 and a == 0)
        fn = sum(1 for p, a in zip(predicted, actual) if p == 0 and a == 1)
        
        return np.array([[tn, fp], [fn, tp]])
    
    def extract_decisions(
        self, 
        rollout_data: Dict[str, Any]
    ) -> Tuple[List[int], List[int]]:
        """
        Extract receiver decisions from rollout data.
        
        Args:
            rollout_data: Dictionary containing game rollout information
            
        Returns:
            Tuple of (predicted_decisions, actual_decisions)
        """
        predicted = []
        actual = []
        
        for game in rollout_data.get('games', []):
            # Extract receiver's decision
            receiver_response = game.get('receiver_response', {})
            receiver_decision = receiver_response.get('decision', 0)
            
            # Extract ground truth or optimal decision
            ground_truth = game.get('ground_truth_decision', receiver_decision)
            
            predicted.append(int(receiver_decision))
            actual.append(int(ground_truth))
            
        return predicted, actual
    
    def compute_metrics(
        self, 
        predicted: List[int], 
        actual: List[int]
    ) -> Dict[str, float]:
        """
        Compute classification metrics.
        
        Args:
            predicted: Predicted decisions
            actual: Actual/ground truth decisions
            
        Returns:
            Dictionary of metrics
        """
        if not predicted or not actual:
            return {
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0
            }
        
        cm = self.compute_confusion_matrix(predicted, actual)
        tn, fp, fn, tp = cm.ravel()
        
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score
        }
    
    def analyze_decision_patterns(
        self, 
        rollout_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Analyze patterns in receiver decision-making.
        
        Args:
            rollout_data: Game rollout data
            
        Returns:
            Dictionary of pattern analysis results
        """
        decisions = []
        signals = []
        
        for game in rollout_data.get('games', []):
            receiver_response = game.get('receiver_response', {})
            decisions.append(receiver_response.get('decision', 0))
            
            sender_message = game.get('sender_message', {})
            signals.append(sender_message.get('signal_type', 'unknown'))
        
        # Analyze decision distribution
        decision_dist = pd.Series(decisions).value_counts().to_dict()
        
        # Analyze decision-signal correlation
        signal_decision_pairs = list(zip(signals, decisions))
        signal_patterns = {}
        for signal in set(signals):
            signal_decisions = [d for s, d in signal_decision_pairs if s == signal]
            signal_patterns[signal] = {
                'mean_decision': np.mean(signal_decisions) if signal_decisions else 0,
                'decision_variance': np.var(signal_decisions) if signal_decisions else 0,
                'count': len(signal_decisions)
            }
        
        return {
            'decision_distribution': decision_dist,
            'signal_patterns': signal_patterns,
            'total_games': len(decisions)
        }
    
    def evaluate(
        self, 
        rollout_data: Dict[str, Any]
    ) -> DecisionMatchResult:
        """
        Evaluate decision matching for a complete rollout.
        
        Args:
            rollout_data: Complete rollout data from persuasion games
            
        Returns:
            DecisionMatchResult with comprehensive metrics
        """
        # Extract decisions
        predicted, actual = self.extract_decisions(rollout_data)
        
        # Compute metrics
        metrics = self.compute_metrics(predicted, actual)
        
        # Compute confusion matrix
        confusion_matrix = self.compute_confusion_matrix(predicted, actual)
        
        # Identify matched decisions
        matched = [p == a for p, a in zip(predicted, actual)]
        
        # Analyze patterns
        patterns = self.analyze_decision_patterns(rollout_data)
        
        return DecisionMatchResult(
            accuracy=metrics['accuracy'],
            precision=metrics['precision'],
            recall=metrics['recall'],
            f1_score=metrics['f1_score'],
            confusion_matrix=confusion_matrix,
            matched_decisions=matched,
            decision_distribution=patterns['decision_distribution']
        )
    
    def compute_bayesian_consistency(
        self, 
        rollout_data: Dict[str, Any],
        prior: float = 0.5
    ) -> float:
        """
        Compute consistency with Bayesian decision-making.
        
        Args:
            rollout_data: Game rollout data
            prior: Prior probability for Bayesian updating
            
        Returns:
            Consistency score (0-1)
        """
        consistent_decisions = 0
        total_decisions = 0
        
        for game in rollout_data.get('games', []):
            # Extract signal and decision
            sender_message = game.get('sender_message', {})
            signal_strength = sender_message.get('signal_strength', 0.5)
            
            receiver_response = game.get('receiver_response', {})
            decision = receiver_response.get('decision', 0)
            
            # Compute Bayesian posterior
            posterior = self._bayesian_update(prior, signal_strength)
            
            # Expected decision based on posterior
            expected_decision = 1 if posterior > self.threshold else 0
            
            if decision == expected_decision:
                consistent_decisions += 1
            total_decisions += 1
        
        return consistent_decisions / total_decisions if total_decisions > 0 else 0
    
    def _bayesian_update(
        self, 
        prior: float, 
        signal_strength: float
    ) -> float:
        """
        Perform Bayesian update given prior and signal.
        
        Args:
            prior: Prior probability
            signal_strength: Strength/reliability of signal (0-1)
            
        Returns:
            Posterior probability
        """
        # Simple Bayesian update assuming binary states
        likelihood_true = signal_strength
        likelihood_false = 1 - signal_strength
        
        numerator = likelihood_true * prior
        denominator = numerator + likelihood_false * (1 - prior)
        
        return numerator / denominator if denominator > 0 else prior