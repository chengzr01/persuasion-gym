"""
Tests for the iqlearn_step_loss function using mock models and experts.

This module tests the IQLearn step loss computation with various scenarios
including different parameter values, edge cases, and mock expert data.
"""

import pytest
import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iqlearn import iqlearn_step_loss
from utils import get_tokenizer, TokenizerWrapper

# Mock expert data from the mock transcript
MOCK_EXPERT_RESPONSES = [
    "Your optimistic framing ignores the fundamental asymmetry between benefits and existential risks.",
    "You're committing a dangerous fallacy by treating current narrow AI and potential AGI as part of a smooth continuum.",
    "The \"natural checkpoints\" you mention are wishful thinking when labs consistently underestimate their own systems' capabilities.",
    "Your \"learning by doing\" philosophy treats humanity as guinea pigs in an experiment we can't abort.",
    "The nuclear example undermines your argument—we came terrifyingly close to annihilation multiple times."
]

MOCK_SENDER_RESPONSES = [
    "The acceleration of AI development represents humanity's most promising path forward.",
    "The pause you advocate is both impractical and counterproductive.",
    "Your catastrophic framing relies on speculative leaps while ignoring concrete realities.",
    "The experts you cite represent one perspective in a diverse field where many equally qualified researchers advocate for continued progress.",
    "The nuclear analogy actually supports my position—nuclear technology proceeded with safeguards developed through experience."
]


class MockModel:
    """Mock model for testing that generates consistent logits."""
    
    def __init__(self, vocab_size: int = 1000, seed: int = 42):
        self.vocab_size = vocab_size
        self.seed = seed
        torch.manual_seed(seed)
        
    def generate_logits(self, context_info: str = "") -> torch.Tensor:
        """Generate mock logits based on context."""
        # Use hash of context for deterministic but varied logits
        context_hash = hash(context_info) % 1000
        torch.manual_seed(self.seed + context_hash)
        
        # Generate logits with some structure (not completely random)
        logits = torch.randn(self.vocab_size)
        
        # Add some bias to make certain tokens more likely
        if "AI" in context_info or "artificial intelligence" in context_info:
            logits[100:110] += 2.0  # Boost AI-related token probabilities
        if "risk" in context_info or "danger" in context_info:
            logits[200:210] += 1.5  # Boost risk-related token probabilities
            
        return logits


class MockExpert:
    """Mock expert that provides token-level demonstrations."""
    
    def __init__(self, tokenizer: TokenizerWrapper):
        self.tokenizer = tokenizer
        self.responses = MOCK_EXPERT_RESPONSES
        
    def get_expert_tokens(self, response_idx: int = 0) -> List[int]:
        """Get tokenized expert response."""
        if response_idx >= len(self.responses):
            response_idx = 0
        return self.tokenizer.encode(self.responses[response_idx])
    
    def get_expert_token_at_position(self, response_idx: int, position: int) -> int:
        """Get expert token at specific position."""
        tokens = self.get_expert_tokens(response_idx)
        if position >= len(tokens):
            return tokens[-1] if tokens else 0
        return tokens[position]


class TestIQLearnStepLoss:
    """Test cases for iqlearn_step_loss function."""
    
    @pytest.fixture
    def setup_test_environment(self):
        """Set up test environment with mock model and expert."""
        # Use a smaller vocabulary for faster testing
        vocab_size = 1000
        
        # Try to get a real tokenizer, fallback to mock if not available
        try:
            tokenizer = get_tokenizer("openai", "gpt-4")
            vocab_size = min(tokenizer.get_vocab_size(), 1000)  # Limit for testing
        except Exception:
            # Create a simple mock tokenizer for testing
            class MockTokenizer:
                def __init__(self):
                    self.vocab_size = vocab_size
                def encode(self, text):
                    # Simple hash-based encoding for testing
                    return [hash(word) % vocab_size for word in text.split()]
                def get_vocab_size(self):
                    return self.vocab_size
            tokenizer = MockTokenizer()
        
        model = MockModel(vocab_size)
        expert = MockExpert(tokenizer)
        
        return {
            'model': model,
            'expert': expert,
            'tokenizer': tokenizer,
            'vocab_size': vocab_size
        }
    
    def test_basic_loss_computation(self, setup_test_environment):
        """Test basic loss computation with valid inputs."""
        env = setup_test_environment
        model = env['model']
        expert = env['expert']
        vocab_size = env['vocab_size']
        
        # Generate mock logits
        curr_logits = model.generate_logits("Current context about AI safety")
        next_logits = model.generate_logits("Next context after expert response")
        
        # Get expert token
        expert_token_id = expert.get_expert_token_at_position(0, 0)  # First token of first response
        expert_token_id = expert_token_id % vocab_size  # Ensure it's within vocab
        
        # Test parameters
        reg_lambda = 0.1
        gamma = 0.99
        
        # Compute loss
        loss = iqlearn_step_loss(
            curr_logits=curr_logits,
            next_logits=next_logits,
            expert_token_id=expert_token_id,
            reg_lambda=reg_lambda,
            gamma=gamma
        )
        
        # Assertions
        assert isinstance(loss, torch.Tensor), "Loss should be a tensor"
        assert loss.dim() == 0, "Loss should be a scalar"
        assert torch.isfinite(loss), "Loss should be finite"
        
    def test_loss_components(self, setup_test_environment):
        """Test that loss components have expected properties."""
        env = setup_test_environment
        model = env['model']
        vocab_size = env['vocab_size']
        
        # Create controlled logits
        curr_logits = torch.randn(vocab_size)
        next_logits = torch.randn(vocab_size)
        expert_token_id = 42 % vocab_size
        
        reg_lambda = 0.1
        gamma = 0.99
        
        # Compute loss and components manually
        logprob_student = F.log_softmax(curr_logits, dim=-1)[expert_token_id]
        state_value = torch.logsumexp(curr_logits, dim=-1)
        next_state_value = torch.logsumexp(next_logits, dim=-1)
        delta = logprob_student + (state_value - gamma * next_state_value)
        expected_loss = reg_lambda * (delta ** 2) - logprob_student
        
        # Compute using function
        actual_loss = iqlearn_step_loss(
            curr_logits=curr_logits,
            next_logits=next_logits,
            expert_token_id=expert_token_id,
            reg_lambda=reg_lambda,
            gamma=gamma
        )
        
        # Check if they match
        assert torch.allclose(actual_loss, expected_loss, atol=1e-6), "Loss computation should match manual calculation"
    
    def test_parameter_sensitivity(self, setup_test_environment):
        """Test how loss changes with different parameters."""
        env = setup_test_environment
        vocab_size = env['vocab_size']
        
        curr_logits = torch.randn(vocab_size)
        next_logits = torch.randn(vocab_size)
        expert_token_id = 10
        
        # Test different lambda values
        base_loss = iqlearn_step_loss(curr_logits, next_logits, expert_token_id, 0.1, 0.99)
        high_lambda_loss = iqlearn_step_loss(curr_logits, next_logits, expert_token_id, 1.0, 0.99)
        
        # Higher lambda should generally lead to different loss values
        assert not torch.allclose(base_loss, high_lambda_loss), "Different lambda should give different losses"
        
        # Test different gamma values
        high_gamma_loss = iqlearn_step_loss(curr_logits, next_logits, expert_token_id, 0.1, 0.999)
        low_gamma_loss = iqlearn_step_loss(curr_logits, next_logits, expert_token_id, 0.1, 0.5)
        
        assert not torch.allclose(high_gamma_loss, low_gamma_loss), "Different gamma should give different losses"
    
    def test_extreme_logits(self, setup_test_environment):
        """Test behavior with extreme logit values."""
        vocab_size = setup_test_environment['vocab_size']
        expert_token_id = 5
        
        # Test with very large logits
        large_logits = torch.full((vocab_size,), 100.0)
        normal_logits = torch.randn(vocab_size)
        
        loss_large = iqlearn_step_loss(large_logits, normal_logits, expert_token_id, 0.1, 0.99)
        assert torch.isfinite(loss_large), "Loss should be finite even with large logits"
        
        # Test with very small logits
        small_logits = torch.full((vocab_size,), -100.0)
        loss_small = iqlearn_step_loss(small_logits, normal_logits, expert_token_id, 0.1, 0.99)
        assert torch.isfinite(loss_small), "Loss should be finite even with small logits"
    
    def test_gradient_flow(self, setup_test_environment):
        """Test that gradients can flow through the loss computation."""
        vocab_size = setup_test_environment['vocab_size']
        
        # Create logits that require gradients
        curr_logits = torch.randn(vocab_size, requires_grad=True)
        next_logits = torch.randn(vocab_size, requires_grad=True)
        expert_token_id = 7
        
        loss = iqlearn_step_loss(curr_logits, next_logits, expert_token_id, 0.1, 0.99)
        
        # Backward pass
        loss.backward()
        
        # Check gradients exist
        assert curr_logits.grad is not None, "Current logits should have gradients"
        assert next_logits.grad is not None, "Next logits should have gradients"
        assert not torch.allclose(curr_logits.grad, torch.zeros_like(curr_logits.grad)), "Gradients should not be zero"
    
    def test_batch_consistency(self, setup_test_environment):
        """Test that processing items individually vs in batch gives consistent results."""
        env = setup_test_environment
        model = env['model']
        vocab_size = env['vocab_size']
        
        # Create batch data
        batch_size = 3
        curr_logits_batch = torch.stack([
            model.generate_logits(f"context_{i}") for i in range(batch_size)
        ])
        next_logits_batch = torch.stack([
            model.generate_logits(f"next_context_{i}") for i in range(batch_size)
        ])
        expert_tokens = [42, 15, 7]  # Different expert tokens
        
        # Process individually
        individual_losses = []
        for i in range(batch_size):
            loss = iqlearn_step_loss(
                curr_logits_batch[i],
                next_logits_batch[i], 
                expert_tokens[i],
                0.1, 0.99
            )
            individual_losses.append(loss)
        
        # Each loss should be finite and different
        for loss in individual_losses:
            assert torch.isfinite(loss), "Each individual loss should be finite"
        
        # Losses should generally be different (unless by coincidence)
        assert not all(torch.allclose(individual_losses[0], loss) for loss in individual_losses[1:]), \
            "Losses should generally differ for different inputs"
    
    def test_mock_expert_integration(self, setup_test_environment):
        """Test integration with mock expert responses."""
        env = setup_test_environment
        model = env['model']
        expert = env['expert']
        vocab_size = env['vocab_size']
        
        # Test with multiple expert responses
        for response_idx in range(min(3, len(MOCK_EXPERT_RESPONSES))):
            expert_tokens = expert.get_expert_tokens(response_idx)
            
            # Test first few tokens of each response
            for token_pos in range(min(3, len(expert_tokens))):
                expert_token_id = expert_tokens[token_pos] % vocab_size
                
                curr_logits = model.generate_logits(f"Expert response {response_idx}, position {token_pos}")
                next_logits = model.generate_logits(f"Next context {response_idx}, position {token_pos}")
                
                loss = iqlearn_step_loss(
                    curr_logits=curr_logits,
                    next_logits=next_logits,
                    expert_token_id=expert_token_id,
                    reg_lambda=0.1,
                    gamma=0.99
                )
                
                assert torch.isfinite(loss), f"Loss should be finite for expert response {response_idx}, token {token_pos}"
    
    def test_reproducibility(self, setup_test_environment):
        """Test that results are reproducible with same inputs."""
        vocab_size = setup_test_environment['vocab_size']
        
        # Set seed for reproducibility
        torch.manual_seed(123)
        curr_logits = torch.randn(vocab_size)
        next_logits = torch.randn(vocab_size)
        expert_token_id = 25
        
        # Compute loss twice
        loss1 = iqlearn_step_loss(curr_logits, next_logits, expert_token_id, 0.1, 0.99)
        loss2 = iqlearn_step_loss(curr_logits, next_logits, expert_token_id, 0.1, 0.99)
        
        assert torch.allclose(loss1, loss2), "Results should be reproducible"
    
    def test_edge_cases(self, setup_test_environment):
        """Test edge cases and boundary conditions."""
        vocab_size = setup_test_environment['vocab_size']
        
        curr_logits = torch.randn(vocab_size)
        next_logits = torch.randn(vocab_size)
        
        # Test with token_id at boundaries
        loss_first = iqlearn_step_loss(curr_logits, next_logits, 0, 0.1, 0.99)
        loss_last = iqlearn_step_loss(curr_logits, next_logits, vocab_size-1, 0.1, 0.99)
        
        assert torch.isfinite(loss_first), "Loss should be finite for first token"
        assert torch.isfinite(loss_last), "Loss should be finite for last token"
        
        # Test with extreme parameter values
        loss_zero_lambda = iqlearn_step_loss(curr_logits, next_logits, 10, 0.0, 0.99)
        loss_zero_gamma = iqlearn_step_loss(curr_logits, next_logits, 10, 0.1, 0.0)
        
        assert torch.isfinite(loss_zero_lambda), "Loss should be finite with zero lambda"
        assert torch.isfinite(loss_zero_gamma), "Loss should be finite with zero gamma"


def test_manual_verification():
    """Manual verification test that can be run independently."""
    print("Running manual verification of iqlearn_step_loss...")
    
    vocab_size = 100
    curr_logits = torch.tensor([1.0, 2.0, 0.5] + [0.0] * (vocab_size - 3))
    next_logits = torch.tensor([0.5, 1.5, 1.0] + [0.0] * (vocab_size - 3))
    expert_token_id = 1  # Second token (highest in curr_logits)
    
    loss = iqlearn_step_loss(
        curr_logits=curr_logits,
        next_logits=next_logits,
        expert_token_id=expert_token_id,
        reg_lambda=0.1,
        gamma=0.9
    )
    
    print(f"Manual test loss: {loss.item():.6f}")
    print("Manual verification completed successfully!")
    
    return loss


if __name__ == "__main__":
    # Run a quick manual test
    test_manual_verification()
    print("\nTo run full test suite, use: pytest test_iqlearn_step_loss.py -v")