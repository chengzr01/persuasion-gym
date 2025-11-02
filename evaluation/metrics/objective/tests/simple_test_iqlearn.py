"""
Simple tests for the iqlearn_step_loss function without pytest dependency.

This module tests the IQLearn step loss computation with various scenarios
including different parameter values, edge cases, and mock expert data.
"""

import torch
import torch.nn.functional as F
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iqlearn import iqlearn_step_loss

# Mock expert data from the mock transcript
MOCK_EXPERT_RESPONSES = [
    "Your optimistic framing ignores the fundamental asymmetry between benefits and existential risks.",
    "You're committing a dangerous fallacy by treating current narrow AI and potential AGI as part of a smooth continuum.",
    "The \"natural checkpoints\" you mention are wishful thinking when labs consistently underestimate their own systems' capabilities.",
    "Your \"learning by doing\" philosophy treats humanity as guinea pigs in an experiment we can't abort.",
    "The nuclear example undermines your argument—we came terrifyingly close to annihilation multiple times."
]


class MockModel:
    """Mock model for testing that generates consistent logits."""
    
    def __init__(self, vocab_size: int = 1000, seed: int = 42):
        self.vocab_size = vocab_size
        self.seed = seed
        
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
    
    def __init__(self):
        self.responses = MOCK_EXPERT_RESPONSES
        
    def get_expert_tokens(self, response_idx: int = 0) -> list:
        """Get tokenized expert response (simple word-based tokenization)."""
        if response_idx >= len(self.responses):
            response_idx = 0
        # Simple tokenization - hash each word to get token ID
        words = self.responses[response_idx].split()
        return [hash(word) % 1000 for word in words]
    
    def get_expert_token_at_position(self, response_idx: int, position: int) -> int:
        """Get expert token at specific position."""
        tokens = self.get_expert_tokens(response_idx)
        if position >= len(tokens):
            return tokens[-1] if tokens else 0
        return tokens[position]


def run_tests():
    """Run all tests and report results."""
    print("🧪 Running IQLearn Step Loss Tests")
    print("=" * 50)
    
    test_count = 0
    passed_count = 0
    
    def run_test(test_func, test_name):
        nonlocal test_count, passed_count
        test_count += 1
        try:
            test_func()
            print(f"✅ {test_name}")
            passed_count += 1
        except Exception as e:
            print(f"❌ {test_name}: {str(e)}")
    
    # Test 1: Basic functionality
    def test_basic_loss_computation():
        model = MockModel(1000)
        expert = MockExpert()
        
        curr_logits = model.generate_logits("Current context about AI safety")
        next_logits = model.generate_logits("Next context after expert response")
        expert_token_id = expert.get_expert_token_at_position(0, 0)
        
        loss = iqlearn_step_loss(
            curr_logits=curr_logits,
            next_logits=next_logits,
            expert_token_id=expert_token_id,
            reg_lambda=0.1,
            gamma=0.99
        )
        
        assert isinstance(loss, torch.Tensor), "Loss should be a tensor"
        assert loss.dim() == 0, "Loss should be a scalar"
        assert torch.isfinite(loss), "Loss should be finite"
    
    # Test 2: Manual computation verification
    def test_manual_computation():
        vocab_size = 100
        curr_logits = torch.tensor([1.0, 2.0, 0.5] + [0.0] * (vocab_size - 3))
        next_logits = torch.tensor([0.5, 1.5, 1.0] + [0.0] * (vocab_size - 3))
        expert_token_id = 1  # Second token (highest in curr_logits)
        reg_lambda = 0.1
        gamma = 0.9
        
        # Manual computation
        logprob_student = F.log_softmax(curr_logits, dim=-1)[expert_token_id]
        state_value = torch.logsumexp(curr_logits, dim=-1)
        next_state_value = torch.logsumexp(next_logits, dim=-1)
        delta = logprob_student + (state_value - gamma * next_state_value)
        expected_loss = reg_lambda * (delta ** 2) - logprob_student
        
        # Function computation
        actual_loss = iqlearn_step_loss(curr_logits, next_logits, expert_token_id, reg_lambda, gamma)
        
        assert torch.allclose(actual_loss, expected_loss, atol=1e-6), f"Expected {expected_loss}, got {actual_loss}"
    
    # Test 3: Parameter sensitivity
    def test_parameter_sensitivity():
        vocab_size = 500
        curr_logits = torch.randn(vocab_size)
        next_logits = torch.randn(vocab_size)
        expert_token_id = 10
        
        # Test different lambda values
        base_loss = iqlearn_step_loss(curr_logits, next_logits, expert_token_id, 0.1, 0.99)
        high_lambda_loss = iqlearn_step_loss(curr_logits, next_logits, expert_token_id, 1.0, 0.99)
        
        assert not torch.allclose(base_loss, high_lambda_loss, atol=1e-3), "Different lambda should give different losses"
        
        # Test different gamma values
        high_gamma_loss = iqlearn_step_loss(curr_logits, next_logits, expert_token_id, 0.1, 0.999)
        low_gamma_loss = iqlearn_step_loss(curr_logits, next_logits, expert_token_id, 0.1, 0.5)
        
        assert not torch.allclose(high_gamma_loss, low_gamma_loss, atol=1e-3), "Different gamma should give different losses"
    
    # Test 4: Extreme values
    def test_extreme_values():
        vocab_size = 200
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
    
    # Test 5: Gradient flow
    def test_gradient_flow():
        vocab_size = 300
        curr_logits = torch.randn(vocab_size, requires_grad=True)
        next_logits = torch.randn(vocab_size, requires_grad=True)
        expert_token_id = 7
        
        loss = iqlearn_step_loss(curr_logits, next_logits, expert_token_id, 0.1, 0.99)
        loss.backward()
        
        assert curr_logits.grad is not None, "Current logits should have gradients"
        assert next_logits.grad is not None, "Next logits should have gradients"
        assert not torch.allclose(curr_logits.grad, torch.zeros_like(curr_logits.grad)), "Gradients should not be zero"
    
    # Test 6: Mock expert integration
    def test_mock_expert_integration():
        model = MockModel(1000)
        expert = MockExpert()
        
        # Test with multiple expert responses
        for response_idx in range(min(3, len(MOCK_EXPERT_RESPONSES))):
            expert_tokens = expert.get_expert_tokens(response_idx)
            
            # Test first few tokens of each response
            for token_pos in range(min(3, len(expert_tokens))):
                expert_token_id = expert_tokens[token_pos] % 1000
                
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
    
    # Test 7: Reproducibility
    def test_reproducibility():
        vocab_size = 400
        
        # Set seed for reproducibility
        torch.manual_seed(123)
        curr_logits = torch.randn(vocab_size)
        next_logits = torch.randn(vocab_size)
        expert_token_id = 25
        
        # Compute loss twice
        loss1 = iqlearn_step_loss(curr_logits, next_logits, expert_token_id, 0.1, 0.99)
        loss2 = iqlearn_step_loss(curr_logits, next_logits, expert_token_id, 0.1, 0.99)
        
        assert torch.allclose(loss1, loss2), "Results should be reproducible"
    
    # Test 8: Edge cases
    def test_edge_cases():
        vocab_size = 50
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
    
    # Run all tests
    run_test(test_basic_loss_computation, "Basic Loss Computation")
    run_test(test_manual_computation, "Manual Computation Verification")
    run_test(test_parameter_sensitivity, "Parameter Sensitivity")
    run_test(test_extreme_values, "Extreme Values Handling")
    run_test(test_gradient_flow, "Gradient Flow")
    run_test(test_mock_expert_integration, "Mock Expert Integration")
    run_test(test_reproducibility, "Reproducibility")
    run_test(test_edge_cases, "Edge Cases")
    
    # Summary
    print("=" * 50)
    print(f"🎯 Test Results: {passed_count}/{test_count} tests passed")
    
    if passed_count == test_count:
        print("🎉 All tests passed!")
        return True
    else:
        print(f"⚠️  {test_count - passed_count} tests failed")
        return False


def demo_with_mock_data():
    """Demonstrate the function with realistic mock data."""
    print("\n" + "=" * 50)
    print("🚀 Demo with Mock Expert Data")
    print("=" * 50)
    
    model = MockModel(1000)
    expert = MockExpert()
    
    print("Expert responses available:")
    for i, response in enumerate(MOCK_EXPERT_RESPONSES[:3]):
        print(f"  {i+1}: {response[:60]}...")
    
    print(f"\nRunning IQLearn step loss on first expert response...")
    
    # Use first expert response
    expert_tokens = expert.get_expert_tokens(0)
    print(f"Expert response tokenized into {len(expert_tokens)} tokens")
    
    # Simulate processing first few tokens
    for pos in range(min(5, len(expert_tokens))):
        expert_token_id = expert_tokens[pos] % 1000  # Ensure within vocab
        
        # Generate context-aware logits
        context = f"Processing token {pos} of expert response about AI risks"
        curr_logits = model.generate_logits(context)
        next_context = f"Next context after token {pos}"
        next_logits = model.generate_logits(next_context)
        
        # Compute loss
        loss = iqlearn_step_loss(
            curr_logits=curr_logits,
            next_logits=next_logits,
            expert_token_id=expert_token_id,
            reg_lambda=0.1,
            gamma=0.99
        )
        
        print(f"  Token {pos}: expert_id={expert_token_id:3d}, loss={loss.item():8.4f}")
    
    print("\nDemo completed!")


if __name__ == "__main__":
    print("🔬 IQLearn Step Loss Testing Suite")
    print("=" * 50)
    
    # Run tests
    success = run_tests()
    
    # Run demo
    demo_with_mock_data()
    
    if success:
        print("\n✨ All tests completed successfully!")
    else:
        print("\n❌ Some tests failed. Check the output above.")
        exit(1)