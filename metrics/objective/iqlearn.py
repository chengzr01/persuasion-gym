# Implementation of IQLearn, a distribution-matching approach to Imitation Learning
# following the derivation in Wulfmeier2024 "Imitating Language via Scalable Inverse Reinforcement Learning"
# This is equivalent to the original IQLearn with a chi^2 divergence and rescaled value function

import torch
import torch.nn.functional as F
from typing import Callable, List

# Import tokenizer utilities from local utils module
try:
    # Try relative import first (when used as module)
    from .utils import (
        TokenizerWrapper, 
        get_tokenizer, 
        sample_from_logits, 
        state_value_from_logits,
        TIKTOKEN_AVAILABLE,
        TRANSFORMERS_AVAILABLE
    )
except ImportError:
    # Fallback to direct import (when run as script)
    from utils import (
        TokenizerWrapper, 
        get_tokenizer, 
        sample_from_logits, 
        state_value_from_logits,
        TIKTOKEN_AVAILABLE,
        TRANSFORMERS_AVAILABLE
    )


def iqlearn_step_loss(
    curr_logits: torch.Tensor,  # student's logits on the current expert token
    next_logits: torch.Tensor,  # student's logits on the next expert token (teacher forcing)
    expert_token_id: int,
    reg_lambda: float,
    gamma: float,
) -> torch.Tensor:
    """
    Simplified IQLearn step loss using teacher forcing for next stat
    e.
    
    Args:
        curr_logits: Student's current logits [vocab_size]
        next_logits: Student's logits at next timestep [vocab_size]
        expert_token_id: Expert's chosen token ID
        reg_lambda: Regularization parameter
        gamma: Discount factor
        
    Returns:
        IQLearn loss for this step
    """
    logprob_student = F.log_softmax(curr_logits, dim=-1)[expert_token_id]
    # Convert logits into state values
    state_value = torch.logsumexp(curr_logits, dim=-1)
    next_state_value = torch.logsumexp(next_logits, dim=-1)
    # In eq. 14 this is an expectation over `s'`, the next states from the expert distribution. 
    # We take only the single next state.
    delta = logprob_student + (state_value - gamma * next_state_value)
    return reg_lambda * (delta ** 2) - logprob_student

# Example usage with different model types
def example_openai_usage():
    """
    Example of using IQLearn with OpenAI models.
    """
    # Initialize tokenizer
    tokenizer = get_tokenizer("openai", "gpt-4")
    
    # Example context and expert demonstration
    context = "The capital of France is"
    expert_response = " Paris"
    expert_token_ids = tokenizer.encode(expert_response)
    
    # Mock model callable (in practice, this would call OpenAI API)
    def mock_model(token_ids):
        # Returns (next_token_id, logits)
        mock_logits = torch.randn(tokenizer.get_vocab_size())
        return expert_token_ids[0] if len(expert_token_ids) > 0 else 0, mock_logits
    
    # Mock student outputs (in practice, from your model)
    student_logits = torch.randn(tokenizer.get_vocab_size())
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    expert_log_prob = student_log_probs[expert_token_ids[0]]
    
    # Compute IQLearn loss
    loss = iqlearn_token_loss(
        context,
        expert_token_ids[0],
        expert_log_prob,
        student_logits,
        mock_model,
        tokenizer,
        lambda_reg=0.1,
        gamma=0.99,
        num_mc_samples=10
    )
    
    return loss


def example_vllm_usage():
    """
    Example of using IQLearn with vLLM served models.
    """
    # Initialize tokenizer for a specific model
    tokenizer = get_tokenizer("vllm", "microsoft/phi-2")
    
    # Example context
    context = "Machine learning is"
    expert_response = " a subset of artificial intelligence"
    expert_token_ids = tokenizer.encode(expert_response)
    
    # In practice, this would call your vLLM server
    def vllm_model_callable(token_ids):
        # Mock implementation
        mock_logits = torch.randn(tokenizer.get_vocab_size())
        return expert_token_ids[0] if len(expert_token_ids) > 0 else 0, mock_logits
    
    # Student model outputs
    student_logits = torch.randn(tokenizer.get_vocab_size())
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    expert_log_prob = student_log_probs[expert_token_ids[0]]
    
    # Compute loss
    loss = iqlearn_token_loss(
        context,
        expert_token_ids[0],
        expert_log_prob,
        student_logits,
        vllm_model_callable,
        tokenizer,
        lambda_reg=0.1,
        gamma=0.99,
        num_mc_samples=10
    )
    
    return loss


if __name__ == "__main__":
    print("Testing IQLearn implementation with real tokenizers...")
    
    # Test with mock OpenAI setup
    if TIKTOKEN_AVAILABLE:
        print("\n1. Testing OpenAI tokenizer integration:")
        try:
            loss = example_openai_usage()
            print(f"   OpenAI IQLearn loss: {loss.item():.4f}")
        except Exception as e:
            print(f"   Error: {e}")
    else:
        print("\n1. Skipping OpenAI test (tiktoken not available)")
    
    # Test with vLLM/HuggingFace setup
    if TRANSFORMERS_AVAILABLE:
        print("\n2. Testing vLLM/HuggingFace tokenizer integration:")
        try:
            loss = example_vllm_usage()
            print(f"   vLLM IQLearn loss: {loss.item():.4f}")
        except Exception as e:
            print(f"   Error: {e}")
    else:
        print("\n2. Skipping vLLM test (transformers not available)")
    
    print("\nIQLearn implementation ready for use!")
