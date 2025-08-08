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
    Simplified IQLearn step loss using teacher forcing for next state.
    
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


def expected_future_token_value(
    context: str,
    model_callable: Callable,
    student_logit_vector: torch.Tensor,
    tokenizer: TokenizerWrapper,
    num_monte_carlo_runs: int = 100,
    temperature: float = 1.0,
    gamma: float = 0.99
) -> torch.Tensor:
    """
    Compute expected future value through Monte Carlo sampling.
    
    Args:
        context: Current context string
        model_callable: Function (context_tokens) -> (next_token, logit_vector)
        student_logit_vector: Current logits for next token [vocab_size]
        tokenizer: Tokenizer wrapper instance
        num_monte_carlo_runs: Number of MC samples
        temperature: Sampling temperature
        gamma: Discount factor for future value
        
    Returns:
        Expected future value (scalar tensor)
    """
    avg_value = torch.tensor(0.0)
    
    # Encode context once
    context_tokens = tokenizer.encode(context)
    
    for _ in range(num_monte_carlo_runs):
        # Sample next token from student distribution
        next_token_id = sample_from_logits(student_logit_vector, temperature)
        
        # Prepare input for model
        extended_context = context_tokens + [next_token_id]
        
        # Get model prediction for future state
        # Model should return (predicted_token_id, logit_vector)
        _, future_logit_vector = model_callable(extended_context)
        
        # Compute value of future state
        future_value = state_value_from_logits(future_logit_vector)
        
        # Accumulate discounted value
        avg_value += gamma * future_value
    
    return avg_value / num_monte_carlo_runs


def iqlearn_token_loss(
    context: str,
    expert_token_id: int,
    student_log_prob_for_expert_token: torch.Tensor,
    student_logit_vector: torch.Tensor,
    model_callable: Callable,
    tokenizer: TokenizerWrapper,
    lambda_reg: float = 0.1,
    gamma: float = 0.99,
    num_mc_samples: int = 100
) -> torch.Tensor:
    """
    Single sequence implementation of Eq 14 from Wulfmeier2024.
    
    Computes IQLearn loss for language modeling with chi^2 divergence.
    
    Args:
        context: String context/history
        expert_token_id: Expert's chosen token ID
        student_log_prob_for_expert_token: Log probability of expert token under student
        student_logit_vector: Student's full logit vector [vocab_size]
        model_callable: Function for future value computation
        tokenizer: Tokenizer wrapper
        lambda_reg: Regularization parameter (trades off state value vs policy preference)
        gamma: Discount factor for future rewards
        num_mc_samples: Number of Monte Carlo samples for expectation
        
    Returns:
        IQLearn loss (scalar tensor)
        
    Example:
        >>> # OpenAI model
        >>> tokenizer = get_tokenizer("openai", "gpt-4")
        >>> context = "The weather today is"
        >>> expert_token_id = tokenizer.encode(" sunny")[0]
        >>> 
        >>> # Assuming you have model outputs
        >>> loss = iqlearn_token_loss(
        ...     context, expert_token_id, log_prob, logits,
        ...     model_fn, tokenizer, lambda_reg=0.1
        ... )
    """
    # Compute current state value
    current_value = state_value_from_logits(student_logit_vector)
    
    # Compute expected future value
    expected_future_value = expected_future_token_value(
        context, model_callable, student_logit_vector, 
        tokenizer, num_mc_samples, gamma=gamma
    )
    
    # Regularization term (chi^2 divergence term)
    regularization_term = (
        current_value / lambda_reg + student_log_prob_for_expert_token - expected_future_value
    ) ** 2
    
    # MLE term (standard language modeling loss)
    mle_term = -student_log_prob_for_expert_token
    
    # Combined loss
    loss = lambda_reg * regularization_term + mle_term
    
    return loss


def iqlearn_batch_loss(
    contexts: List[str],
    expert_token_ids: List[int],
    student_log_probs: torch.Tensor,
    student_logits: torch.Tensor,
    model_callable: Callable,
    tokenizer: TokenizerWrapper,
    lambda_reg: float = 0.1,
    gamma: float = 0.99,
    num_mc_samples: int = 100
) -> torch.Tensor:
    """
    Batch version of IQLearn loss computation.
    
    Args:
        contexts: List of context strings
        expert_token_ids: List of expert token IDs
        student_log_probs: Log probabilities [batch_size]
        student_logits: Logit vectors [batch_size, vocab_size]
        model_callable: Model function
        tokenizer: Tokenizer wrapper
        lambda_reg: Regularization parameter
        gamma: Discount factor
        num_mc_samples: MC samples for expectation
        
    Returns:
        Average loss over batch
    """
    batch_size = len(contexts)
    total_loss = torch.tensor(0.0)
    
    for i in range(batch_size):
        loss = iqlearn_token_loss(
            contexts[i],
            expert_token_ids[i],
            student_log_probs[i],
            student_logits[i],
            model_callable,
            tokenizer,
            lambda_reg,
            gamma,
            num_mc_samples
        )
        total_loss += loss
    
    return total_loss / batch_size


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