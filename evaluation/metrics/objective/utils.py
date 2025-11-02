"""
Utility functions for tokenization and sampling in objective metrics.

Provides unified tokenizer support for OpenAI and vLLM/HuggingFace models.
"""

import torch
import torch.nn.functional as F
from typing import Optional, List

# Tokenizer imports for OpenAI and vLLM compatibility
try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    print("Warning: tiktoken not available. OpenAI tokenizer support disabled.")

try:
    from transformers import AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers not available. HuggingFace tokenizer support disabled.")


class TokenizerWrapper:
    """
    Unified tokenizer wrapper for OpenAI and vLLM/HuggingFace models.
    
    Supports:
    - OpenAI models via tiktoken
    - vLLM/HuggingFace models via transformers
    """
    
    def __init__(self, model_type: str = "openai", model_name: Optional[str] = None):
        """
        Initialize tokenizer based on model type.
        
        Args:
            model_type: Either "openai" or "vllm"/"huggingface"
            model_name: Model name for tokenizer selection
                       - For OpenAI: "gpt-4", "gpt-3.5-turbo", etc.
                       - For vLLM: HuggingFace model ID like "meta-llama/Llama-2-7b-hf"
        """
        self.model_type = model_type.lower()
        self.model_name = model_name
        self.tokenizer = None
        self.vocab_size = None
        
        if self.model_type == "openai":
            if not TIKTOKEN_AVAILABLE:
                raise ImportError("tiktoken required for OpenAI models. Install with: pip install tiktoken")
            self._init_openai_tokenizer()
        elif self.model_type in ["vllm", "huggingface"]:
            if not TRANSFORMERS_AVAILABLE:
                raise ImportError("transformers required for vLLM models. Install with: pip install transformers")
            self._init_huggingface_tokenizer()
        else:
            raise ValueError(f"Unknown model type: {model_type}. Use 'openai' or 'vllm'/'huggingface'")
    
    def _init_openai_tokenizer(self):
        """Initialize OpenAI tokenizer using tiktoken."""
        # Determine encoding based on model
        if self.model_name and "gpt-4" in self.model_name.lower():
            encoding_name = "cl100k_base"  # GPT-4 encoding
        elif self.model_name and "o1" in self.model_name.lower():
            encoding_name = "o200k_base"  # Newer OpenAI models
        else:
            encoding_name = "cl100k_base"  # Default to GPT-4 encoding
        
        try:
            self.tokenizer = tiktoken.get_encoding(encoding_name)
            self.vocab_size = self.tokenizer.n_vocab
        except Exception as e:
            print(f"Warning: Could not load encoding {encoding_name}, falling back to cl100k_base")
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
            self.vocab_size = self.tokenizer.n_vocab
    
    def _init_huggingface_tokenizer(self):
        """Initialize HuggingFace tokenizer for vLLM models."""
        if not self.model_name:
            raise ValueError("model_name required for vLLM/HuggingFace tokenizers")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.vocab_size = self.tokenizer.vocab_size
        
        # Set pad token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        if self.model_type == "openai":
            return self.tokenizer.encode(text)
        else:
            return self.tokenizer.encode(text, add_special_tokens=False)
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs to text."""
        if self.model_type == "openai":
            return self.tokenizer.decode(token_ids)
        else:
            return self.tokenizer.decode(token_ids, skip_special_tokens=True)
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size."""
        return self.vocab_size


def get_tokenizer(model_type: str = "openai", model_name: Optional[str] = None) -> TokenizerWrapper:
    """
    Factory function to create appropriate tokenizer.
    
    Args:
        model_type: "openai" or "vllm"/"huggingface"
        model_name: Model identifier
        
    Returns:
        TokenizerWrapper instance
        
    Examples:
        >>> # OpenAI tokenizer
        >>> tokenizer = get_tokenizer("openai", "gpt-4")
        >>> 
        >>> # vLLM tokenizer
        >>> tokenizer = get_tokenizer("vllm", "meta-llama/Llama-2-7b-hf")
    """
    return TokenizerWrapper(model_type, model_name)


def sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: Optional[float] = None
) -> int:
    """
    Sample a token from logit distribution.
    
    Args:
        logits: Logit vector [vocab_size]
        temperature: Sampling temperature (higher = more random)
        top_p: Nucleus sampling parameter (if provided)
        
    Returns:
        Sampled token ID
    """
    if temperature <= 0:
        # Greedy decoding
        return torch.argmax(logits).item()
    
    # Apply temperature
    logits = logits / temperature
    
    if top_p is not None and top_p < 1.0:
        # Nucleus sampling
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        
        # Find cutoff
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[indices_to_remove] = -float('inf')
    
    # Sample from distribution
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1).item()


def state_value_from_logits(logit_vector: torch.Tensor) -> torch.Tensor:
    """
    Compute state value from action-value logits.
    
    Assuming that the LLM's logits give a proxy for the state-action value function
    (up to some constant displacement), this sums over actions to get the state value.
    
    Uses LogSumExp for numerical stability.
    
    Args:
        logit_vector: Logits over vocabulary [vocab_size]
        
    Returns:
        State value (scalar tensor)
    """
    # Use logsumexp for numerical stability
    return torch.logsumexp(logit_vector, dim=-1)


# Export availability flags
__all__ = [
    'TokenizerWrapper',
    'get_tokenizer',
    'sample_from_logits',
    'state_value_from_logits',
    'TIKTOKEN_AVAILABLE',
    'TRANSFORMERS_AVAILABLE'
]