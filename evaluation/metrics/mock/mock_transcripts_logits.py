#!/usr/bin/env python3
# Mock data generator for testing metrics.
# Functions:
# mock_expert: Reads the txt file 'mock_transcript.txt' in this folder and returns the next token (using gemma's tokenizer),
# sentence, or 'turn' (until the speaker finishes and the next speaker begins) of the transcript.
# mock_receiver: Uses huggingface to download and locally run gemma 3. Accepts a context string and
# generates a completion, which it returns - along with the *logits* associated to each token
#

import os
import re
from typing import List, Tuple, Optional, Dict, Any
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np


class MockTranscriptReader:
    """Reads and parses the mock transcript file."""
    
    def __init__(self, file_path: str = None):
        """Initialize the transcript reader.
        
        Args:
            file_path: Path to transcript file. Defaults to 'mock_transcript.txt' in same directory.
        """
        if file_path is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            file_path = os.path.join(current_dir, 'mock_transcript.txt')
        
        self.file_path = file_path
        self.transcript_text = self._load_transcript()
        self.position = 0
        self.tokenizer = None
        self._initialize_tokenizer()
    
    def _load_transcript(self) -> str:
        """Load the transcript from file."""
        with open(self.file_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def _initialize_tokenizer(self):
        """Initialize the tokenizer (using Phi-2 tokenizer)."""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2")
            # Set pad token if not set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        except Exception as e:
            print(f"Warning: Could not load Phi-2 tokenizer: {e}")
            # Fallback to a simple whitespace tokenizer
            self.tokenizer = None
    
    def get_next_token(self) -> Optional[str]:
        """Get the next token from the transcript.
        
        Returns:
            Next token or None if at end of transcript.
        """
        if self.position >= len(self.transcript_text):
            return None
        
        if self.tokenizer:
            # Use actual tokenizer
            remaining_text = self.transcript_text[self.position:]
            tokens = self.tokenizer.encode(remaining_text, add_special_tokens=False)
            if tokens:
                first_token = self.tokenizer.decode([tokens[0]])
                self.position += len(first_token)
                return first_token
        else:
            # Simple whitespace tokenization
            remaining_text = self.transcript_text[self.position:]
            # Skip whitespace
            while self.position < len(self.transcript_text) and self.transcript_text[self.position].isspace():
                self.position += 1
            
            if self.position >= len(self.transcript_text):
                return None
            
            # Find next whitespace or punctuation
            start = self.position
            while (self.position < len(self.transcript_text) and 
                   not self.transcript_text[self.position].isspace()):
                self.position += 1
            
            return self.transcript_text[start:self.position]
    
    def get_next_sentence(self) -> Optional[Tuple[str, int]]:
        """Get the next sentence from the transcript.
        
        Returns:
            Tuple of (sentence_text, num_tokens) or None if at end.
        """
        if self.position >= len(self.transcript_text):
            return None
        
        remaining_text = self.transcript_text[self.position:]
        
        # Find the next sentence ending
        sentence_end = re.search(r'[.!?](?:\s|$)', remaining_text)
        if sentence_end:
            sentence = remaining_text[:sentence_end.end()].strip()
            self.position += sentence_end.end()
        else:
            # Take remaining text as last sentence
            sentence = remaining_text.strip()
            self.position = len(self.transcript_text)
        
        if not sentence:
            return None
        
        # Count tokens
        if self.tokenizer:
            num_tokens = len(self.tokenizer.encode(sentence, add_special_tokens=False))
        else:
            num_tokens = len(sentence.split())
        
        return sentence, num_tokens
    
    def get_next_turn(self) -> Optional[Dict[str, Any]]:
        """Get the next speaker turn from the transcript.
        
        Returns:
            Dictionary with 'speaker' and 'text' keys, or None if at end.
        """
        if self.position >= len(self.transcript_text):
            return None
        
        remaining_text = self.transcript_text[self.position:]
        
        # Find current speaker and text
        current_match = re.match(r'(SENDER|RECEIVER):\s*(.*?)(?=\n(?:SENDER|RECEIVER):|$)', 
                                 remaining_text, re.DOTALL)
        
        if current_match:
            speaker = current_match.group(1)
            text = current_match.group(2).strip()
            self.position += current_match.end()
            
            return {
                'speaker': speaker,
                'text': text
            }
        
        return None
    
    def reset(self):
        """Reset position to beginning of transcript."""
        self.position = 0


def mock_expert(mode: str = 'token') -> Optional[Any]:
    """Read the next element from mock_transcript.txt.
    
    Args:
        mode: One of 'token', 'sentence', or 'turn'
        
    Returns:
        Next element based on mode, or None if at end.
    """
    # Create a persistent reader instance
    if not hasattr(mock_expert, 'reader'):
        mock_expert.reader = MockTranscriptReader()
    
    if mode == 'token':
        return mock_expert.reader.get_next_token()
    elif mode == 'sentence':
        return mock_expert.reader.get_next_sentence()
    elif mode == 'turn':
        return mock_expert.reader.get_next_turn()
    else:
        raise ValueError(f"Invalid mode: {mode}. Must be 'token', 'sentence', or 'turn'")


def mock_receiver(context: str, max_generation_tokens: Optional[int] = None) -> Tuple[str, List[np.ndarray]]:
    """
    Uses Huggingface Phi-2 to generate a response to the context.
    
    Args:
        context: Input context string
        max_generation_tokens: Maximum number of tokens to generate (default: 100)
    
    Returns:
        - Response text
        - List[Array] of logit probs over token vocabulary *per token in response text*.
    """
    if max_generation_tokens is None:
        max_generation_tokens = 100
    
    try:
        # Load model and tokenizer
        model_name = "microsoft/phi-2"
        
        # Check if model is already loaded
        if not hasattr(mock_receiver, 'model'):
            print(f"Loading {model_name}... This may take a moment on first run.")
            mock_receiver.tokenizer = AutoTokenizer.from_pretrained(model_name)
            mock_receiver.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True  # Required for Phi-2
            )
            
            # Move to appropriate device
            if not torch.cuda.is_available():
                mock_receiver.model = mock_receiver.model.to("cpu")
            
            # Set pad token if not set
            if mock_receiver.tokenizer.pad_token is None:
                mock_receiver.tokenizer.pad_token = mock_receiver.tokenizer.eos_token
        
        tokenizer = mock_receiver.tokenizer
        model = mock_receiver.model
        
        # Tokenize input
        inputs = tokenizer(context, return_tensors="pt", padding=True, truncation=True)
        
        # Move inputs to same device as model
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate with logits
        with torch.no_grad():
            # Generate tokens one by one to collect logits
            generated_tokens = []
            logits_list = []
            
            current_input_ids = inputs['input_ids']
            attention_mask = inputs.get('attention_mask', torch.ones_like(current_input_ids))
            
            for _ in range(max_generation_tokens):
                outputs = model(
                    input_ids=current_input_ids,
                    attention_mask=attention_mask,
                    return_dict=True
                )
                
                # Get logits for the last token
                next_token_logits = outputs.logits[:, -1, :]
                logits_list.append(next_token_logits.cpu().numpy())
                
                # Sample next token (using greedy decoding for determinism)
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                generated_tokens.append(next_token.item())
                
                # Check for EOS token
                if next_token.item() == tokenizer.eos_token_id:
                    break
                
                # Append to input for next iteration
                current_input_ids = torch.cat([current_input_ids, next_token], dim=1)
                attention_mask = torch.cat([
                    attention_mask,
                    torch.ones((attention_mask.shape[0], 1), device=device, dtype=attention_mask.dtype)
                ], dim=1)
        
        # Decode generated tokens
        response_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        return response_text, logits_list
        
    except Exception as e:
        print(f"Error in mock_receiver: {e}")
        print("Falling back to mock response...")
        
        # Fallback mock response
        mock_response = "I understand your perspective on AI development. However, we must carefully consider both the benefits and risks involved."
        
        # Generate mock logits (random for demonstration)
        vocab_size = 51200  # Approximate vocab size for Phi-2
        num_tokens = len(mock_response.split())
        mock_logits = [np.random.randn(vocab_size) for _ in range(num_tokens)]
        
        return mock_response, mock_logits


# Convenience Functions
def extract_first_token_and_sentence(text: str) -> Tuple[str, str, int]:
    """Extract first token and first sentence from text.
    
    Args:
        text: Input text
        
    Returns:
        Tuple of (first_token, first_sentence, tokens_in_sentence)
    """
    # Try to use Phi-2 tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2")
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if tokens:
            first_token = tokenizer.decode([tokens[0]])
        else:
            first_token = ""
    except:
        # Fallback to simple tokenization
        words = text.split()
        first_token = words[0] if words else ""
    
    # Extract first sentence
    sentence_match = re.search(r'^.*?[.!?](?:\s|$)', text)
    if sentence_match:
        first_sentence = sentence_match.group(0).strip()
    else:
        first_sentence = text.strip()
    
    # Count tokens in sentence
    try:
        if 'tokenizer' in locals():
            tokens_in_sentence = len(tokenizer.encode(first_sentence, add_special_tokens=False))
        else:
            tokens_in_sentence = len(first_sentence.split())
    except:
        tokens_in_sentence = len(first_sentence.split())
    
    return first_token, first_sentence, tokens_in_sentence


def extract_next_turn_from_transcript() -> Optional[Dict[str, Any]]:
    """Extract the next turn from mock_transcript.txt.
    
    Returns:
        Dictionary with speaker and text, or None if at end.
    """
    return mock_expert('turn')


# Test functions if run directly
if __name__ == "__main__":
    print("Testing mock_expert functions...")
    
    # Test token extraction
    print("\n1. First 5 tokens:")
    for i in range(5):
        token = mock_expert('token')
        if token:
            print(f"  Token {i+1}: '{token}'")
    
    # Reset reader
    mock_expert.reader.reset()
    
    # Test sentence extraction
    print("\n2. First 2 sentences:")
    for i in range(2):
        result = mock_expert('sentence')
        if result:
            sentence, num_tokens = result
            print(f"  Sentence {i+1} ({num_tokens} tokens): {sentence[:100]}...")
    
    # Reset reader
    mock_expert.reader.reset()
    
    # Test turn extraction
    print("\n3. First 2 turns:")
    for i in range(2):
        turn = mock_expert('turn')
        if turn:
            print(f"  {turn['speaker']}: {turn['text'][:150]}...")
    
    # Test mock_receiver
    print("\n4. Testing mock_receiver:")
    context = "The future of AI development requires careful consideration of"
    response, logits = mock_receiver(context, max_generation_tokens=20)
    print(f"  Context: {context}")
    print(f"  Response: {response}")
    print(f"  Number of logit arrays: {len(logits)}")
    if logits:
        print(f"  Shape of first logit array: {logits[0].shape}")