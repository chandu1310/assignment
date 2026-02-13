"""Token counting utilities for chunk size management"""

import tiktoken
from typing import Optional


class TokenCounter:
    """Handles token counting using tiktoken (OpenAI's tokenizer)"""
    
    def __init__(self, model: str = "gpt-3.5-turbo"):
        """
        Initialize tokenizer for a specific model.
        
        Args:
            model: Model name for encoding (default: gpt-3.5-turbo)
        
        Design Decision: Using tiktoken provides accurate token counts
        that match actual LLM context window calculations, rather than
        approximations based on word/character counts.
        """
        try:
            self.encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            # Fallback to cl100k_base (used by gpt-3.5/gpt-4)
            self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def count(self, text: str) -> int:
        """Count tokens in text"""
        return len(self.encoding.encode(text))
    
    def encode(self, text: str) -> list[int]:
        """Encode text to token IDs"""
        return self.encoding.encode(text)
    
    def decode(self, tokens: list[int]) -> str:
        """Decode token IDs back to text"""
        return self.encoding.decode(tokens)


# Global tokenizer instance for convenience
_default_counter: Optional[TokenCounter] = None


def get_token_counter() -> TokenCounter:
    """Get or create the default token counter"""
    global _default_counter
    if _default_counter is None:
        _default_counter = TokenCounter()
    return _default_counter


def count_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
    """
    Count tokens in text using tiktoken.
    
    Args:
        text: Input text
        model: Model name for tokenization
        
    Returns:
        Number of tokens
    """
    counter = TokenCounter(model)
    return counter.count(text)


def estimate_tokens(text: str) -> int:
    """
    Fast token estimation without loading tiktoken.
    Useful for initial size checks before precise counting.
    
    Rule of thumb: ~4 characters per token in English
    
    Args:
        text: Input text
        
    Returns:
        Estimated token count
    """
    return len(text) // 4
