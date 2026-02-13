"""Fixed-size chunking strategy - baseline implementation"""

from typing import Dict, List, Optional, Any
from .base_chunker import BaseChunker, Chunk
from ..utils.tokenizer import get_token_counter


class FixedSizeChunker(BaseChunker):
    """
    Naive fixed-size chunking strategy that splits text at token boundaries.
    
    This serves as a baseline for comparison. It demonstrates the problems
    with naive chunking:
    - Breaks context arbitrarily
    - Splits sentences and paragraphs
    - No semantic awareness
    - Loses document structure
    
    However, it's fast and predictable, making it useful for:
    - Performance baseline
    - Uniform chunk size requirements
    - Simple documents without structure
    """
    
    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """
        Split text into fixed-size chunks with optional overlap.
        
        Algorithm:
        1. Tokenize entire document
        2. Split tokens into fixed-size windows
        3. Decode tokens back to text
        4. Create chunks with position tracking
        
        Args:
            text: Input document text
            metadata: Optional document-level metadata
            
        Returns:
            List of fixed-size chunks
        """
        self.reset()
        
        if not text.strip():
            return []
        
        tokenizer = get_token_counter()
        tokens = tokenizer.encode(text)
        
        chunks = []
        stride = self.max_chunk_size - self.overlap
        
        # Ensure positive stride
        if stride <= 0:
            stride = self.max_chunk_size
        
        for i in range(0, len(tokens), stride):
            # Extract token window
            chunk_tokens = tokens[i:i + self.max_chunk_size]
            
            # Decode back to text
            chunk_text = tokenizer.decode(chunk_tokens)
            
            # Calculate approximate character positions
            # Note: This is approximate because tokenization isn't 1:1 with characters
            start_pos = len(tokenizer.decode(tokens[:i]))
            end_pos = start_pos + len(chunk_text)
            
            chunk = self._create_chunk(
                text=chunk_text,
                start_pos=start_pos,
                end_pos=end_pos,
                metadata=metadata.copy() if metadata else {},
                token_count=len(chunk_tokens)
            )
            
            chunks.append(chunk)
        
        return chunks


class FixedSizeCharChunker(BaseChunker):
    """
    Alternative fixed-size chunker that splits by characters instead of tokens.
    
    Faster than token-based splitting but less accurate for LLM context windows.
    Useful for very large documents where token encoding overhead is significant.
    """
    
    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """
        Split text into chunks of approximately max_chunk_size tokens.
        
        Uses character-based splitting with token estimation for speed.
        
        Args:
            text: Input document text
            metadata: Optional document-level metadata
            
        Returns:
            List of character-based chunks
        """
        self.reset()
        
        if not text.strip():
            return []
        
        # Approximate: 4 characters per token
        chars_per_chunk = self.max_chunk_size * 4
        overlap_chars = self.overlap * 4
        stride = chars_per_chunk - overlap_chars
        
        if stride <= 0:
            stride = chars_per_chunk
        
        chunks = []
        
        for i in range(0, len(text), stride):
            chunk_text = text[i:i + chars_per_chunk]
            
            chunk = self._create_chunk(
                text=chunk_text,
                start_pos=i,
                end_pos=i + len(chunk_text),
                metadata=metadata.copy() if metadata else {}
            )
            
            chunks.append(chunk)
        
        return chunks
