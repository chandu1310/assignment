"""Base class for all chunking strategies"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from ..utils.tokenizer import count_tokens


@dataclass
class Chunk:
    """
    Represents a single chunk of text with metadata.
    
    Design Decision: Rich metadata model enables:
    1. Context preservation across document distance
    2. Support for analytical queries (counting, filtering)
    3. Cross-reference resolution
    4. Retrieval ranking improvements
    """
    
    # Core content
    text: str
    chunk_id: int
    
    # Position tracking
    start_pos: int  # Character position in original document
    end_pos: int
    page_range: Optional[tuple[int, int]] = None  # (start_page, end_page)
    
    # Token metrics
    token_count: int = 0
    
    # Hierarchical context
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Context preservation
    context_prefix: Optional[str] = None  # Injected context for standalone understanding
    parent_chunk_id: Optional[int] = None
    thread_id: Optional[str] = None  # For conversation threading
    
    # Cross-references
    references: List[str] = field(default_factory=list)  # Detected references to other sections
    
    def __post_init__(self):
        """Calculate token count if not provided"""
        if self.token_count == 0:
            self.token_count = count_tokens(self.get_full_text())
    
    def get_full_text(self) -> str:
        """
        Get the complete chunk text including context prefix.
        
        Returns:
            Full text for embedding or LLM processing
        """
        if self.context_prefix:
            return f"{self.context_prefix}\n\n{self.text}"
        return self.text
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert chunk to dictionary for serialization"""
        return {
            'chunk_id': self.chunk_id,
            'text': self.text,
            'full_text': self.get_full_text(),
            'start_pos': self.start_pos,
            'end_pos': self.end_pos,
            'page_range': self.page_range,
            'token_count': self.token_count,
            'metadata': self.metadata,
            'context_prefix': self.context_prefix,
            'parent_chunk_id': self.parent_chunk_id,
            'thread_id': self.thread_id,
            'references': self.references,
        }
    
    def __repr__(self) -> str:
        """Human-readable representation"""
        preview = self.text[:50] + "..." if len(self.text) > 50 else self.text
        return f"Chunk(id={self.chunk_id}, tokens={self.token_count}, text='{preview}')"


class BaseChunker(ABC):
    """
    Abstract base class for all chunking strategies.
    
    Design Pattern: Strategy pattern allows easy comparison of different
    chunking approaches while maintaining consistent interface.
    """
    
    def __init__(self, max_chunk_size: int = 512, overlap: int = 50):
        """
        Initialize chunker with size constraints.
        
        Args:
            max_chunk_size: Maximum tokens per chunk
            overlap: Token overlap between consecutive chunks
            
        Design Decision: Default 512 tokens balances:
        - Most embedding models support 512+ tokens
        - Small enough for focused retrieval
        - Large enough to maintain context
        """
        self.max_chunk_size = max_chunk_size
        self.overlap = overlap
        self.chunk_counter = 0
    
    @abstractmethod
    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """
        Split text into chunks according to strategy.
        
        Args:
            text: Input document text
            metadata: Optional document-level metadata
            
        Returns:
            List of Chunk objects
        """
        pass
    
    def _create_chunk(
        self,
        text: str,
        start_pos: int,
        end_pos: int,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Chunk:
        """
        Helper method to create a chunk with consistent ID assignment.
        
        Args:
            text: Chunk text content
            start_pos: Start character position
            end_pos: End character position
            metadata: Chunk-specific metadata
            **kwargs: Additional Chunk constructor arguments
            
        Returns:
            Configured Chunk object
        """
        chunk_id = self.chunk_counter
        self.chunk_counter += 1
        
        return Chunk(
            text=text,
            chunk_id=chunk_id,
            start_pos=start_pos,
            end_pos=end_pos,
            metadata=metadata or {},
            **kwargs
        )
    
    def reset(self):
        """Reset chunk counter for new document"""
        self.chunk_counter = 0
    
    def get_stats(self, chunks: List[Chunk]) -> Dict[str, Any]:
        """
        Calculate statistics about chunking results.
        
        Args:
            chunks: List of generated chunks
            
        Returns:
            Dictionary of statistics
        """
        if not chunks:
            return {}
        
        token_counts = [c.token_count for c in chunks]
        
        return {
            'total_chunks': len(chunks),
            'total_tokens': sum(token_counts),
            'avg_tokens_per_chunk': sum(token_counts) / len(chunks),
            'min_tokens': min(token_counts),
            'max_tokens': max(token_counts),
            'chunks_with_context': sum(1 for c in chunks if c.context_prefix),
            'chunks_with_references': sum(1 for c in chunks if c.references),
        }
    
    def __repr__(self) -> str:
        """String representation"""
        return f"{self.__class__.__name__}(max_size={self.max_chunk_size}, overlap={self.overlap})"
