"""Sliding window chunking with configurable overlap"""

from typing import Dict, List, Optional, Any
from .base_chunker import BaseChunker, Chunk
from ..utils.tokenizer import get_token_counter


class SlidingWindowChunker(BaseChunker):
    """
    Sliding window chunker with configurable overlap and stride.
    
    Creates overlapping chunks to ensure context continuity at boundaries.
    Particularly useful when important information might span chunk boundaries.
    
    Key features:
    - Configurable overlap percentage
    - Ensures no information is lost at boundaries
    - Good for dense documents where context matters everywhere
    
    Tradeoffs:
    - Higher storage/processing costs due to redundancy
    - More chunks to process during retrieval
    - Overlap may include duplicate information
    
    Use cases:
    - Dense technical documents
    - Legal documents where every detail matters
    - When you're unsure where important context boundaries are
    """
    
    def __init__(self, max_chunk_size: int = 512, overlap: int = 100):
        """
        Initialize sliding window chunker.
        
        Args:
            max_chunk_size: Window size in tokens
            overlap: Overlap between windows in tokens
            
        Design Decision: Default 100 token overlap (~20%) balances
        context continuity with storage efficiency.
        """
        super().__init__(max_chunk_size, overlap)
        
        # Stride = window_size - overlap
        self.stride = max_chunk_size - overlap
        
        if self.stride <= 0:
            raise ValueError("Overlap must be less than max_chunk_size")
    
    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """
        Create overlapping chunks using sliding window approach.
        
        Algorithm:
        1. Tokenize entire document
        2. Slide window of max_chunk_size with stride
        3. Create overlapping chunks
        4. Track which chunks overlap for potential retrieval optimization
        
        Args:
            text: Input document text
            metadata: Optional document-level metadata
            
        Returns:
            List of overlapping chunks
        """
        self.reset()
        
        if not text.strip():
            return []
        
        tokenizer = get_token_counter()
        tokens = tokenizer.encode(text)
        
        chunks = []
        
        for i in range(0, len(tokens), self.stride):
            # Extract window
            chunk_tokens = tokens[i:i + self.max_chunk_size]
            
            if not chunk_tokens:
                break
            
            # Decode to text
            chunk_text = tokenizer.decode(chunk_tokens)
            
            # Calculate positions
            start_pos = len(tokenizer.decode(tokens[:i]))
            end_pos = start_pos + len(chunk_text)
            
            # Track overlap relationships
            chunk_meta = (metadata or {}).copy()
            
            # Mark which previous chunk this overlaps with
            if chunks:
                chunk_meta['overlaps_with'] = chunks[-1].chunk_id
                chunk_meta['overlap_tokens'] = self.overlap
            
            chunk = self._create_chunk(
                text=chunk_text,
                start_pos=start_pos,
                end_pos=end_pos,
                metadata=chunk_meta,
                token_count=len(chunk_tokens)
            )
            
            chunks.append(chunk)
        
        return chunks


class SentenceAwareSlidingWindowChunker(BaseChunker):
    """
    Hybrid approach: sliding window that respects sentence boundaries.
    
    Combines the benefits of:
    - Sliding window: guaranteed overlap and continuity
    - Semantic chunking: clean sentence boundaries
    
    This is a more sophisticated approach that tries to get the best
    of both worlds.
    """
    
    def __init__(self, max_chunk_size: int = 512, overlap: int = 100,
                 sentence_aware: bool = True):
        """
        Initialize sentence-aware sliding window chunker.
        
        Args:
            max_chunk_size: Target chunk size
            overlap: Target overlap size
            sentence_aware: Whether to adjust boundaries to sentence edges
        """
        super().__init__(max_chunk_size, overlap)
        self.sentence_aware = sentence_aware
    
    def _split_into_sentences(self, text: str) -> List[tuple[str, int]]:
        """
        Split text into sentences with token counts.
        
        Returns:
            List of (sentence, token_count) tuples
        """
        import re
        
        sentence_pattern = r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!|\n)\s+'
        sentences = re.split(sentence_pattern, text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        tokenizer = get_token_counter()
        return [(sent, tokenizer.count(sent)) for sent in sentences]
    
    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """
        Create overlapping chunks at sentence boundaries.
        
        Algorithm:
        1. Split into sentences
        2. Use sliding window over sentences (not tokens)
        3. Accumulate sentences until reaching max_chunk_size
        4. Slide by stride sentences
        
        Args:
            text: Input document text
            metadata: Optional document-level metadata
            
        Returns:
            List of sentence-bounded overlapping chunks
        """
        self.reset()
        
        if not text.strip():
            return []
        
        sentences = self._split_into_sentences(text)
        if not sentences:
            return []
        
        chunks = []
        i = 0
        current_pos = 0
        
        while i < len(sentences):
            # Accumulate sentences for this chunk
            chunk_sentences = []
            chunk_tokens = 0
            chunk_start_pos = current_pos
            
            j = i
            while j < len(sentences) and chunk_tokens < self.max_chunk_size:
                sent_text, sent_tokens = sentences[j]
                
                # If adding this sentence exceeds max, decide whether to include
                if chunk_tokens + sent_tokens > self.max_chunk_size:
                    if chunk_sentences:  # We have some sentences already
                        break
                    # Include oversized sentence anyway to avoid empty chunk
                
                chunk_sentences.append(sent_text)
                chunk_tokens += sent_tokens
                j += 1
            
            if not chunk_sentences:
                break
            
            # Create chunk
            chunk_text = " ".join(chunk_sentences)
            chunk_end_pos = chunk_start_pos + len(chunk_text)
            
            chunk_meta = (metadata or {}).copy()
            if chunks:
                chunk_meta['overlaps_with'] = chunks[-1].chunk_id
            
            chunk = self._create_chunk(
                text=chunk_text,
                start_pos=chunk_start_pos,
                end_pos=chunk_end_pos,
                metadata=chunk_meta,
                token_count=chunk_tokens
            )
            
            chunks.append(chunk)
            
            # Calculate stride in sentences
            # Try to move forward by stride tokens worth of sentences
            stride_tokens = 0
            sentences_to_skip = 0
            for k in range(i, j):
                _, sent_tokens = sentences[k]
                stride_tokens += sent_tokens
                sentences_to_skip += 1
                if stride_tokens >= self.max_chunk_size - self.overlap:
                    break
            
            # Move forward
            i += max(1, sentences_to_skip)
            
            # Update position
            for k in range(sentences_to_skip):
                if i - sentences_to_skip + k < len(sentences):
                    current_pos += len(sentences[i - sentences_to_skip + k][0]) + 1
        
        return chunks
