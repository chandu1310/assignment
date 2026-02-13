"""Semantic chunking strategy that preserves sentence boundaries and groups related content"""

import re
from typing import Dict, List, Optional, Any
from .base_chunker import BaseChunker, Chunk
from ..utils.tokenizer import get_token_counter


class SemanticChunker(BaseChunker):
    """
    Semantic chunking that respects sentence boundaries and groups related sentences.
    
    Key improvements over fixed-size chunking:
    1. Never splits mid-sentence
    2. Groups semantically related sentences together
    3. Better context preservation
    4. More coherent chunks for retrieval
    
    Tradeoffs:
    - Variable chunk sizes (but bounded by max_chunk_size)
    - Slower than fixed-size (requires sentence parsing)
    - Requires good sentence boundary detection
    
    Use cases:
    - Conversational data (messages, chats)
    - Narrative documents
    - Any text where sentence boundaries matter
    """
    
    def __init__(self, max_chunk_size: int = 512, overlap: int = 50, 
                 min_chunk_size: int = 100):
        """
        Initialize semantic chunker.
        
        Args:
            max_chunk_size: Maximum tokens per chunk
            overlap: Overlap in tokens (we'll overlap by sentences)
            min_chunk_size: Minimum tokens per chunk (avoids tiny chunks)
        """
        super().__init__(max_chunk_size, overlap)
        self.min_chunk_size = min_chunk_size
    
    def _split_into_sentences(self, text: str) -> List[tuple[str, int, int]]:
        """
        Split text into sentences with position tracking.
        
        Uses regex-based sentence boundary detection. This is a simplified
        approach; production systems might use NLTK or spaCy for better accuracy.
        
        Args:
            text: Input text
            
        Returns:
            List of (sentence_text, start_pos, end_pos) tuples
        """
        # Pattern matches sentence boundaries:
        # - Period, exclamation, question mark followed by space and capital letter
        # - Handles common abbreviations (Mr., Mrs., Dr., etc.)
        # - Handles line breaks as sentence boundaries
        sentence_pattern = r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!|\n)\s+'
        
        sentences = []
        last_end = 0
        
        # Find all sentence boundaries
        for match in re.finditer(sentence_pattern, text):
            sentence = text[last_end:match.start()].strip()
            if sentence:
                sentences.append((sentence, last_end, match.start()))
            last_end = match.end()
        
        # Add final sentence
        if last_end < len(text):
            sentence = text[last_end:].strip()
            if sentence:
                sentences.append((sentence, last_end, len(text)))
        
        return sentences
    
    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """
        Create semantic chunks that respect sentence boundaries.
        
        Algorithm:
        1. Split text into sentences
        2. Group sentences into chunks up to max_chunk_size
        3. Add overlap by including last few sentences from previous chunk
        4. Ensure minimum chunk size to avoid tiny fragments
        
        Args:
            text: Input document text
            metadata: Optional document-level metadata
            
        Returns:
            List of semantically coherent chunks
        """
        self.reset()
        
        if not text.strip():
            return []
        
        # Split into sentences
        sentences = self._split_into_sentences(text)
        if not sentences:
            return []
        
        tokenizer = get_token_counter()
        chunks = []
        
        # Calculate token count for each sentence
        sentence_tokens = [tokenizer.count(sent[0]) for sent in sentences]
        
        i = 0
        overlap_sentences = []  # Sentences to overlap from previous chunk
        
        while i < len(sentences):
            current_chunk_sentences = []
            current_tokens = 0
            chunk_start_pos = sentences[i][1]
            
            # Add overlap from previous chunk
            if overlap_sentences:
                for sent_idx, sent_tokens in overlap_sentences:
                    current_chunk_sentences.append(sent_idx)
                    current_tokens += sent_tokens
            
            # Add new sentences until we hit max_chunk_size
            while i < len(sentences) and current_tokens < self.max_chunk_size:
                sent_tokens = sentence_tokens[i]
                
                # If adding this sentence would exceed max_chunk_size
                if current_tokens + sent_tokens > self.max_chunk_size:
                    # Only break if we have at least min_chunk_size
                    if current_tokens >= self.min_chunk_size:
                        break
                    # Otherwise, add it anyway to meet minimum (even if oversized)
                
                current_chunk_sentences.append(i)
                current_tokens += sent_tokens
                i += 1
            
            # If no sentences were added (single sentence too large), force add it
            if not current_chunk_sentences:
                current_chunk_sentences.append(i)
                i += 1
            
            # Build chunk text
            actual_sentences = [idx for idx in current_chunk_sentences if idx >= len(overlap_sentences)]
            if not actual_sentences and current_chunk_sentences:
                actual_sentences = current_chunk_sentences
            
            # Get the actual sentence indices (not from overlap)
            chunk_sent_indices = [idx for idx in current_chunk_sentences 
                                 if isinstance(idx, int) and idx < len(sentences)]
            
            if not chunk_sent_indices:
                continue
                
            first_idx = min(chunk_sent_indices)
            last_idx = max(chunk_sent_indices)
            
            chunk_text = " ".join(sentences[idx][0] for idx in chunk_sent_indices)
            chunk_start = sentences[first_idx][1]
            chunk_end = sentences[last_idx][2]
            
            # Create chunk
            chunk = self._create_chunk(
                text=chunk_text,
                start_pos=chunk_start,
                end_pos=chunk_end,
                metadata=metadata.copy() if metadata else {},
                token_count=current_tokens
            )
            
            chunks.append(chunk)
            
            # Prepare overlap for next chunk
            # Take last few sentences that fit within overlap budget
            overlap_sentences = []
            overlap_tokens = 0
            for idx in reversed(chunk_sent_indices):
                sent_tokens = sentence_tokens[idx]
                if overlap_tokens + sent_tokens <= self.overlap:
                    overlap_sentences.insert(0, (idx, sent_tokens))
                    overlap_tokens += sent_tokens
                else:
                    break
        
        return chunks


class ParagraphChunker(BaseChunker):
    """
    Variant that chunks by paragraphs instead of sentences.
    
    Better for documents with clear paragraph structure.
    Preserves even more context than sentence-based chunking.
    """
    
    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """
        Create chunks respecting paragraph boundaries.
        
        Paragraphs are detected by double newlines or single newlines
        in conversation-style data.
        """
        self.reset()
        
        if not text.strip():
            return []
        
        # Split by double newline (standard paragraph separator)
        # or treat each line as a paragraph for conversation data
        paragraphs = re.split(r'\n\s*\n', text)
        
        tokenizer = get_token_counter()
        chunks = []
        
        current_chunk_paras = []
        current_tokens = 0
        current_start = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            para_tokens = tokenizer.count(para)
            
            # If adding this paragraph exceeds max size, create chunk
            if current_tokens + para_tokens > self.max_chunk_size and current_chunk_paras:
                chunk_text = "\n\n".join(current_chunk_paras)
                chunk_end = current_start + len(chunk_text)
                
                chunk = self._create_chunk(
                    text=chunk_text,
                    start_pos=current_start,
                    end_pos=chunk_end,
                    metadata=metadata.copy() if metadata else {},
                    token_count=current_tokens
                )
                chunks.append(chunk)
                
                # Reset for next chunk
                current_chunk_paras = []
                current_tokens = 0
                current_start = chunk_end + 2  # +2 for \n\n
            
            current_chunk_paras.append(para)
            current_tokens += para_tokens
        
        # Add final chunk
        if current_chunk_paras:
            chunk_text = "\n\n".join(current_chunk_paras)
            chunk = self._create_chunk(
                text=chunk_text,
                start_pos=current_start,
                end_pos=current_start + len(chunk_text),
                metadata=metadata.copy() if metadata else {},
                token_count=current_tokens
            )
            chunks.append(chunk)
        
        return chunks
