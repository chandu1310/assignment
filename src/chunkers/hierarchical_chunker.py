"""Hierarchical context-aware chunking for structured evidence documents"""

import re
from typing import Dict, List, Optional, Any, Tuple
from .base_chunker import BaseChunker, Chunk
from ..utils.tokenizer import get_token_counter


class HierarchicalChunker(BaseChunker):
    """
    Context-aware chunking designed specifically for evidence management documents.
    
    This chunker addresses the core challenges from the assignment:
    1. Context persistence across distance (metadata injection)
    2. Support for analytical queries (structured metadata extraction)
    3. Cross-reference detection
    4. Thread-aware chunking
    
    Key Features:
    - Detects conversation headers and maintains thread context
    - Injects contextual prefixes into each chunk
    - Extracts structured metadata (participants, devices, case numbers, page ranges)
    - Preserves thread boundaries
    - Detects and marks cross-references
    
    Example transformation:
        Original chunk (page 1847):
        "Yeah, I'll bring the stuff to the spot we discussed."
        
        Enhanced chunk:
        "[Context: Messages between Aaron and Marcus | Device: iPhone 12 | 
         Case: #2024-1847 | Pages: 1847-1850]
         
         Yeah, I'll bring the stuff to the spot we discussed."
    
    This enables the LLM to answer "Who is speaking?" even though the header
    is 1000 pages away.
    """
    
    def __init__(self, max_chunk_size: int = 512, overlap: int = 50,
                 min_chunk_size: int = 100, context_overhead: int = 100):
        """
        Initialize hierarchical chunker.
        
        Args:
            max_chunk_size: Maximum tokens per chunk
            overlap: Overlap between chunks in same thread
            min_chunk_size: Minimum chunk size
            context_overhead: Reserved tokens for context prefix
        """
        super().__init__(max_chunk_size, overlap)
        self.min_chunk_size = min_chunk_size
        self.context_overhead = context_overhead
        
        # Effective chunk size accounting for context prefix
        self.effective_chunk_size = max_chunk_size - context_overhead
    
    def _detect_conversation_header(self, text: str) -> Optional[Dict[str, Any]]:
        """
        Detect conversation thread headers in evidence documents.
        
        Patterns:
        - "Messages between X and Y"
        - "Extracted from Device: ..."
        - "Case #..."
        - Page numbers
        
        Args:
            text: Text to analyze (typically first few lines)
            
        Returns:
            Dictionary of extracted metadata or None
        """
        metadata = {}
        
        # Pattern: "Messages between X and Y"
        participants_pattern = r'Messages between\s+([A-Za-z]+)\s+and\s+([A-Za-z]+)'
        match = re.search(participants_pattern, text, re.IGNORECASE)
        if match:
            metadata['participant1'] = match.group(1)
            metadata['participant2'] = match.group(2)
            metadata['participants'] = f"{match.group(1)} and {match.group(2)}"
        
        # Pattern: "Extracted from Device: ..."
        device_pattern = r'Extracted from Device:\s*([^,\n]+)'
        match = re.search(device_pattern, text, re.IGNORECASE)
        if match:
            metadata['device'] = match.group(1).strip()
        
        # Pattern: "Case #..."
        case_pattern = r'Case\s*#?\s*([0-9\-]+)'
        match = re.search(case_pattern, text, re.IGNORECASE)
        if match:
            metadata['case_number'] = match.group(1)
        
        # Pattern: Page numbers
        page_pattern = r'Page\s+(\d+)'
        match = re.search(page_pattern, text, re.IGNORECASE)
        if match:
            metadata['start_page'] = int(match.group(1))
        
        return metadata if metadata else None
    
    def _detect_cross_references(self, text: str) -> List[str]:
        """
        Detect cross-references to other conversations or messages.
        
        Patterns:
        - "Like I told X..."
        - "Remember what Y said..."
        - "As discussed with Z..."
        - "Yesterday I mentioned..."
        
        Args:
            text: Chunk text
            
        Returns:
            List of detected reference phrases
        """
        references = []
        
        reference_patterns = [
            r'[Ll]ike I told ([A-Za-z]+)',
            r'[Rr]emember what ([A-Za-z]+) said',
            r'[Aa]s (?:I )?(?:told|discussed|mentioned) (?:with )?([A-Za-z]+)',
            r'([A-Za-z]+) said',
            r'(?:yesterday|earlier|before) (?:I|we) (?:mentioned|discussed|talked about)',
            r'[Aa]s mentioned (?:above|before|earlier)',
        ]
        
        for pattern in reference_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                references.append(match.group(0))
        
        return list(set(references))  # Remove duplicates
    
    def _create_context_prefix(self, metadata: Dict[str, Any]) -> str:
        """
        Create a context prefix from metadata.
        
        This prefix is injected at the start of each chunk to provide
        standalone context.
        
        Args:
            metadata: Thread/chunk metadata
            
        Returns:
            Formatted context string
        """
        parts = []
        
        if 'participants' in metadata:
            parts.append(f"Messages between {metadata['participants']}")
        
        if 'device' in metadata:
            parts.append(f"Device: {metadata['device']}")
        
        if 'case_number' in metadata:
            parts.append(f"Case: #{metadata['case_number']}")
        
        if 'page_range' in metadata:
            start, end = metadata['page_range']
            parts.append(f"Pages: {start}-{end}")
        
        if parts:
            return "[Context: " + " | ".join(parts) + "]"
        
        return ""
    
    def _split_into_threads(self, text: str) -> List[Tuple[str, Dict[str, Any], int, int]]:
        """
        Split document into conversation threads based on headers.
        
        Args:
            text: Full document text
            
        Returns:
            List of (thread_text, metadata, start_pos, end_pos) tuples
        """
        threads = []
        lines = text.split('\n')
        
        current_thread_lines = []
        current_metadata = {}
        current_start = 0
        thread_start_line = 0
        
        for i, line in enumerate(lines):
            # Check if this line is a header
            header_metadata = self._detect_conversation_header(line)
            
            if header_metadata and current_thread_lines:
                # Save previous thread
                thread_text = '\n'.join(current_thread_lines)
                thread_end = current_start + len(thread_text)
                threads.append((thread_text, current_metadata, current_start, thread_end))
                
                # Start new thread
                current_thread_lines = []
                current_metadata = header_metadata
                current_start = thread_end + 1  # +1 for newline
                thread_start_line = i
            elif header_metadata:
                # First thread
                current_metadata = header_metadata
                current_start = sum(len(l) + 1 for l in lines[:i])
                thread_start_line = i
            else:
                # Regular content line
                current_thread_lines.append(line)
        
        # Add final thread
        if current_thread_lines:
            thread_text = '\n'.join(current_thread_lines)
            thread_end = current_start + len(thread_text)
            threads.append((thread_text, current_metadata, current_start, thread_end))
        
        # If no threads detected, treat entire document as one thread
        if not threads:
            threads.append((text, {}, 0, len(text)))
        
        return threads
    
    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """
        Create hierarchical context-aware chunks.
        
        Algorithm:
        1. Split document into conversation threads
        2. For each thread, extract metadata
        3. Create context prefix from metadata
        4. Chunk thread content with semantic boundaries
        5. Inject context prefix into each chunk
        6. Detect cross-references
        7. Assign thread IDs for analytical queries
        
        Args:
            text: Input document text
            metadata: Optional document-level metadata
            
        Returns:
            List of context-enriched chunks
        """
        self.reset()
        
        if not text.strip():
            return []
        
        # Split into threads
        threads = self._split_into_threads(text)
        
        tokenizer = get_token_counter()
        all_chunks = []
        
        for thread_idx, (thread_text, thread_metadata, thread_start, thread_end) in enumerate(threads):
            if not thread_text.strip():
                continue
            
            # Create thread ID
            thread_id = f"thread_{thread_idx}"
            
            # Merge document and thread metadata
            chunk_metadata = {**(metadata or {}), **thread_metadata}
            
            # Create context prefix
            context_prefix = self._create_context_prefix(chunk_metadata)
            context_tokens = tokenizer.count(context_prefix) if context_prefix else 0
            
            # Chunk the thread content
            # Use sentence-based chunking within thread
            thread_chunks = self._chunk_thread_content(
                thread_text,
                thread_start,
                self.effective_chunk_size - context_tokens
            )
            
            # Enhance each chunk with context
            for chunk_text, start_pos, end_pos in thread_chunks:
                # Detect cross-references
                references = self._detect_cross_references(chunk_text)
                
                # Calculate page range if we have start page
                page_range = None
                if 'start_page' in chunk_metadata:
                    # Rough estimation: assume ~1000 chars per page
                    start_page = chunk_metadata['start_page'] + (start_pos - thread_start) // 1000
                    end_page = chunk_metadata['start_page'] + (end_pos - thread_start) // 1000
                    page_range = (start_page, max(start_page, end_page))
                    chunk_metadata['page_range'] = page_range
                
                chunk = self._create_chunk(
                    text=chunk_text,
                    start_pos=start_pos,
                    end_pos=end_pos,
                    metadata=chunk_metadata.copy(),
                    context_prefix=context_prefix,
                    thread_id=thread_id,
                    references=references,
                    page_range=page_range
                )
                
                all_chunks.append(chunk)
        
        return all_chunks
    
    def _chunk_thread_content(self, text: str, offset: int, 
                              max_size: int) -> List[Tuple[str, int, int]]:
        """
        Chunk a single thread's content using sentence boundaries.
        
        Args:
            text: Thread text
            offset: Character offset in original document
            max_size: Maximum tokens per chunk
            
        Returns:
            List of (chunk_text, start_pos, end_pos) tuples
        """
        # Split into sentences
        sentence_pattern = r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!|\n)\s+'
        sentences = re.split(sentence_pattern, text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        tokenizer = get_token_counter()
        chunks = []
        
        current_sentences = []
        current_tokens = 0
        current_start = offset
        
        for sentence in sentences:
            sentence_tokens = tokenizer.count(sentence)
            
            # If adding this sentence exceeds max, create chunk
            if current_tokens + sentence_tokens > max_size and current_sentences:
                chunk_text = " ".join(current_sentences)
                chunk_end = current_start + len(chunk_text)
                chunks.append((chunk_text, current_start, chunk_end))
                
                # Reset with overlap (last sentence)
                if self.overlap > 0 and current_sentences:
                    current_sentences = [current_sentences[-1]]
                    current_tokens = tokenizer.count(current_sentences[0])
                    current_start = chunk_end - len(current_sentences[0])
                else:
                    current_sentences = []
                    current_tokens = 0
                    current_start = chunk_end + 1
            
            current_sentences.append(sentence)
            current_tokens += sentence_tokens
        
        # Add final chunk
        if current_sentences:
            chunk_text = " ".join(current_sentences)
            chunk_end = current_start + len(chunk_text)
            chunks.append((chunk_text, current_start, chunk_end))
        
        return chunks
