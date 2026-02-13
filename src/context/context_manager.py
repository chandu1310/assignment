"""Context preservation and management for chunks"""

from typing import Dict, List, Optional, Any
from ..chunkers.base_chunker import Chunk


class ContextManager:
    """
    Manages context preservation across chunks.
    
    Provides utilities for:
    1. Adding contextual information to chunks
    2. Building context chains for hierarchical documents
    3. Extracting and propagating metadata
    4. Managing cross-references between chunks
    
    This class can be used to post-process chunks from any chunker
    to enhance them with additional context.
    """
    
    def __init__(self):
        """Initialize context manager"""
        self.chunk_index: Dict[int, Chunk] = {}
        self.thread_index: Dict[str, List[Chunk]] = {}
    
    def index_chunks(self, chunks: List[Chunk]) -> None:
        """
        Build indices for efficient context lookup.
        
        Args:
            chunks: List of chunks to index
        """
        self.chunk_index = {c.chunk_id: c for c in chunks}
        
        # Build thread index
        self.thread_index = {}
        for chunk in chunks:
            if chunk.thread_id:
                if chunk.thread_id not in self.thread_index:
                    self.thread_index[chunk.thread_id] = []
                self.thread_index[chunk.thread_id].append(chunk)
    
    def add_parent_context(self, chunks: List[Chunk], 
                          parent_metadata: Dict[str, Any]) -> List[Chunk]:
        """
        Add parent-level context to all chunks.
        
        Useful for adding document-level metadata (e.g., case file info,
        document title, date range) to every chunk.
        
        Args:
            chunks: Chunks to enhance
            parent_metadata: Metadata to add
            
        Returns:
            Enhanced chunks
        """
        for chunk in chunks:
            chunk.metadata.update(parent_metadata)
        
        return chunks
    
    def build_context_chain(self, chunks: List[Chunk], 
                           chain_length: int = 3) -> List[Chunk]:
        """
        Build context chains linking related chunks.
        
        For each chunk, track the previous N chunks to enable
        "context expansion" during retrieval.
        
        Args:
            chunks: Chunks to link
            chain_length: Number of previous chunks to reference
            
        Returns:
            Chunks with context chains
        """
        for i, chunk in enumerate(chunks):
            # Reference previous chunks
            previous_ids = []
            for j in range(max(0, i - chain_length), i):
                previous_ids.append(chunks[j].chunk_id)
            
            if previous_ids:
                chunk.metadata['previous_chunks'] = previous_ids
            
            # Reference next chunks
            next_ids = []
            for j in range(i + 1, min(len(chunks), i + chain_length + 1)):
                next_ids.append(chunks[j].chunk_id)
            
            if next_ids:
                chunk.metadata['next_chunks'] = next_ids
        
        return chunks
    
    def resolve_cross_references(self, chunks: List[Chunk]) -> List[Chunk]:
        """
        Analyze and resolve cross-references between chunks.
        
        Uses reference detection to link chunks that reference each other.
        This enables "related chunks" expansion during retrieval.
        
        Args:
            chunks: Chunks to analyze
            
        Returns:
            Chunks with resolved references
        """
        self.index_chunks(chunks)
        
        # Build a simple name index for reference resolution
        name_to_chunks: Dict[str, List[int]] = {}
        
        for chunk in chunks:
            # Extract names from metadata
            if 'participant1' in chunk.metadata:
                name = chunk.metadata['participant1']
                if name not in name_to_chunks:
                    name_to_chunks[name] = []
                name_to_chunks[name].append(chunk.chunk_id)
            
            if 'participant2' in chunk.metadata:
                name = chunk.metadata['participant2']
                if name not in name_to_chunks:
                    name_to_chunks[name] = []
                name_to_chunks[name].append(chunk.chunk_id)
        
        # For each chunk with references, try to resolve them
        for chunk in chunks:
            if not chunk.references:
                continue
            
            related_chunks = set()
            
            for reference in chunk.references:
                # Try to find name mentions in reference
                for name, chunk_ids in name_to_chunks.items():
                    if name.lower() in reference.lower():
                        related_chunks.update(chunk_ids)
            
            if related_chunks:
                # Remove self-reference
                related_chunks.discard(chunk.chunk_id)
                chunk.metadata['related_chunks'] = list(related_chunks)
        
        return chunks
    
    def add_thread_summary(self, chunks: List[Chunk]) -> List[Chunk]:
        """
        Add thread-level summary information to chunks.
        
        For each thread, calculate statistics and add to chunk metadata:
        - Total messages in thread
        - Thread position (chunk N of M in thread)
        - Thread participants
        
        Args:
            chunks: Chunks to enhance
            
        Returns:
            Chunks with thread summaries
        """
        self.index_chunks(chunks)
        
        # Calculate thread statistics
        thread_stats = {}
        for thread_id, thread_chunks in self.thread_index.items():
            thread_stats[thread_id] = {
                'total_chunks': len(thread_chunks),
                'total_tokens': sum(c.token_count for c in thread_chunks),
                'participants': thread_chunks[0].metadata.get('participants', 'Unknown'),
            }
        
        # Add stats to each chunk
        for chunk in chunks:
            if chunk.thread_id and chunk.thread_id in thread_stats:
                stats = thread_stats[chunk.thread_id]
                chunk.metadata['thread_stats'] = stats
                
                # Add position in thread
                thread_chunks = self.thread_index[chunk.thread_id]
                position = thread_chunks.index(chunk) + 1
                chunk.metadata['thread_position'] = f"{position}/{stats['total_chunks']}"
        
        return chunks
    
    def create_enhanced_context_prefix(self, chunk: Chunk, 
                                      include_stats: bool = True) -> str:
        """
        Create an enhanced context prefix with additional information.
        
        Args:
            chunk: Chunk to create prefix for
            include_stats: Include thread statistics
            
        Returns:
            Enhanced context prefix
        """
        parts = []
        
        # Basic context
        if 'participants' in chunk.metadata:
            parts.append(f"Messages between {chunk.metadata['participants']}")
        
        # Thread position
        if include_stats and 'thread_position' in chunk.metadata:
            parts.append(f"Position: {chunk.metadata['thread_position']}")
        
        # Device and case info
        if 'device' in chunk.metadata:
            parts.append(f"Device: {chunk.metadata['device']}")
        
        if 'case_number' in chunk.metadata:
            parts.append(f"Case: #{chunk.metadata['case_number']}")
        
        # Page range
        if chunk.page_range:
            start, end = chunk.page_range
            parts.append(f"Pages: {start}-{end}")
        
        # Cross-references indicator
        if chunk.references:
            parts.append(f"References: {len(chunk.references)} cross-refs")
        
        if parts:
            return "[Context: " + " | ".join(parts) + "]"
        
        return ""
    
    def get_expanded_context(self, chunk: Chunk, 
                            chunks_before: int = 1,
                            chunks_after: int = 1) -> str:
        """
        Get expanded context for a chunk by including surrounding chunks.
        
        Useful during retrieval to provide more context to the LLM.
        
        Args:
            chunk: Target chunk
            chunks_before: Number of chunks to include before
            chunks_after: Number of chunks to include after
            
        Returns:
            Expanded context text
        """
        parts = []
        
        # Add previous chunks
        if 'previous_chunks' in chunk.metadata:
            prev_ids = chunk.metadata['previous_chunks'][-chunks_before:]
            for chunk_id in prev_ids:
                if chunk_id in self.chunk_index:
                    prev_chunk = self.chunk_index[chunk_id]
                    parts.append(f"[Previous context]\n{prev_chunk.text}\n")
        
        # Add main chunk
        parts.append(f"[Main content]\n{chunk.get_full_text()}\n")
        
        # Add next chunks
        if 'next_chunks' in chunk.metadata:
            next_ids = chunk.metadata['next_chunks'][:chunks_after]
            for chunk_id in next_ids:
                if chunk_id in self.chunk_index:
                    next_chunk = self.chunk_index[chunk_id]
                    parts.append(f"[Following context]\n{next_chunk.text}\n")
        
        return "\n".join(parts)
