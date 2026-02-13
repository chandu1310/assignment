"""Evaluation framework for comparing chunking strategies"""

import time
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
from ..chunkers.base_chunker import BaseChunker, Chunk


@dataclass
class EvaluationResult:
    """Results from evaluating a chunking strategy"""
    
    strategy_name: str
    
    # Performance metrics
    execution_time: float
    total_chunks: int
    total_tokens: int
    avg_tokens_per_chunk: float
    min_tokens: int
    max_tokens: int
    
    # Context preservation metrics
    context_preservation_score: float
    chunks_with_context: int
    chunks_with_references: int
    
    # Retrieval metrics
    retrieval_accuracy: float
    semantic_coherence: float
    
    # Query-specific metrics
    semantic_query_score: float
    analytical_query_score: float
    hybrid_query_score: float
    
    # Additional stats
    additional_stats: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'strategy_name': self.strategy_name,
            'execution_time': self.execution_time,
            'total_chunks': self.total_chunks,
            'total_tokens': self.total_tokens,
            'avg_tokens_per_chunk': self.avg_tokens_per_chunk,
            'min_tokens': self.min_tokens,
            'max_tokens': self.max_tokens,
            'context_preservation_score': self.context_preservation_score,
            'chunks_with_context': self.chunks_with_context,
            'chunks_with_references': self.chunks_with_references,
            'retrieval_accuracy': self.retrieval_accuracy,
            'semantic_coherence': self.semantic_coherence,
            'semantic_query_score': self.semantic_query_score,
            'analytical_query_score': self.analytical_query_score,
            'hybrid_query_score': self.hybrid_query_score,
            'additional_stats': self.additional_stats,
        }


class ChunkingEvaluator:
    """
    Evaluates and compares different chunking strategies.
    
    Evaluation methodology:
    1. Context Preservation: Can chunks answer context questions standalone?
    2. Retrieval Accuracy: How well do chunks match relevant queries?
    3. Semantic Coherence: Are chunks semantically complete?
    4. Query Performance: How well do chunks support different query types?
    5. Efficiency: Time and resource usage
    """
    
    def __init__(self):
        """Initialize evaluator"""
        self.test_queries = self._create_test_queries()
    
    def _create_test_queries(self) -> List[Dict[str, Any]]:
        """
        Create test queries for different query types.
        
        Returns:
            List of test query specifications
        """
        return [
            # Semantic queries
            {
                'type': 'semantic',
                'query': 'messages about deals or transactions',
                'keywords': ['deal', 'business', 'transaction', 'money'],
                'expected_context': ['Aaron', 'Gilad', 'Marcus']
            },
            {
                'type': 'semantic',
                'query': 'warehouse discussions',
                'keywords': ['warehouse', 'location', 'storage', 'Industrial'],
                'expected_context': ['warehouse', 'plan']
            },
            {
                'type': 'semantic',
                'query': 'meeting arrangements',
                'keywords': ['meet', 'time', 'spot', 'location', '3pm', '4pm'],
                'expected_context': ['tomorrow', 'meeting']
            },
            
            # Analytical queries
            {
                'type': 'analytical',
                'query': 'count messages between Aaron and Gilad',
                'metadata_check': ['participants', 'participant1', 'participant2'],
                'expected_values': ['Aaron', 'Gilad']
            },
            {
                'type': 'analytical',
                'query': 'messages from iPhone 12',
                'metadata_check': ['device'],
                'expected_values': ['iPhone 12']
            },
            
            # Hybrid queries
            {
                'type': 'hybrid',
                'query': 'longest conversation about warehouse',
                'keywords': ['warehouse'],
                'metadata_check': ['thread_id', 'participants'],
                'requires_counting': True
            },
            
            # Context-dependent queries
            {
                'type': 'context',
                'query': 'who said bring the stuff',
                'keywords': ['bring', 'stuff'],
                'requires_context': True,
                'expected_context': ['Aaron', 'Marcus', 'participants']
            },
            {
                'type': 'context',
                'query': 'what Gilad said about warehouse',
                'keywords': ['Gilad', 'warehouse'],
                'requires_context': True,
                'expected_context': ['Gilad', 'warehouse']
            }
        ]
    
    def evaluate(self, chunker: BaseChunker, text: str, 
                document_name: str = "test_doc") -> EvaluationResult:
        """
        Evaluate a chunking strategy on a document.
        
        Args:
            chunker: Chunker to evaluate
            text: Document text
            document_name: Name for reporting
            
        Returns:
            Evaluation results
        """
        # Measure execution time
        start_time = time.time()
        chunks = chunker.chunk(text)
        execution_time = time.time() - start_time
        
        # Basic statistics
        stats = chunker.get_stats(chunks)
        
        # Context preservation score
        context_score = self._evaluate_context_preservation(chunks)
        
        # Retrieval accuracy
        retrieval_acc = self._evaluate_retrieval_accuracy(chunks, text)
        
        # Semantic coherence
        coherence = self._evaluate_semantic_coherence(chunks)
        
        # Query-specific scores
        semantic_score = self._evaluate_semantic_queries(chunks)
        analytical_score = self._evaluate_analytical_queries(chunks)
        hybrid_score = self._evaluate_hybrid_queries(chunks)
        
        return EvaluationResult(
            strategy_name=chunker.__class__.__name__,
            execution_time=execution_time,
            total_chunks=stats.get('total_chunks', 0),
            total_tokens=stats.get('total_tokens', 0),
            avg_tokens_per_chunk=stats.get('avg_tokens_per_chunk', 0),
            min_tokens=stats.get('min_tokens', 0),
            max_tokens=stats.get('max_tokens', 0),
            context_preservation_score=context_score,
            chunks_with_context=stats.get('chunks_with_context', 0),
            chunks_with_references=stats.get('chunks_with_references', 0),
            retrieval_accuracy=retrieval_acc,
            semantic_coherence=coherence,
            semantic_query_score=semantic_score,
            analytical_query_score=analytical_score,
            hybrid_query_score=hybrid_score,
            additional_stats={
                'document_name': document_name,
                'chunker_config': str(chunker)
            }
        )
    
    def _evaluate_context_preservation(self, chunks: List[Chunk]) -> float:
        """
        Evaluate how well chunks preserve context.
        
        Measures:
        - Presence of context prefixes
        - Metadata completeness
        - Standalone understandability
        
        Args:
            chunks: List of chunks to evaluate
            
        Returns:
            Score from 0-100
        """
        if not chunks:
            return 0.0
        
        score = 0.0
        total_checks = 0
        
        for chunk in chunks:
            # Check for context prefix
            if chunk.context_prefix:
                score += 1.0
            total_checks += 1
            
            # Check for participant information
            if 'participants' in chunk.metadata or \
               ('participant1' in chunk.metadata and 'participant2' in chunk.metadata):
                score += 1.0
            total_checks += 1
            
            # Check for thread ID
            if chunk.thread_id:
                score += 0.5
            total_checks += 0.5
            
            # Check for page range or position info
            if chunk.page_range or 'page_range' in chunk.metadata:
                score += 0.5
            total_checks += 0.5
        
        return (score / total_checks) * 100 if total_checks > 0 else 0.0
    
    def _evaluate_retrieval_accuracy(self, chunks: List[Chunk], 
                                    original_text: str) -> float:
        """
        Evaluate retrieval accuracy using test queries.
        
        Simulates semantic search by keyword matching.
        
        Args:
            chunks: List of chunks
            original_text: Original document
            
        Returns:
            Score from 0-100
        """
        if not chunks:
            return 0.0
        
        total_score = 0.0
        query_count = 0
        
        for query in self.test_queries:
            if query['type'] in ['semantic', 'context', 'hybrid']:
                # Find relevant chunks by keywords
                keywords = query.get('keywords', [])
                relevant_chunks = []
                
                for chunk in chunks:
                    chunk_text = chunk.get_full_text().lower()
                    if any(kw.lower() in chunk_text for kw in keywords):
                        relevant_chunks.append(chunk)
                
                if relevant_chunks:
                    # Check if retrieved chunks have required context
                    if query.get('requires_context', False):
                        expected = query.get('expected_context', [])
                        context_found = False
                        
                        for chunk in relevant_chunks:
                            full_text = chunk.get_full_text().lower()
                            if any(exp.lower() in full_text for exp in expected):
                                context_found = True
                                break
                        
                        total_score += 1.0 if context_found else 0.5
                    else:
                        total_score += 1.0
                else:
                    # No chunks found - check if query is actually in document
                    if any(kw.lower() in original_text.lower() for kw in keywords):
                        total_score += 0.0  # Should have found something
                    else:
                        continue  # Query not applicable to document
                
                query_count += 1
        
        return (total_score / query_count) * 100 if query_count > 0 else 0.0
    
    def _evaluate_semantic_coherence(self, chunks: List[Chunk]) -> float:
        """
        Evaluate semantic coherence of chunks.
        
        Measures:
        - Sentence boundary preservation
        - Paragraph structure
        - No mid-sentence breaks
        
        Args:
            chunks: List of chunks
            
        Returns:
            Score from 0-100
        """
        if not chunks:
            return 0.0
        
        coherent_chunks = 0
        
        for chunk in chunks:
            is_coherent = True
            text = chunk.text.strip()
            
            # Check if starts mid-sentence (lowercase start after space)
            if text and len(text) > 1:
                first_char = text[0]
                # Allow numbers, quotes, special chars at start
                if first_char.isalpha() and first_char.islower():
                    # Might be mid-sentence (unless after newline)
                    is_coherent = False
            
            # Check if ends mid-sentence (no sentence-ending punctuation)
            if text and not text[-1] in '.!?\n':
                # Check if it's just a short phrase (acceptable)
                if len(text.split()) > 10:
                    is_coherent = False
            
            if is_coherent:
                coherent_chunks += 1
        
        return (coherent_chunks / len(chunks)) * 100
    
    def _evaluate_semantic_queries(self, chunks: List[Chunk]) -> float:
        """Evaluate performance on semantic queries"""
        semantic_queries = [q for q in self.test_queries if q['type'] == 'semantic']
        
        if not semantic_queries:
            return 100.0
        
        score = 0.0
        for query in semantic_queries:
            keywords = query.get('keywords', [])
            found = any(
                any(kw.lower() in chunk.get_full_text().lower() for kw in keywords)
                for chunk in chunks
            )
            if found:
                score += 1.0
        
        return (score / len(semantic_queries)) * 100
    
    def _evaluate_analytical_queries(self, chunks: List[Chunk]) -> float:
        """Evaluate performance on analytical queries"""
        analytical_queries = [q for q in self.test_queries if q['type'] == 'analytical']
        
        if not analytical_queries:
            return 100.0
        
        score = 0.0
        for query in analytical_queries:
            metadata_fields = query.get('metadata_check', [])
            expected_values = query.get('expected_values', [])
            
            # Check if chunks have required metadata
            chunks_with_metadata = sum(
                1 for chunk in chunks
                if any(field in chunk.metadata for field in metadata_fields)
            )
            
            if chunks_with_metadata > 0:
                # Check if metadata contains expected values
                value_found = any(
                    any(
                        str(val).lower() in str(chunk.metadata.get(field, '')).lower()
                        for val in expected_values
                        for field in metadata_fields
                    )
                    for chunk in chunks
                )
                score += 1.0 if value_found else 0.5
            
        return (score / len(analytical_queries)) * 100 if analytical_queries else 100.0
    
    def _evaluate_hybrid_queries(self, chunks: List[Chunk]) -> float:
        """Evaluate performance on hybrid queries"""
        hybrid_queries = [q for q in self.test_queries if q['type'] == 'hybrid']
        
        if not hybrid_queries:
            return 100.0
        
        score = 0.0
        for query in hybrid_queries:
            # Check both semantic (keywords) and analytical (metadata) aspects
            keywords = query.get('keywords', [])
            metadata_fields = query.get('metadata_check', [])
            
            semantic_match = any(
                any(kw.lower() in chunk.get_full_text().lower() for kw in keywords)
                for chunk in chunks
            )
            
            metadata_present = any(
                any(field in chunk.metadata for field in metadata_fields)
                for chunk in chunks
            )
            
            if semantic_match and metadata_present:
                score += 1.0
            elif semantic_match or metadata_present:
                score += 0.5
        
        return (score / len(hybrid_queries)) * 100 if hybrid_queries else 100.0
    
    def compare_strategies(self, chunkers: List[Tuple[str, BaseChunker]], 
                          text: str, document_name: str = "test_doc") -> List[EvaluationResult]:
        """
        Compare multiple chunking strategies.
        
        Args:
            chunkers: List of (name, chunker) tuples
            text: Document text
            document_name: Document name
            
        Returns:
            List of evaluation results
        """
        results = []
        
        for name, chunker in chunkers:
            print(f"\nEvaluating {name}...")
            result = self.evaluate(chunker, text, document_name)
            results.append(result)
        
        return results
    
    def print_comparison(self, results: List[EvaluationResult]) -> None:
        """
        Print formatted comparison of results.
        
        Args:
            results: Evaluation results to compare
        """
        if not results:
            print("No results to display")
            return
        
        print("\n" + "="*100)
        print("CHUNKING STRATEGY COMPARISON")
        print("="*100)
        
        # Print header
        print(f"\n{'Strategy':<25} {'Time(s)':<10} {'Chunks':<10} {'Avg Tokens':<12} "
              f"{'Context':<10} {'Retrieval':<12} {'Coherence':<12}")
        print("-"*100)
        
        # Print results
        for result in results:
            print(f"{result.strategy_name:<25} "
                  f"{result.execution_time:<10.4f} "
                  f"{result.total_chunks:<10} "
                  f"{result.avg_tokens_per_chunk:<12.1f} "
                  f"{result.context_preservation_score:<10.1f} "
                  f"{result.retrieval_accuracy:<12.1f} "
                  f"{result.semantic_coherence:<12.1f}")
        
        print("\n" + "="*100)
        print("DETAILED QUERY PERFORMANCE")
        print("="*100)
        
        print(f"\n{'Strategy':<25} {'Semantic':<12} {'Analytical':<12} {'Hybrid':<12}")
        print("-"*100)
        
        for result in results:
            print(f"{result.strategy_name:<25} "
                  f"{result.semantic_query_score:<12.1f} "
                  f"{result.analytical_query_score:<12.1f} "
                  f"{result.hybrid_query_score:<12.1f}")
        
        print("\n" + "="*100)
