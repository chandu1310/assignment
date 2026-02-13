"""Main execution script for chunking evaluation"""

import argparse
import json
from pathlib import Path
from typing import List, Tuple

from src.chunkers import (
    BaseChunker,
    FixedSizeChunker,
    SemanticChunker,
    HierarchicalChunker,
    SlidingWindowChunker
)
from src.evaluation import ChunkingEvaluator
from src.context import ContextManager


def load_document(file_path: str) -> str:
    """Load document from file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def save_results(results: List, output_path: str = "evaluation_results.json"):
    """Save evaluation results to JSON"""
    serializable_results = [r.to_dict() for r in results]
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")


def demonstrate_chunking(chunker: BaseChunker, text: str, 
                        chunker_name: str, num_examples: int = 3):
    """
    Demonstrate chunking by showing example chunks.
    
    Args:
        chunker: Chunker to demonstrate
        text: Document text
        chunker_name: Name for display
        num_examples: Number of example chunks to show
    """
    print(f"\n{'='*80}")
    print(f"DEMONSTRATION: {chunker_name}")
    print(f"{'='*80}")
    
    chunks = chunker.chunk(text)
    
    print(f"\nGenerated {len(chunks)} chunks")
    print(f"\nShowing first {min(num_examples, len(chunks))} chunks:\n")
    
    for i, chunk in enumerate(chunks[:num_examples]):
        print(f"\n--- Chunk {i+1} (ID: {chunk.chunk_id}) ---")
        print(f"Tokens: {chunk.token_count}")
        print(f"Position: {chunk.start_pos}-{chunk.end_pos}")
        
        if chunk.context_prefix:
            print(f"Context Prefix: {chunk.context_prefix}")
        
        if chunk.metadata:
            print(f"Metadata: {json.dumps(chunk.metadata, indent=2)}")
        
        if chunk.thread_id:
            print(f"Thread ID: {chunk.thread_id}")
        
        if chunk.references:
            print(f"Cross-references: {chunk.references}")
        
        # Show full text
        full_text = chunk.get_full_text()
        preview = full_text[:300] + "..." if len(full_text) > 300 else full_text
        print(f"\nFull Text:\n{preview}")
        print("-" * 80)


def create_chunkers() -> List[Tuple[str, BaseChunker]]:
    """
    Create instances of all chunking strategies to compare.
    
    Returns:
        List of (name, chunker) tuples
    """
    # Common parameters
    max_size = 512
    overlap = 50
    
    return [
        ("Fixed-Size (Baseline)", FixedSizeChunker(
            max_chunk_size=max_size,
            overlap=overlap
        )),
        
        ("Semantic (Sentence-Aware)", SemanticChunker(
            max_chunk_size=max_size,
            overlap=overlap,
            min_chunk_size=100
        )),
        
        ("Hierarchical (Context-Aware)", HierarchicalChunker(
            max_chunk_size=max_size,
            overlap=overlap,
            min_chunk_size=100,
            context_overhead=100
        )),
        
        ("Sliding Window", SlidingWindowChunker(
            max_chunk_size=max_size,
            overlap=overlap
        )),
    ]


def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(
        description="Evaluate different document chunking strategies"
    )
    parser.add_argument(
        '--file',
        type=str,
        default='data/sample_evidence_large.txt',
        help='Path to document file'
    )
    parser.add_argument(
        '--chunker',
        type=str,
        choices=['fixed', 'semantic', 'hierarchical', 'sliding', 'all'],
        default='all',
        help='Which chunker to use'
    )
    parser.add_argument(
        '--evaluate',
        action='store_true',
        help='Run full evaluation'
    )
    parser.add_argument(
        '--demonstrate',
        action='store_true',
        help='Show example chunks'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='evaluation_results.json',
        help='Output file for results'
    )
    
    args = parser.parse_args()
    
    # Load document
    print(f"Loading document: {args.file}")
    document = load_document(args.file)
    document_name = Path(args.file).stem
    
    print(f"Document loaded: {len(document)} characters")
    
    # Create chunkers
    all_chunkers = create_chunkers()
    
    # Filter chunkers if specific one requested
    if args.chunker != 'all':
        chunker_map = {
            'fixed': 'Fixed-Size',
            'semantic': 'Semantic',
            'hierarchical': 'Hierarchical',
            'sliding': 'Sliding'
        }
        selected_name = chunker_map[args.chunker]
        all_chunkers = [(name, chunker) for name, chunker in all_chunkers 
                       if selected_name in name]
    
    # Demonstration mode
    if args.demonstrate:
        for name, chunker in all_chunkers:
            demonstrate_chunking(chunker, document, name, num_examples=3)
        return
    
    # Evaluation mode (default)
    print("\n" + "="*80)
    print("STARTING EVALUATION")
    print("="*80)
    
    evaluator = ChunkingEvaluator()
    results = evaluator.compare_strategies(all_chunkers, document, document_name)
    
    # Print comparison
    evaluator.print_comparison(results)
    
    # Save results
    if args.evaluate or args.output:
        save_results(results, args.output)
    
    # Additional analysis
    print("\n" + "="*80)
    print("KEY FINDINGS")
    print("="*80)
    
    # Find best performer in each category
    best_context = max(results, key=lambda r: r.context_preservation_score)
    best_retrieval = max(results, key=lambda r: r.retrieval_accuracy)
    best_coherence = max(results, key=lambda r: r.semantic_coherence)
    fastest = min(results, key=lambda r: r.execution_time)
    
    print(f"\n✓ Best Context Preservation: {best_context.strategy_name} "
          f"({best_context.context_preservation_score:.1f})")
    print(f"✓ Best Retrieval Accuracy: {best_retrieval.strategy_name} "
          f"({best_retrieval.retrieval_accuracy:.1f})")
    print(f"✓ Best Semantic Coherence: {best_coherence.strategy_name} "
          f"({best_coherence.semantic_coherence:.1f})")
    print(f"✓ Fastest Execution: {fastest.strategy_name} "
          f"({fastest.execution_time:.4f}s)")
    
    # Recommendations
    print("\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)
    
    print("""
For evidence management use cases (like the Closure platform):

1. HIERARCHICAL CHUNKER is recommended because:
   ✓ Preserves critical context across document distance
   ✓ Supports analytical queries (counting, filtering by participants)
   ✓ Detects and marks cross-references
   ✓ Thread-aware chunking maintains conversation boundaries
   ✓ Metadata injection enables standalone chunk understanding

2. SEMANTIC CHUNKER is a good alternative if:
   ✓ Documents lack clear hierarchical structure
   ✓ Performance is critical (faster than hierarchical)
   ✓ Sentence boundaries are more important than thread boundaries

3. FIXED-SIZE CHUNKER should only be used for:
   ✓ Performance benchmarking
   ✓ Simple, uniform documents
   ✓ When context loss is acceptable

4. SLIDING WINDOW CHUNKER is best when:
   ✓ Context continuity at boundaries is critical
   ✓ Storage/processing overhead is acceptable
   ✓ You're unsure where important context boundaries are
    """)
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
