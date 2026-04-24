"""
Complete GraphRAG Pipeline

Integrates entity linking, KG expansion, triple ranking, hybrid retrieval,
and LLM generation for privacy-preserving question answering.
"""

import logging
from typing import Dict, Optional, List
from dataclasses import dataclass
import time

from src.knowledge_graph.entity_linker import EntityLinker
from src.knowledge_graph.kg_expander import KGExpander, KnowledgeGraph
from src.knowledge_graph.hybrid_retriever import HybridRetriever, RetrievedContext
from src.hybrid_inference import HybridInference
from src.on_device.pii_detector import PIIDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class GraphRAGResult:
    """Result from GraphRAG pipeline."""
    query: str
    answer: str
    retrieved_context: RetrievedContext
    knowledge_graph: KnowledgeGraph
    pii_score: float
    backend_used: str  # 'local' or 'cloud'
    latency_ms: float
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'query': self.query,
            'answer': self.answer,
            'pii_score': self.pii_score,
            'backend': self.backend_used,
            'latency_ms': self.latency_ms,
            'kg_stats': {
                'entities': len(self.knowledge_graph.entities),
                'triples': len(self.knowledge_graph.triples)
            },
            'retrieval_stats': {
                'kg_triples': len(self.retrieved_context.kg_triples),
                'text_passages': len(self.retrieved_context.text_passages),
                'combined_score': self.retrieved_context.combined_score
            }
        }


class GraphRAGPipeline:
    """Complete GraphRAG pipeline for privacy-preserving QA."""
    
    def __init__(self, 
                 local_model_path: str,
                 kg_db_path: str = "graphrag_kg.db",
                 pii_threshold: float = 0.5):
        """
        Initialize GraphRAG pipeline.
        
        Args:
            local_model_path: Path to local GGUF model
            kg_db_path: Path to knowledge graph database
            pii_threshold: PII threshold for local routing
        """
        # Initialize components
        self.entity_linker = EntityLinker(use_spacy=True)
        self.kg_expander = KGExpander(db_path=kg_db_path)
        self.hybrid_retriever = HybridRetriever(kg_path=kg_db_path)
        self.hybrid_inference = HybridInference(
            local_model_path=local_model_path,
            pii_threshold=pii_threshold
        )
        self.pii_detector = PIIDetector()
        
        logger.info("✅ GraphRAG Pipeline initialized")
    
    def build_knowledge_graph(self, query: str, max_entities: int = 3) -> KnowledgeGraph:
        """
        Build knowledge graph from query.
        
        Args:
            query: User query
            max_entities: Maximum entities to expand
            
        Returns:
            KnowledgeGraph
        """
        logger.info(f"Building KG from query: {query}")
        kg = self.kg_expander.expand_from_text(query, max_entities=max_entities)
        logger.info(f"Built KG: {len(kg.entities)} entities, {len(kg.triples)} triples")
        return kg
    
    def retrieve_context(self, query: str, kg: KnowledgeGraph, 
                        top_k: int = 5) -> RetrievedContext:
        """
        Retrieve relevant context using hybrid retrieval.
        
        Args:
            query: User query
            kg: Knowledge graph
            top_k: Number of items to retrieve
            
        Returns:
            RetrievedContext
        """
        logger.info(f"Retrieving context for query...")
        context = self.hybrid_retriever.hybrid_retrieve(
            query=query,
            kg=kg,
            kg_weight=0.6,
            top_k=top_k
        )
        return context
    
    def generate_answer(self, query: str, context: RetrievedContext,
                       max_tokens: int = 256) -> Dict:
        """
        Generate answer using hybrid inference.
        
        Args:
            query: User query
            context: Retrieved context
            max_tokens: Maximum tokens to generate
            
        Returns:
            Dict with answer and metadata
        """
        # CRITICAL FIX: Analyze ONLY the original query for PII, not the enriched prompt
        # The enriched prompt contains Wikipedia content which has many entity references
        # that shouldn't affect routing decisions
        
        # First, check PII in the original query to determine routing
        query_pii_score = self.hybrid_inference.analyze_pii(query)
        
        # Format prompt with context (for generation, not PII analysis)
        formatted_context = self.hybrid_retriever.format_context_for_llm(context)
        
        # Llama-2 Chat format for proper instruction following
        # Note: llama.cpp adds <s> automatically, so we don't include it
        prompt = f"""[INST] <<SYS>>
You are a helpful assistant that provides direct, factual answers to questions based on the given context. Keep your answers concise and accurate.
<</SYS>>

Context:
{formatted_context}

Question: {query}

Provide a clear, direct answer to the question using only the information from the context above. [/INST]

Answer: """
        
        # Generate using hybrid inference, but override PII score with query-only analysis
        # This ensures routing is based on query sensitivity, not retrieved content
        result = self.hybrid_inference.generate(
            prompt, 
            max_tokens=max_tokens,
            override_pii_score=query_pii_score  # Use query PII, not prompt PII
        )
        
        logger.info(f"Generated answer using {result['backend']} backend")
        
        return result
    
    def process_query(self, query: str, 
                     max_entities: int = 3,
                     top_k_retrieval: int = 5,
                     max_tokens: int = 256) -> GraphRAGResult:
        """
        Complete GraphRAG processing pipeline.
        
        Args:
            query: User query
            max_entities: Max entities to expand in KG
            top_k_retrieval: Top-k items to retrieve
            max_tokens: Max tokens to generate
            
        Returns:
            GraphRAGResult
        """
        start_time = time.time()
        
        logger.info("="*70)
        logger.info(f"🚀 Processing query: {query}")
        logger.info("="*70)
        
        # Step 1: Build knowledge graph
        logger.info("\n📊 Step 1: Building Knowledge Graph...")
        kg = self.build_knowledge_graph(query, max_entities=max_entities)
        
        # Step 2: Retrieve relevant context
        logger.info("\n🔍 Step 2: Retrieving Context...")
        context = self.retrieve_context(query, kg, top_k=top_k_retrieval)
        
        # Step 3: Generate answer
        logger.info("\n💬 Step 3: Generating Answer...")
        generation_result = self.generate_answer(query, context, max_tokens=max_tokens)
        
        # Calculate latency
        latency_ms = (time.time() - start_time) * 1000
        
        # Create result
        result = GraphRAGResult(
            query=query,
            answer=generation_result['text'],
            retrieved_context=context,
            knowledge_graph=kg,
            pii_score=generation_result.get('pii_score', 0.0),
            backend_used=generation_result.get('backend', 'unknown'),
            latency_ms=latency_ms
        )
        
        logger.info("\n✅ GraphRAG processing complete!")
        logger.info(f"   Latency: {latency_ms:.2f} ms")
        logger.info(f"   Backend: {result.backend_used}")
        logger.info(f"   PII Score: {result.pii_score:.2f}")
        
        return result
    
    def print_result(self, result: GraphRAGResult):
        """Print formatted result."""
        print("\n" + "="*70)
        print("📋 GRAPHRAG RESULT")
        print("="*70)
        print(f"\n🔍 Query: {result.query}")
        print(f"\n💡 Answer:\n{result.answer}")
        print(f"\n📊 Statistics:")
        print(f"  - KG Entities: {len(result.knowledge_graph.entities)}")
        print(f"  - KG Triples: {len(result.knowledge_graph.triples)}")
        print(f"  - Retrieved Triples: {len(result.retrieved_context.kg_triples)}")
        print(f"  - Retrieved Passages: {len(result.retrieved_context.text_passages)}")
        print(f"  - Backend Used: {result.backend_used}")
        print(f"  - PII Score: {result.pii_score:.2f}")
        print(f"  - Latency: {result.latency_ms:.2f} ms")
        print("="*70)


# Usage example and testing
if __name__ == "__main__":
    print("="*70)
    print("🚀 GRAPHRAG PIPELINE TEST")
    print("="*70)
    
    # Initialize pipeline
    pipeline = GraphRAGPipeline(
        local_model_path="models\\llama-2-7b-chat.Q4_K_M.gguf",
        kg_db_path="test_graphrag.db",
        pii_threshold=0.5
    )
    
    # Test queries
    test_queries = [
        "What is the theory of relativity?",
        "Who discovered penicillin?",
        "What are the main contributions of Marie Curie?"
    ]
    
    print("\n🧪 Testing GraphRAG Pipeline:\n")
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*70}")
        print(f"Test {i}/{len(test_queries)}")
        print('='*70)
        
        try:
            # Process query
            result = pipeline.process_query(
                query=query,
                max_entities=2,
                top_k_retrieval=3,
                max_tokens=150
            )
            
            # Print result
            pipeline.print_result(result)
            
            # Small delay between queries
            time.sleep(1)
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*70)
    print("✅ GraphRAG pipeline test complete!")
