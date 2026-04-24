"""
Hybrid GraphRAG + CoVe Pipeline
================================

This module stitches together the GraphRAG question answering pipeline with the
Chain-of-Verification (CoVe) loop. Its purpose is to demonstrate an end-to-end
system that builds a knowledge graph from a query, retrieves relevant context,
generates a draft answer with privacy-aware hybrid inference and then runs a
verification/refinement pass using the CoVe pipeline. The result is a
hallucination-resistant answer accompanied by provenance and privacy
metadata.

This component addresses several of the research gaps identified in the
project:

* **Hallucination Mitigation** – by leveraging GraphRAG for structured
  retrieval and CoVe for claim verification, the system catches and
  corrects unsupported facts in the draft answer.
* **Hybrid Architecture** – it uses the existing HybridInference class to
  route queries between the local (on-device) model and the cloud, based on
  PII detection.
* **Provenance & GDPR Alignment** – provenance information from the
  verification step is propagated alongside the final answer, and PII
  detection ensures that sensitive data is not routed to the cloud.

Example
-------
```python
from src.hybrid_cove_pipeline import HybridCovePipeline
from src.knowledge_graph.graphrag_pipeline import GraphRAGPipeline
from src.cloud_verification.cove_pipeline_with_provenance import CoVePipeline

# Initialise individual components
graphrag = GraphRAGPipeline(
    local_model_path="models/llama-2-7b-chat.Q4_K_M.gguf",
    kg_db_path="graphrag_kg.db",
    pii_threshold=0.5,
    multi_hop_depth=2,
)
cove = CoVePipeline(use_graphrag=False)  # GraphRAG retrieval is done up front

# Compose into a unified system
pipeline = HybridCovePipeline(graphrag, cove)

result = pipeline.process("When was Albert Einstein born?")
print(result['final_answer'])
```

Note: this example assumes that the local model and knowledge graph DB are
available. If the local model is missing, HybridInference will route all
queries to the cloud.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Any

from src.knowledge_graph.graphrag_pipeline import GraphRAGPipeline, GraphRAGResult
from src.cloud_verification.cove_pipeline_with_provenance import CoVePipeline, CoVeResult

logger = logging.getLogger(__name__)


@dataclass
class HybridCoveResult:
    """Container for the result of the combined GraphRAG + CoVe pipeline."""
    query: str
    draft_answer: str
    final_answer: str
    graphrag_result: GraphRAGResult
    cove_result: CoVeResult
    provenance: Dict
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'query': self.query,
            'draft_answer': self.draft_answer,
            'final_answer': self.final_answer,
            'graphrag_stats': {
                'kg_triples': self.graphrag_result.kg_stats['total_triples'],
                'entities_extracted': self.graphrag_result.kg_stats['entities_extracted'],
                'retrieval_count': self.graphrag_result.retrieval_stats['retrieval_count'],
                'inference_backend': self.graphrag_result.inference_result['backend']
            },
            'cove_stats': {
                'claims_extracted': len(self.cove_result.claims),
                'claims_supported': self.cove_result.verification_summary['supported'],
                'claims_refuted': self.cove_result.verification_summary['refuted'],
                'revisions_made': self.cove_result.revisions_made,
                'confidence': self.cove_result.overall_confidence
            },
            'provenance': self.provenance
        }


class HybridCovePipeline:
    """
    End-to-end pipeline combining GraphRAG retrieval, hybrid inference and
    Chain-of-Verification. Use this class to process a query through all
    stages and receive a refined answer with provenance and privacy
    information.
    """
    
    def __init__(self,
                 graphrag_pipeline: GraphRAGPipeline,
                 cove_pipeline: CoVePipeline,
                 top_k: int = 5,
                 max_tokens: int = 256):
        """
        Initialize the hybrid pipeline.
        
        Args:
            graphrag_pipeline: GraphRAG pipeline for KG building and retrieval
            cove_pipeline: CoVe pipeline for verification and refinement
            top_k: Number of triples to retrieve
            max_tokens: Max tokens for generation
        """
        self.graphrag_pipeline = graphrag_pipeline
        self.cove_pipeline = cove_pipeline
        self.top_k = top_k
        self.max_tokens = max_tokens
        
        logger.info("✅ HybridCovePipeline initialized")
        logger.info(f"   Top-K retrieval: {top_k}")
        logger.info(f"   Max tokens: {max_tokens}")
    
    def process(self, query: str) -> Dict:
        """
        Execute the combined pipeline on a single query.

        Steps:
        1. Build a multi-hop knowledge graph for the query.
        2. Retrieve context and generate a draft answer using hybrid inference.
        3. Run the CoVe verification loop to extract claims, verify them and
           refine the draft.
        4. Package the results into a dictionary including provenance and
           privacy metadata.

        Args:
            query: Natural language question from the user.

        Returns:
            A dictionary with keys:
            * `draft_answer`: the initial answer before verification
            * `final_answer`: the refined answer after verification
            * `graphrag_result`: dictionary representation of the GraphRAGResult
            * `cove_result`: verification metadata
            * `provenance`: provenance record from CoVe
        """
        logger.info(f"🚀 Processing query: '{query}'")
        
        # Step 1: GraphRAG pipeline (KG build, retrieval, draft generation)
        logger.info("📊 Step 1: GraphRAG - Building KG and generating draft answer")
        graphrag_result = self.graphrag_pipeline.process_query(
            query,
            max_entities=3,
            top_k_retrieval=self.top_k,
            max_tokens=self.max_tokens
        )
        draft_answer = graphrag_result.answer
        
        logger.info(f"   Draft answer: '{draft_answer[:100]}...'")
        logger.info(f"   KG entities: {len(graphrag_result.knowledge_graph.entities)}")
        logger.info(f"   KG triples: {len(graphrag_result.knowledge_graph.triples)}")
        logger.info(f"   Backend: {graphrag_result.backend_used}")
        
        # Step 2: Verification & refinement via CoVe
        logger.info("🔍 Step 2: CoVe - Verifying claims and refining answer")
        cove_result = self.cove_pipeline.verify_and_refine(
            generated_text=draft_answer,
            original_query=query
        )
        
        final_answer = cove_result.refined_answer
        
        logger.info(f"   Final answer: '{final_answer[:100]}...'")
        logger.info(f"   Claims verified: {len(cove_result.claims)}")
        logger.info(f"   Revisions made: {cove_result.revisions_made}")
        logger.info(f"   Confidence: {cove_result.overall_confidence:.2f}")
        
        # Step 3: Build unified provenance record
        logger.info("🔐 Step 3: Building unified provenance record")
        provenance_record = {
            'graphrag': {
                'kg_triples': len(graphrag_result.knowledge_graph.triples),
                'entities_extracted': len(graphrag_result.knowledge_graph.entities),
                'multi_hop_depth': 0,  # Not tracked in current GraphRAGResult
                'retrieval_count': len(graphrag_result.retrieved_context.kg_triples),
                'inference_backend': graphrag_result.backend_used,
                'pii_detected': graphrag_result.pii_score > 0.5
            },
            'cove': {
                'overall_confidence': cove_result.overall_confidence,
                'revisions_made': cove_result.revisions_made,
                'claims_extracted': len(cove_result.claims),
                'claims_supported': cove_result.verification_summary['supported'],
                'claims_refuted': cove_result.verification_summary['refuted'],
                'verification_summary': cove_result.verification_summary,
            },
            'provenance_id': cove_result.provenance_record.provenance_id if cove_result.provenance_record else None,
            'content_hash': cove_result.provenance_record.content_hash if cove_result.provenance_record else None,
            'signature': cove_result.provenance_record.signature if cove_result.provenance_record else None,
            'evidence_sources': len(cove_result.evidence_sources) if cove_result.evidence_sources else 0
        }
        
        logger.info("✅ Pipeline complete!")
        
        return {
            'query': query,
            'draft_answer': draft_answer,
            'final_answer': final_answer,
            'graphrag_result': graphrag_result.to_dict(),
            'cove_result': cove_result,
            'provenance': provenance_record
        }


# Example usage
if __name__ == "__main__":
    print("=" * 70)
    print("Hybrid GraphRAG + CoVe Pipeline - Demo")
    print("=" * 70)
    
    from .knowledge_graph.graphrag_pipeline import GraphRAGPipeline
    from .cloud_verification.cove_pipeline_with_provenance import CoVePipeline
    
    # Initialize components
    print("\n1️⃣  Initializing GraphRAG pipeline...")
    graphrag = GraphRAGPipeline(
        local_model_path="models/llama-2-7b-chat.Q4_K_M.gguf",
        kg_db_path="graphrag_kg.db",
        pii_threshold=0.5,
        multi_hop_depth=2
    )
    
    print("2️⃣  Initializing CoVe pipeline...")
    cove = CoVePipeline(use_graphrag=False)
    
    print("3️⃣  Creating unified pipeline...")
    pipeline = HybridCovePipeline(graphrag, cove, top_k=5, max_tokens=256)
    
    # Test query
    query = "What is the capital of France?"
    
    print(f"\n4️⃣  Processing query: '{query}'")
    result = pipeline.process(query)
    
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    
    print(f"\n📝 Draft Answer: {result['draft_answer']}")
    print(f"✍️  Final Answer: {result['final_answer']}")
    
    print(f"\n📊 GraphRAG Stats:")
    print(f"   KG Triples: {result['provenance']['graphrag']['kg_triples']}")
    print(f"   Entities: {result['provenance']['graphrag']['entities_extracted']}")
    print(f"   Backend: {result['provenance']['graphrag']['inference_backend']}")
    
    print(f"\n🔍 CoVe Stats:")
    print(f"   Claims: {result['provenance']['cove']['claims_extracted']}")
    print(f"   Supported: {result['provenance']['cove']['claims_supported']}")
    print(f"   Refuted: {result['provenance']['cove']['claims_refuted']}")
    print(f"   Revisions: {result['provenance']['cove']['revisions_made']}")
    print(f"   Confidence: {result['provenance']['cove']['overall_confidence']:.2%}")
    
    print(f"\n🔐 Provenance:")
    print(f"   ID: {result['provenance']['provenance_id']}")
    print(f"   Evidence Sources: {result['provenance']['evidence_sources']}")
