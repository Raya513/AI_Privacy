"""
Hybrid Retrieval Module

Combines knowledge graph retrieval with text-based retrieval for enhanced context.
SECURITY: Wraps all retrieved content with prompt injection defense.
"""

import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import requests

from src.knowledge_graph.kg_expander import KnowledgeGraph, KGExpander
from src.knowledge_graph.triple_ranker import TripleRanker, RankedTriple
from src.security.prompt_injection import wrap_untrusted_context, detect_prompt_injection

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RetrievedContext:
    """Retrieved context combining KG triples and text passages."""
    query: str
    kg_triples: List[RankedTriple]
    text_passages: List[Dict]
    combined_score: float
    
    def to_prompt_context(self, sanitize: bool = True) -> str:
        """
        Convert to prompt-ready context string.
        
        Args:
            sanitize: If True, wrap with injection defense (default: True)
            
        Returns:
            Formatted context string (sanitized if requested)
        """
        context_parts = []
        
        # Add KG facts
        if self.kg_triples:
            context_parts.append("Knowledge Graph Facts:")
            for i, rt in enumerate(self.kg_triples[:5], 1):
                t = rt.triple
                context_parts.append(
                    f"{i}. {t.subject} {t.predicate} {t.object} (confidence: {t.confidence:.2f})"
                )
        
        # Add text passages
        if self.text_passages:
            context_parts.append("\nRelevant Information:")
            for i, passage in enumerate(self.text_passages[:3], 1):
                context_parts.append(f"{i}. {passage['text'][:200]}...")
        
        context_str = "\n".join(context_parts)
        
        # TIER-1 SECURITY: Wrap untrusted retrieval content
        if sanitize:
            logger.info("🔒 Sanitizing retrieved content for prompt injection defense")
            # Check for injection patterns
            findings = detect_prompt_injection(context_str)
            if findings:
                logger.warning(f"⚠️  Found {len(findings)} potential injection patterns in retrieved content")
                for finding in findings[:3]:
                    logger.warning(f"   Pattern: {finding.pattern[:50]}...")
            
            # Wrap with security markers
            return wrap_untrusted_context([context_str])
        
        return context_str


class HybridRetriever:
    """Hybrid retrieval combining KG and text-based methods."""
    
    def __init__(self, kg_path: Optional[str] = None):
        """
        Initialize hybrid retriever.
        
        Args:
            kg_path: Path to knowledge graph database (optional)
        """
        self.kg_expander = KGExpander(db_path=kg_path or "knowledge_graph.db")
        self.triple_ranker = TripleRanker()
        self.session = requests.Session()
        # Set user agent to avoid Wikipedia 403 errors
        self.session.headers.update({
            'User-Agent': 'HybridLLMPrivacyResearch/1.0 (Educational Research Project)'
        })
        
        logger.info("✅ Hybrid Retriever initialized")
    
    def retrieve_from_kg(self, query: str, kg: KnowledgeGraph, 
                        top_k: int = 5) -> List[RankedTriple]:
        """
        Retrieve relevant triples from knowledge graph.
        
        Args:
            query: Query text
            kg: KnowledgeGraph to retrieve from
            top_k: Number of triples to retrieve
            
        Returns:
            List of RankedTriples
        """
        ranked_triples = self.triple_ranker.rank_knowledge_graph(query, kg, top_k=top_k)
        logger.info(f"Retrieved {len(ranked_triples)} triples from KG")
        return ranked_triples
    
    def retrieve_from_wikipedia(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Retrieve relevant text passages from Wikipedia.
        
        Args:
            query: Query text
            top_k: Number of passages to retrieve
            
        Returns:
            List of passage dicts with 'text', 'title', 'score'
        """
        try:
            # Search Wikipedia
            search_url = "https://en.wikipedia.org/w/api.php"
            params = {
                'action': 'query',
                'format': 'json',
                'list': 'search',
                'srsearch': query,
                'srlimit': top_k
            }
            
            response = self.session.get(search_url, params=params, timeout=5)
            response.raise_for_status()
            data = response.json()
            
            passages = []
            
            if 'query' in data and 'search' in data['query']:
                for i, result in enumerate(data['query']['search']):
                    # Get page content
                    content = self._get_wikipedia_content(result['title'])
                    
                    passages.append({
                        'title': result['title'],
                        'text': content,
                        'score': 1.0 / (i + 1)  # Simple ranking
                    })
            
            logger.info(f"Retrieved {len(passages)} Wikipedia passages")
            return passages
            
        except Exception as e:
            logger.warning(f"Wikipedia retrieval failed: {e}")
            return []
    
    def _get_wikipedia_content(self, title: str, max_chars: int = 500) -> str:
        """Get Wikipedia page content."""
        try:
            api_url = "https://en.wikipedia.org/w/api.php"
            params = {
                'action': 'query',
                'format': 'json',
                'titles': title,
                'prop': 'extracts',
                'exintro': True,
                'explaintext': True,
                'redirects': 1
            }
            
            response = self.session.get(api_url, params=params, timeout=5)
            response.raise_for_status()
            data = response.json()
            
            pages = data['query']['pages']
            page_id = list(pages.keys())[0]
            content = pages[page_id].get('extract', '')
            
            return content[:max_chars]
            
        except Exception as e:
            logger.warning(f"Failed to get Wikipedia content: {e}")
            return ""
    
    def hybrid_retrieve(self, query: str, kg: Optional[KnowledgeGraph] = None,
                       kg_weight: float = 0.6, top_k: int = 5) -> RetrievedContext:
        """
        Perform hybrid retrieval combining KG and text.
        
        Args:
            query: Query text
            kg: Pre-built KnowledgeGraph (optional, will expand from query if None)
            kg_weight: Weight for KG vs text (0-1, higher = more KG)
            top_k: Number of items to retrieve from each source
            
        Returns:
            RetrievedContext with combined results
        """
        # If no KG provided, expand from query
        if kg is None:
            logger.info("No KG provided, expanding from query...")
            kg = self.kg_expander.expand_from_text(query, max_entities=3)
        
        # Retrieve from KG
        kg_triples = self.retrieve_from_kg(query, kg, top_k=top_k)
        
        # Retrieve from text (Wikipedia)
        text_passages = self.retrieve_from_wikipedia(query, top_k=top_k)
        
        # Calculate combined score (simple weighted average)
        kg_score = sum(rt.relevance_score for rt in kg_triples) / len(kg_triples) if kg_triples else 0.0
        text_score = sum(p['score'] for p in text_passages) / len(text_passages) if text_passages else 0.0
        
        combined_score = kg_weight * kg_score + (1 - kg_weight) * text_score
        
        context = RetrievedContext(
            query=query,
            kg_triples=kg_triples,
            text_passages=text_passages,
            combined_score=combined_score
        )
        
        logger.info(f"Hybrid retrieval complete: {len(kg_triples)} triples + {len(text_passages)} passages")
        
        return context
    
    def format_context_for_llm(self, context: RetrievedContext, sanitize: bool = True) -> str:
        """
        Format retrieved context for LLM prompt with security wrapper.
        
        SECURITY: By default, wraps content with prompt injection defense.
        
        Args:
            context: RetrievedContext to format
            sanitize: Apply prompt injection defense (default: True)
            
        Returns:
            Formatted and sanitized context string
        """
        return context.to_prompt_context(sanitize=sanitize)


# Usage example and testing
if __name__ == "__main__":
    print("="*70)
    print("🔍 HYBRID RETRIEVAL TEST")
    print("="*70)
    
    # Initialize retriever
    retriever = HybridRetriever(kg_path="test_hybrid_retriever.db")
    
    # Test query
    query = "What did Albert Einstein discover?"
    
    print(f"\n📝 Query: {query}\n")
    print("🔍 Performing hybrid retrieval...\n")
    
    # Perform retrieval
    context = retriever.hybrid_retrieve(query, kg_weight=0.6, top_k=5)
    
    print(f"📊 Retrieval Statistics:")
    print(f"  KG Triples Retrieved: {len(context.kg_triples)}")
    print(f"  Text Passages Retrieved: {len(context.text_passages)}")
    print(f"  Combined Score: {context.combined_score:.3f}")
    
    print(f"\n🔗 Top KG Triples:")
    for i, rt in enumerate(context.kg_triples[:5], 1):
        t = rt.triple
        print(f"  {i}. {t.subject} --[{t.predicate}]-> {t.object}")
        print(f"     Relevance: {rt.relevance_score:.3f}")
    
    print(f"\n📄 Text Passages:")
    for i, passage in enumerate(context.text_passages, 1):
        print(f"  {i}. {passage['title']}")
        print(f"     {passage['text'][:100]}...")
        print(f"     Score: {passage['score']:.3f}")
    
    print(f"\n📋 Formatted Context for LLM:")
    print("-" * 70)
    formatted = retriever.format_context_for_llm(context)
    print(formatted)
