"""
Triple Ranking Module

Ranks knowledge graph triples by relevance to queries for hybrid retrieval.
"""

import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import numpy as np
from collections import Counter
import re

from src.knowledge_graph.kg_expander import Triple, KnowledgeGraph

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import sentence-transformers for semantic similarity
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("sentence-transformers not available. Install with: pip install sentence-transformers")


@dataclass
class RankedTriple:
    """Triple with relevance score."""
    triple: Triple
    relevance_score: float
    ranking_features: Dict[str, float]


class TripleRanker:
    """Ranks triples by relevance to queries."""
    
    def __init__(self):
        """Initialize triple ranker."""
        self.query_cache = {}
        logger.info("✅ Triple Ranker initialized")
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization."""
        return re.findall(r'\b\w+\b', text.lower())
    
    def _calculate_text_overlap(self, query: str, triple: Triple) -> float:
        """
        Calculate text overlap between query and triple.
        
        Returns:
            Overlap score (0-1)
        """
        query_tokens = set(self._tokenize(query))
        
        # Combine triple elements
        triple_text = f"{triple.subject} {triple.predicate} {triple.object}"
        triple_tokens = set(self._tokenize(triple_text))
        
        if not query_tokens or not triple_tokens:
            return 0.0
        
        # Jaccard similarity
        intersection = len(query_tokens & triple_tokens)
        union = len(query_tokens | triple_tokens)
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_entity_score(self, query: str, triple: Triple) -> float:
        """
        Score based on entity presence in query.
        
        Returns:
            Entity score (0-1)
        """
        query_lower = query.lower()
        score = 0.0
        
        # Check if subject/object entities appear in query
        if triple.subject.lower() in query_lower:
            score += 0.5
        if triple.object.lower() in query_lower:
            score += 0.5
        
        return min(score, 1.0)
    
    def _calculate_confidence_score(self, triple: Triple) -> float:
        """
        Score based on triple confidence.
        
        Returns:
            Confidence score (0-1)
        """
        return triple.confidence
    
    def _calculate_source_score(self, triple: Triple) -> float:
        """
        Score based on triple source quality.
        
        Returns:
            Source score (0-1)
        """
        source_scores = {
            'wikipedia_categories': 0.9,
            'wikipedia_links': 0.8,
            'wikidata': 0.95,
            'wikipedia': 0.85,
            'unknown': 0.5
        }
        return source_scores.get(triple.source, 0.5)
    
    def _calculate_predicate_score(self, triple: Triple) -> float:
        """
        Score based on predicate informativeness.
        
        Returns:
            Predicate score (0-1)
        """
        # Some predicates are more informative than others
        informative_predicates = {
            'in_category': 0.6,
            'links_to': 0.5,
            'instance_of': 0.9,
            'part_of': 0.8,
            'located_in': 0.85,
            'works_at': 0.85,
            'born_in': 0.95,  # Increased for factual predicates
            'developed': 0.95,  # High score for creation predicates
            'received': 0.90,  # High score for award predicates
            'discovered': 0.95
        }
        return informative_predicates.get(triple.predicate, 0.5)
    
    def rank_triple(self, query: str, triple: Triple, weights: Dict[str, float] = None) -> RankedTriple:
        """
        Rank a single triple for relevance to query.
        
        Args:
            query: Query text
            triple: Triple to rank
            weights: Feature weights (optional)
            
        Returns:
            RankedTriple with score and features
        """
        if weights is None:
            weights = {
                'text_overlap': 0.25,
                'entity_score': 0.35,  # Increased: entity presence is crucial
                'confidence': 0.15,
                'source': 0.10,
                'predicate': 0.15
            }
        
        # Calculate features
        features = {
            'text_overlap': self._calculate_text_overlap(query, triple),
            'entity_score': self._calculate_entity_score(query, triple),
            'confidence': self._calculate_confidence_score(triple),
            'source': self._calculate_source_score(triple),
            'predicate': self._calculate_predicate_score(triple)
        }
        
        # Weighted sum
        relevance_score = sum(features[k] * weights[k] for k in features.keys())
        
        return RankedTriple(
            triple=triple,
            relevance_score=relevance_score,
            ranking_features=features
        )
    
    def rank_triples(self, query: str, triples: List[Triple], 
                     top_k: int = 10, weights: Dict[str, float] = None) -> List[RankedTriple]:
        """
        Rank multiple triples for relevance to query.
        
        Args:
            query: Query text
            triples: List of triples to rank
            top_k: Number of top triples to return
            weights: Feature weights (optional)
            
        Returns:
            List of top-k RankedTriples, sorted by relevance
        """
        # Rank each triple
        ranked_triples = []
        for triple in triples:
            ranked = self.rank_triple(query, triple, weights)
            ranked_triples.append(ranked)
        
        # Sort by relevance score
        ranked_triples.sort(key=lambda x: x.relevance_score, reverse=True)
        
        # Return top-k
        return ranked_triples[:top_k]
    
    def rank_knowledge_graph(self, query: str, kg: KnowledgeGraph, 
                            top_k: int = 10) -> List[RankedTriple]:
        """
        Rank all triples in a knowledge graph.
        
        Args:
            query: Query text
            kg: KnowledgeGraph to rank
            top_k: Number of top triples to return
            
        Returns:
            List of top-k RankedTriples
        """
        triples = list(kg.triples)
        return self.rank_triples(query, triples, top_k=top_k)
    
    def explain_ranking(self, ranked_triple: RankedTriple) -> str:
        """
        Generate human-readable explanation of ranking.
        
        Args:
            ranked_triple: RankedTriple to explain
            
        Returns:
            Explanation string
        """
        features = ranked_triple.ranking_features
        triple = ranked_triple.triple
        
        explanation = f"Triple: {triple.subject} --[{triple.predicate}]-> {triple.object}\n"
        explanation += f"Overall Relevance: {ranked_triple.relevance_score:.3f}\n"
        explanation += "Feature Scores:\n"
        for feature, score in features.items():
            explanation += f"  - {feature}: {score:.3f}\n"
        
        return explanation


# Usage example and testing
if __name__ == "__main__":
    print("="*70)
    print("🏆 TRIPLE RANKING TEST")
    print("="*70)
    
    # Create sample triples
    triples = [
        Triple(
            subject="Albert Einstein",
            predicate="in_category",
            object="Theoretical physicists",
            confidence=0.9,
            source="wikipedia_categories"
        ),
        Triple(
            subject="Albert Einstein",
            predicate="links_to",
            object="Theory of relativity",
            confidence=0.8,
            source="wikipedia_links"
        ),
        Triple(
            subject="Albert Einstein",
            predicate="links_to",
            object="Nobel Prize in Physics",
            confidence=0.85,
            source="wikipedia_links"
        ),
        Triple(
            subject="Albert Einstein",
            predicate="links_to",
            object="Germany",
            confidence=0.7,
            source="wikipedia_links"
        ),
        Triple(
            subject="Marie Curie",
            predicate="in_category",
            object="Nobel Prize winners",
            confidence=0.9,
            source="wikipedia_categories"
        )
    ]
    
    # Test query
    query = "Who developed the theory of relativity?"
    
    print(f"\n📝 Query: {query}\n")
    print(f"📊 Ranking {len(triples)} triples...\n")
    
    # Initialize ranker
    ranker = TripleRanker()
    
    # Rank triples
    ranked = ranker.rank_triples(query, triples, top_k=5)
    
    print("🏆 Top Ranked Triples:\n")
    print("-" * 70)
    
    for i, rt in enumerate(ranked, 1):
        print(f"\n{i}. Score: {rt.relevance_score:.3f}")
        print(f"   {rt.triple.subject} --[{rt.triple.predicate}]-> {rt.triple.object}")
        print(f"   Features:")
        for feature, score in rt.ranking_features.items():
            print(f"     {feature}: {score:.3f}")
    
    print("\n" + "="*70)
