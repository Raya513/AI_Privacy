"""
Knowledge Graph Verification System

Enhanced knowledge graph-based verification to complement FEVER fact-checking
with structured knowledge representation and reasoning capabilities.
"""

import json
import networkx as nx
from typing import Dict, List, Optional, Set, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import logging
from datetime import datetime
import sqlite3
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
import rdflib
from rdflib import Graph, Literal, RDF, URIRef, Namespace
import requests
from collections import defaultdict

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RelationType(Enum):
    """Types of relationships in the knowledge graph."""
    IS_A = "is_a"
    PART_OF = "part_of"
    LOCATED_IN = "located_in"
    WORKS_FOR = "works_for"
    BORN_IN = "born_in"
    MARRIED_TO = "married_to"
    FOUNDED = "founded"
    CAPITAL_OF = "capital_of"
    CURRENCY_OF = "currency_of"
    SIMILAR_TO = "similar_to"
    CONTRADICTS = "contradicts"


@dataclass
class KnowledgeTriple:
    """A knowledge triple (subject, predicate, object)."""
    subject: str
    predicate: RelationType
    object: str
    confidence: float
    source: str
    timestamp: str


@dataclass
class GraphVerificationResult:
    """Result of knowledge graph verification."""
    claim: str
    is_supported: bool
    supporting_triples: List[KnowledgeTriple]
    contradicting_triples: List[KnowledgeTriple]
    confidence_score: float
    reasoning_path: List[str]
    graph_coverage: float
    metadata: Dict[str, Any]


class KnowledgeGraphBuilder:
    """
    Builds and maintains a knowledge graph from various sources
    for enhanced fact verification.
    """
    
    def __init__(self, graph_file: str = "knowledge_graph.db"):
        self.graph_file = graph_file
        self.graph = nx.MultiDiGraph()
        self.rdf_graph = Graph()
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialize database for persistent storage
        self._init_graph_database()
        
        # Entity type mappings for better reasoning
        self.entity_types = defaultdict(set)
        
        # Load existing graph from database
        self._load_graph_from_db()
    
    def _init_graph_database(self):
        """Initialize SQLite database for knowledge graph storage."""
        conn = sqlite3.connect(self.graph_file)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS knowledge_triples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object TEXT NOT NULL,
                confidence REAL DEFAULT 1.0,
                source TEXT DEFAULT 'unknown',
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                subject_type TEXT,
                object_type TEXT
            )
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_subject ON knowledge_triples(subject);
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_object ON knowledge_triples(object);
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_predicate ON knowledge_triples(predicate);
        """)
        
        conn.commit()
        conn.close()
    
    def _load_graph_from_db(self):
        """Load existing knowledge graph from database."""
        try:
            conn = sqlite3.connect(self.graph_file)
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT subject, predicate, object, confidence, source, timestamp
                FROM knowledge_triples
            """)
            
            for row in cursor.fetchall():
                subject, predicate, obj, confidence, source, timestamp = row
                
                # Add to NetworkX graph
                self.graph.add_edge(
                    subject, obj,
                    relation=predicate,
                    confidence=confidence,
                    source=source,
                    timestamp=timestamp
                )
                
                # Add to RDF graph
                self._add_to_rdf_graph(subject, predicate, obj)
            
            conn.close()
            logger.info(f"Loaded {self.graph.number_of_edges()} triples from database")
            
        except Exception as e:
            logger.error(f"Error loading graph from database: {e}")
    
    def add_triple(self, subject: str, predicate: RelationType, obj: str, 
                  confidence: float = 1.0, source: str = "manual") -> bool:
        """Add a knowledge triple to the graph."""
        try:
            # Add to NetworkX graph
            self.graph.add_edge(
                subject, obj,
                relation=predicate.value,
                confidence=confidence,
                source=source,
                timestamp=datetime.now().isoformat()
            )
            
            # Add to RDF graph
            self._add_to_rdf_graph(subject, predicate.value, obj)
            
            # Store in database
            self._store_triple_in_db(subject, predicate.value, obj, confidence, source)
            
            return True
            
        except Exception as e:
            logger.error(f"Error adding triple ({subject}, {predicate.value}, {obj}): {e}")
            return False
    
    def _add_to_rdf_graph(self, subject: str, predicate: str, obj: str):
        """Add triple to RDF graph."""
        # Create URIs (simplified - in practice you'd use proper URI schemes)
        subj_uri = URIRef(f"http://example.org/{subject.replace(' ', '_')}")
        pred_uri = URIRef(f"http://example.org/relation/{predicate}")
        obj_uri = URIRef(f"http://example.org/{obj.replace(' ', '_')}")
        
        self.rdf_graph.add((subj_uri, pred_uri, obj_uri))
    
    def _store_triple_in_db(self, subject: str, predicate: str, obj: str, 
                           confidence: float, source: str):
        """Store triple in database."""
        try:
            conn = sqlite3.connect(self.graph_file)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT OR IGNORE INTO knowledge_triples 
                (subject, predicate, object, confidence, source)
                VALUES (?, ?, ?, ?, ?)
            """, (subject, predicate, obj, confidence, source))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error storing triple in database: {e}")
    
    def find_paths(self, source: str, target: str, max_length: int = 3) -> List[List[str]]:
        """Find paths between two entities in the knowledge graph."""
        try:
            # Use NetworkX to find shortest paths
            if source in self.graph and target in self.graph:
                paths = []
                try:
                    for path in nx.all_simple_paths(self.graph, source, target, cutoff=max_length):
                        paths.append(path)
                        if len(paths) >= 10:  # Limit number of paths
                            break
                except nx.NetworkXNoPath:
                    pass
                return paths
            return []
            
        except Exception as e:
            logger.error(f"Error finding paths between {source} and {target}: {e}")
            return []
    
    def get_neighbors(self, entity: str, relation_type: Optional[str] = None) -> List[Tuple[str, str]]:
        """Get neighboring entities and their relationships."""
        neighbors = []
        
        try:
            if entity in self.graph:
                # Outgoing edges
                for neighbor in self.graph.successors(entity):
                    edge_data = self.graph[entity][neighbor]
                    for edge in edge_data.values():
                        relation = edge.get('relation', 'unknown')
                        if relation_type is None or relation == relation_type:
                            neighbors.append((neighbor, relation))
                
                # Incoming edges
                for neighbor in self.graph.predecessors(entity):
                    edge_data = self.graph[neighbor][entity]
                    for edge in edge_data.values():
                        relation = edge.get('relation', 'unknown')
                        if relation_type is None or relation == relation_type:
                            neighbors.append((neighbor, f"inverse_{relation}"))
            
        except Exception as e:
            logger.error(f"Error getting neighbors for {entity}: {e}")
        
        return neighbors
    
    def query_sparql(self, query: str) -> List[Dict]:
        """Execute SPARQL query on the RDF graph."""
        try:
            results = self.rdf_graph.query(query)
            return [dict(row) for row in results]
        except Exception as e:
            logger.error(f"Error executing SPARQL query: {e}")
            return []
    
    def build_from_text(self, text: str, source: str = "text_extraction") -> int:
        """Extract knowledge triples from text (simplified implementation)."""
        triples_added = 0
        
        try:
            # This is a simplified triple extraction
            # In practice, you'd use sophisticated NLP techniques
            sentences = text.split('.')
            
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) < 10:
                    continue
                
                # Simple pattern matching for common relationships
                patterns = [
                    (r"(\w+(?:\s+\w+)*)\s+is\s+(?:a|an)\s+(\w+(?:\s+\w+)*)", RelationType.IS_A),
                    (r"(\w+(?:\s+\w+)*)\s+works?\s+(?:for|at)\s+(\w+(?:\s+\w+)*)", RelationType.WORKS_FOR),
                    (r"(\w+(?:\s+\w+)*)\s+(?:is|was)\s+born\s+in\s+(\w+(?:\s+\w+)*)", RelationType.BORN_IN),
                    (r"(\w+(?:\s+\w+)*)\s+is\s+(?:located\s+)?in\s+(\w+(?:\s+\w+)*)", RelationType.LOCATED_IN),
                ]
                
                import re
                for pattern, relation_type in patterns:
                    matches = re.findall(pattern, sentence, re.IGNORECASE)
                    for match in matches:
                        if len(match) == 2 and match[0].strip() and match[1].strip():
                            if self.add_triple(
                                match[0].strip(), 
                                relation_type, 
                                match[1].strip(), 
                                confidence=0.7,  # Lower confidence for extracted triples
                                source=source
                            ):
                                triples_added += 1
        
        except Exception as e:
            logger.error(f"Error building graph from text: {e}")
        
        return triples_added
    
    def get_graph_stats(self) -> Dict[str, Any]:
        """Get statistics about the knowledge graph."""
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "density": nx.density(self.graph),
            "connected_components": nx.number_weakly_connected_components(self.graph),
            "average_degree": sum(dict(self.graph.degree()).values()) / self.graph.number_of_nodes() if self.graph.number_of_nodes() > 0 else 0
        }


class KnowledgeGraphVerifier:
    """
    Verifies claims using knowledge graph reasoning and path analysis.
    """
    
    def __init__(self, kb_builder: Optional[KnowledgeGraphBuilder] = None):
        self.kb_builder = kb_builder or KnowledgeGraphBuilder()
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Reasoning rules for different relation types
        self.inference_rules = {
            RelationType.IS_A: {
                "transitive": True,
                "inverse": None
            },
            RelationType.PART_OF: {
                "transitive": True,
                "inverse": None
            },
            RelationType.LOCATED_IN: {
                "transitive": True,
                "inverse": None
            }
        }
    
    def verify_claim_with_graph(self, claim: str) -> GraphVerificationResult:
        """
        Verify a claim using knowledge graph reasoning.
        
        Args:
            claim: The claim to verify
            
        Returns:
            GraphVerificationResult with verification details
        """
        # Extract entities and relationships from claim
        claim_entities = self._extract_entities_from_claim(claim)
        claim_relations = self._extract_relations_from_claim(claim)
        
        supporting_triples = []
        contradicting_triples = []
        reasoning_path = []
        
        # Direct verification: check if claim exists as triples in graph
        direct_support = self._find_direct_support(claim_entities, claim_relations)
        supporting_triples.extend(direct_support)
        
        # Indirect verification: use graph reasoning
        indirect_support = self._find_indirect_support(claim_entities, claim_relations)
        supporting_triples.extend(indirect_support)
        
        # Look for contradictions
        contradictions = self._find_contradictions(claim_entities, claim_relations)
        contradicting_triples.extend(contradictions)
        
        # Calculate confidence based on evidence
        confidence_score = self._calculate_graph_confidence(
            supporting_triples, contradicting_triples
        )
        
        # Determine if claim is supported
        is_supported = len(supporting_triples) > 0 and confidence_score > 0.5
        
        # Calculate graph coverage (how much of claim is covered by graph)
        graph_coverage = self._calculate_coverage(claim_entities, claim_relations)
        
        # Generate reasoning path
        reasoning_path = self._generate_reasoning_path(
            claim, supporting_triples, contradicting_triples
        )
        
        return GraphVerificationResult(
            claim=claim,
            is_supported=is_supported,
            supporting_triples=supporting_triples,
            contradicting_triples=contradicting_triples,
            confidence_score=confidence_score,
            reasoning_path=reasoning_path,
            graph_coverage=graph_coverage,
            metadata={
                "extracted_entities": claim_entities,
                "extracted_relations": claim_relations,
                "direct_support_count": len(direct_support),
                "indirect_support_count": len(indirect_support),
                "contradiction_count": len(contradictions)
            }
        )
    
    def _extract_entities_from_claim(self, claim: str) -> List[str]:
        """Extract named entities from claim (simplified)."""
        # This is a simplified entity extraction
        # In practice, you'd use spaCy or other NER tools
        
        # Simple approach: identify capitalized words and phrases
        import re
        
        # Find potential entities (capitalized words/phrases)
        entities = []
        
        # Pattern for proper nouns
        proper_noun_pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
        matches = re.findall(proper_noun_pattern, claim)
        
        for match in matches:
            if len(match) > 1:  # Skip single letters
                entities.append(match.strip())
        
        # Also look for quoted entities
        quoted_pattern = r'"([^"]+)"'
        quoted_matches = re.findall(quoted_pattern, claim)
        entities.extend(quoted_matches)
        
        return list(set(entities))  # Remove duplicates
    
    def _extract_relations_from_claim(self, claim: str) -> List[Tuple[str, RelationType, str]]:
        """Extract relationships from claim (simplified)."""
        relations = []
        
        # Simple pattern matching for relationships
        import re
        
        relation_patterns = [
            (r"(\w+(?:\s+\w+)*)\s+is\s+(?:a|an)\s+(\w+(?:\s+\w+)*)", RelationType.IS_A),
            (r"(\w+(?:\s+\w+)*)\s+works?\s+(?:for|at)\s+(\w+(?:\s+\w+)*)", RelationType.WORKS_FOR),
            (r"(\w+(?:\s+\w+)*)\s+(?:is|was)\s+born\s+in\s+(\w+(?:\s+\w+)*)", RelationType.BORN_IN),
            (r"(\w+(?:\s+\w+)*)\s+is\s+(?:located\s+)?in\s+(\w+(?:\s+\w+)*)", RelationType.LOCATED_IN),
            (r"(\w+(?:\s+\w+)*)\s+founded\s+(\w+(?:\s+\w+)*)", RelationType.FOUNDED),
        ]
        
        for pattern, relation_type in relation_patterns:
            matches = re.findall(pattern, claim, re.IGNORECASE)
            for match in matches:
                if len(match) == 2:
                    relations.append((match[0].strip(), relation_type, match[1].strip()))
        
        return relations
    
    def _find_direct_support(self, entities: List[str], relations: List[Tuple]) -> List[KnowledgeTriple]:
        """Find direct support for claim in knowledge graph."""
        supporting_triples = []
        
        try:
            for subject, relation, obj in relations:
                # Look for exact matches in graph
                if subject in self.kb_builder.graph and obj in self.kb_builder.graph:
                    if self.kb_builder.graph.has_edge(subject, obj):
                        edge_data = self.kb_builder.graph[subject][obj]
                        for edge in edge_data.values():
                            if edge.get('relation') == relation.value:
                                triple = KnowledgeTriple(
                                    subject=subject,
                                    predicate=relation,
                                    object=obj,
                                    confidence=edge.get('confidence', 1.0),
                                    source=edge.get('source', 'unknown'),
                                    timestamp=edge.get('timestamp', datetime.now().isoformat())
                                )
                                supporting_triples.append(triple)
        
        except Exception as e:
            logger.error(f"Error finding direct support: {e}")
        
        return supporting_triples
    
    def _find_indirect_support(self, entities: List[str], relations: List[Tuple]) -> List[KnowledgeTriple]:
        """Find indirect support through graph reasoning."""
        supporting_triples = []
        
        try:
            # For each relation, try to find supporting paths
            for subject, relation, obj in relations:
                paths = self.kb_builder.find_paths(subject, obj, max_length=3)
                
                for path in paths:
                    # Analyze path to see if it supports the relation
                    path_relations = []
                    for i in range(len(path) - 1):
                        current_node = path[i]
                        next_node = path[i + 1]
                        
                        if self.kb_builder.graph.has_edge(current_node, next_node):
                            edge_data = self.kb_builder.graph[current_node][next_node]
                            for edge in edge_data.values():
                                path_relations.append(edge.get('relation'))
                    
                    # Check if path supports the claimed relation
                    if self._path_supports_relation(path_relations, relation):
                        # Create a composite triple representing the inference
                        inference_confidence = 0.8  # Lower confidence for inferred facts
                        
                        triple = KnowledgeTriple(
                            subject=subject,
                            predicate=relation,
                            object=obj,
                            confidence=inference_confidence,
                            source=f"inference_path_{len(path)}",
                            timestamp=datetime.now().isoformat()
                        )
                        supporting_triples.append(triple)
        
        except Exception as e:
            logger.error(f"Error finding indirect support: {e}")
        
        return supporting_triples
    
    def _find_contradictions(self, entities: List[str], relations: List[Tuple]) -> List[KnowledgeTriple]:
        """Find contradicting evidence in knowledge graph."""
        contradicting_triples = []
        
        # This is a simplified contradiction detection
        # In practice, you'd have more sophisticated logic
        
        try:
            for subject, relation, obj in relations:
                # Look for contradictory relationships
                contradictory_relations = self._get_contradictory_relations(relation)
                
                for contra_relation in contradictory_relations:
                    if subject in self.kb_builder.graph and obj in self.kb_builder.graph:
                        if self.kb_builder.graph.has_edge(subject, obj):
                            edge_data = self.kb_builder.graph[subject][obj]
                            for edge in edge_data.values():
                                if edge.get('relation') == contra_relation.value:
                                    triple = KnowledgeTriple(
                                        subject=subject,
                                        predicate=contra_relation,
                                        object=obj,
                                        confidence=edge.get('confidence', 1.0),
                                        source=edge.get('source', 'unknown'),
                                        timestamp=edge.get('timestamp', datetime.now().isoformat())
                                    )
                                    contradicting_triples.append(triple)
        
        except Exception as e:
            logger.error(f"Error finding contradictions: {e}")
        
        return contradicting_triples
    
    def _path_supports_relation(self, path_relations: List[str], target_relation: RelationType) -> bool:
        """Check if a path of relations supports the target relation."""
        # Simplified logic - in practice this would be more sophisticated
        
        # For transitive relations
        if target_relation in [RelationType.IS_A, RelationType.PART_OF, RelationType.LOCATED_IN]:
            return target_relation.value in path_relations
        
        return False
    
    def _get_contradictory_relations(self, relation: RelationType) -> List[RelationType]:
        """Get relations that contradict the given relation."""
        # This is a simplified contradiction mapping
        contradictions = {
            RelationType.IS_A: [],  # Few direct contradictions for "is_a"
            RelationType.LOCATED_IN: [],  # Could be extended with "not_in" relations
        }
        
        return contradictions.get(relation, [])
    
    def _calculate_graph_confidence(self, supporting: List[KnowledgeTriple], 
                                   contradicting: List[KnowledgeTriple]) -> float:
        """Calculate confidence based on supporting and contradicting evidence."""
        if not supporting and not contradicting:
            return 0.0
        
        support_score = sum(t.confidence for t in supporting)
        contradiction_score = sum(t.confidence for t in contradicting)
        
        total_evidence = support_score + contradiction_score
        
        if total_evidence == 0:
            return 0.0
        
        # Simple confidence calculation
        confidence = support_score / (support_score + contradiction_score + 1e-6)
        
        # Boost confidence if there's strong support
        if support_score > 2.0:
            confidence = min(1.0, confidence + 0.1)
        
        return confidence
    
    def _calculate_coverage(self, entities: List[str], relations: List[Tuple]) -> float:
        """Calculate how much of the claim is covered by the knowledge graph."""
        if not entities and not relations:
            return 0.0
        
        total_elements = len(entities) + len(relations)
        covered_elements = 0
        
        # Check entity coverage
        for entity in entities:
            if entity in self.kb_builder.graph:
                covered_elements += 1
        
        # Check relation coverage
        for subject, relation, obj in relations:
            if (subject in self.kb_builder.graph and 
                obj in self.kb_builder.graph and
                self.kb_builder.graph.has_edge(subject, obj)):
                covered_elements += 1
        
        return covered_elements / total_elements
    
    def _generate_reasoning_path(self, claim: str, supporting: List[KnowledgeTriple], 
                               contradicting: List[KnowledgeTriple]) -> List[str]:
        """Generate human-readable reasoning path."""
        reasoning = []
        
        if supporting:
            reasoning.append(f"Claim '{claim}' is supported by {len(supporting)} knowledge facts:")
            for i, triple in enumerate(supporting[:3], 1):  # Show top 3
                reasoning.append(
                    f"  {i}. {triple.subject} {triple.predicate.value} {triple.object} "
                    f"(confidence: {triple.confidence:.2f}, source: {triple.source})"
                )
        
        if contradicting:
            reasoning.append(f"However, there are {len(contradicting)} contradicting facts:")
            for i, triple in enumerate(contradicting[:2], 1):  # Show top 2
                reasoning.append(
                    f"  {i}. {triple.subject} {triple.predicate.value} {triple.object} "
                    f"(confidence: {triple.confidence:.2f})"
                )
        
        if not supporting and not contradicting:
            reasoning.append(f"No relevant knowledge found in graph for claim: '{claim}'")
        
        return reasoning


if __name__ == "__main__":
    # Example usage
    kb_builder = KnowledgeGraphBuilder()
    
    # Add some sample knowledge triples
    sample_facts = [
        ("Barack Obama", RelationType.IS_A, "politician"),
        ("Barack Obama", RelationType.WORKS_FOR, "United States Government"),
        ("Barack Obama", RelationType.BORN_IN, "Hawaii"),
        ("Hawaii", RelationType.LOCATED_IN, "United States"),
        ("United States", RelationType.IS_A, "country"),
        ("politician", RelationType.IS_A, "person"),
    ]
    
    print("=== Building Knowledge Graph ===")
    for subject, predicate, obj in sample_facts:
        kb_builder.add_triple(subject, predicate, obj, confidence=0.95, source="manual_entry")
    
    print(f"Graph Stats: {kb_builder.get_graph_stats()}")
    
    # Test knowledge graph verification
    verifier = KnowledgeGraphVerifier(kb_builder)
    
    test_claims = [
        "Barack Obama is a politician",
        "Barack Obama was born in Hawaii",
        "Hawaii is located in the United States",
        "Barack Obama is a country",  # Should be contradicted or unsupported
    ]
    
    print(f"\n=== Knowledge Graph Verification ===")
    for claim in test_claims:
        result = verifier.verify_claim_with_graph(claim)
        
        print(f"\nClaim: {claim}")
        print(f"Supported: {result.is_supported}")
        print(f"Confidence: {result.confidence_score:.3f}")
        print(f"Coverage: {result.graph_coverage:.3f}")
        print(f"Supporting Evidence: {len(result.supporting_triples)}")
        print(f"Contradicting Evidence: {len(result.contradicting_triples)}")
        
        if result.reasoning_path:
            print("Reasoning:")
            for step in result.reasoning_path[:3]:  # Show first 3 reasoning steps
                print(f"  {step}")