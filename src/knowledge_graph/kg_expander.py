"""
Knowledge Graph Expansion Module

Expands knowledge graph by fetching related entities and relations from Wikipedia/Wikidata.
"""

import requests
import logging
from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass, field
import sqlite3
from pathlib import Path
import json
import time

from src.knowledge_graph.entity_linker import EntityLinker, LinkedEntity

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Triple:
    """Represents a knowledge graph triple (subject, predicate, object)."""
    subject: str
    predicate: str
    object: str
    confidence: float = 1.0
    source: str = "wikipedia"
    
    def __hash__(self):
        return hash((self.subject, self.predicate, self.object))


@dataclass
class KnowledgeGraph:
    """Represents a knowledge graph."""
    entities: Dict[str, LinkedEntity] = field(default_factory=dict)
    triples: Set[Triple] = field(default_factory=set)
    
    def add_entity(self, entity: LinkedEntity):
        """Add entity to graph."""
        self.entities[entity.text] = entity
    
    def add_triple(self, triple: Triple):
        """Add triple to graph."""
        self.triples.add(triple)
    
    def get_entity_relations(self, entity_text: str) -> List[Triple]:
        """Get all triples involving an entity."""
        return [t for t in self.triples 
                if t.subject == entity_text or t.object == entity_text]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'entities': {k: {
                'text': v.text,
                'type': v.entity_type,
                'wikipedia_id': v.wikipedia_id,
                'wikidata_id': v.wikidata_id,
                'confidence': v.confidence,
                'description': v.description
            } for k, v in self.entities.items()},
            'triples': [{
                'subject': t.subject,
                'predicate': t.predicate,
                'object': t.object,
                'confidence': t.confidence,
                'source': t.source
            } for t in self.triples]
        }


class KGExpander:
    """Expands knowledge graph by retrieving related entities and relations."""
    
    def __init__(self, db_path: str = "knowledge_graph.db", cache_size: int = 1000):
        """
        Initialize KG expander.
        
        Args:
            db_path: Path to SQLite database for caching
            cache_size: Maximum cache size
        """
        self.db_path = Path(db_path)
        self.entity_linker = EntityLinker(use_spacy=True)
        self.session = requests.Session()
        self.cache_size = cache_size
        
        # Initialize database
        self._init_db()
        
        logger.info(f"✅ KG Expander initialized with cache at {db_path}")
    
    def _init_db(self):
        """Initialize SQLite database for caching."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Entities table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS entities (
                    text TEXT PRIMARY KEY,
                    entity_type TEXT,
                    wikipedia_id TEXT,
                    wikidata_id TEXT,
                    confidence REAL,
                    description TEXT,
                    timestamp INTEGER
                )
            ''')
            
            # Triples table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS triples (
                    subject TEXT,
                    predicate TEXT,
                    object TEXT,
                    confidence REAL,
                    source TEXT,
                    timestamp INTEGER,
                    PRIMARY KEY (subject, predicate, object)
                )
            ''')
            
            conn.commit()
    
    def _cache_entity(self, entity: LinkedEntity):
        """Cache entity in database."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT OR REPLACE INTO entities 
                    (text, entity_type, wikipedia_id, wikidata_id, confidence, description, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    entity.text,
                    entity.entity_type,
                    entity.wikipedia_id,
                    entity.wikidata_id,
                    entity.confidence,
                    entity.description,
                    int(time.time())
                ))
                conn.commit()
        except Exception as e:
            logger.warning(f"Failed to cache entity: {e}")
    
    def _cache_triple(self, triple: Triple):
        """Cache triple in database."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT OR REPLACE INTO triples 
                    (subject, predicate, object, confidence, source, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (
                    triple.subject,
                    triple.predicate,
                    triple.object,
                    triple.confidence,
                    triple.source,
                    int(time.time())
                ))
                conn.commit()
        except Exception as e:
            logger.warning(f"Failed to cache triple: {e}")
    
    def get_wikipedia_relations(self, entity: LinkedEntity, max_relations: int = 10) -> List[Triple]:
        """
        Get relations for entity from Wikipedia links.
        
        Args:
            entity: LinkedEntity to expand
            max_relations: Maximum number of relations to retrieve
            
        Returns:
            List of Triple objects
        """
        if not entity.wikipedia_id:
            return []
        
        triples = []
        
        try:
            # Get Wikipedia page links
            api_url = "https://en.wikipedia.org/w/api.php"
            params = {
                'action': 'query',
                'format': 'json',
                'titles': entity.wikipedia_id,
                'prop': 'links',
                'pllimit': max_relations
            }
            
            headers = {
                'User-Agent': 'HybridLLMPrivacy/1.0 (Privacy-preserving research; educational use)'
            }
            
            response = self.session.get(api_url, params=params, headers=headers, timeout=5)
            response.raise_for_status()
            data = response.json()
            
            pages = data['query']['pages']
            page_id = list(pages.keys())[0]
            
            if 'links' in pages[page_id]:
                for link in pages[page_id]['links']:
                    # Create triple: entity -> "links_to" -> linked_entity
                    triple = Triple(
                        subject=entity.text,
                        predicate="links_to",
                        object=link['title'],
                        confidence=0.8,
                        source="wikipedia_links"
                    )
                    triples.append(triple)
                    self._cache_triple(triple)
            
            logger.info(f"Retrieved {len(triples)} Wikipedia relations for '{entity.text}'")
            
        except Exception as e:
            logger.warning(f"Failed to get Wikipedia relations: {e}")
        
        return triples
    
    def get_wikipedia_categories(self, entity: LinkedEntity) -> List[Triple]:
        """
        Get category relations from Wikipedia.
        
        Args:
            entity: LinkedEntity to expand
            
        Returns:
            List of Triple objects representing categories
        """
        if not entity.wikipedia_id:
            return []
        
        triples = []
        
        try:
            api_url = "https://en.wikipedia.org/w/api.php"
            params = {
                'action': 'query',
                'format': 'json',
                'titles': entity.wikipedia_id,
                'prop': 'categories',
                'cllimit': 10
            }
            
            headers = {
                'User-Agent': 'HybridLLMPrivacy/1.0 (Privacy-preserving research; educational use)'
            }
            
            response = self.session.get(api_url, params=params, headers=headers, timeout=5)
            response.raise_for_status()
            data = response.json()
            
            pages = data['query']['pages']
            page_id = list(pages.keys())[0]
            
            if 'categories' in pages[page_id]:
                for cat in pages[page_id]['categories']:
                    # Remove "Category:" prefix
                    category = cat['title'].replace('Category:', '')
                    
                    triple = Triple(
                        subject=entity.text,
                        predicate="in_category",
                        object=category,
                        confidence=0.9,
                        source="wikipedia_categories"
                    )
                    triples.append(triple)
                    self._cache_triple(triple)
            
            logger.info(f"Retrieved {len(triples)} category relations for '{entity.text}'")
            
        except Exception as e:
            logger.warning(f"Failed to get Wikipedia categories: {e}")
        
        return triples
    
    def expand_entity(self, entity: LinkedEntity, depth: int = 1) -> KnowledgeGraph:
        """
        Expand a single entity into a knowledge graph.
        
        Args:
            entity: LinkedEntity to expand
            depth: Expansion depth (1 = immediate relations only)
            
        Returns:
            KnowledgeGraph with entity and its relations
        """
        kg = KnowledgeGraph()
        kg.add_entity(entity)
        
        # Cache entity
        self._cache_entity(entity)
        
        # Get relations
        link_triples = self.get_wikipedia_relations(entity, max_relations=5)
        category_triples = self.get_wikipedia_categories(entity)
        
        for triple in link_triples + category_triples:
            kg.add_triple(triple)
        
        logger.info(f"Expanded '{entity.text}' into KG with {len(kg.triples)} triples")
        
        return kg
    
    def expand_from_text(self, text: str, max_entities: int = 5) -> KnowledgeGraph:
        """
        Extract entities from text and expand into knowledge graph.
        
        Args:
            text: Input text
            max_entities: Maximum number of entities to expand
            
        Returns:
            KnowledgeGraph with all entities and relations
        """
        # Link entities
        entities = self.entity_linker.link_entities(text)
        
        # Limit number of entities
        entities = entities[:max_entities]
        
        # Create knowledge graph
        kg = KnowledgeGraph()
        
        # Expand each entity
        for entity in entities:
            if entity.wikipedia_id:  # Only expand if successfully linked
                entity_kg = self.expand_entity(entity)
                
                # Merge into main KG
                kg.entities.update(entity_kg.entities)
                kg.triples.update(entity_kg.triples)
                
                time.sleep(0.2)  # Rate limiting
        
        logger.info(f"Built KG from text: {len(kg.entities)} entities, {len(kg.triples)} triples")
        
        return kg
    
    def save_kg(self, kg: KnowledgeGraph, output_path: str):
        """Save knowledge graph to JSON file."""
        with open(output_path, 'w') as f:
            json.dump(kg.to_dict(), f, indent=2)
        logger.info(f"Saved knowledge graph to {output_path}")
    
    def load_kg(self, input_path: str) -> KnowledgeGraph:
        """Load knowledge graph from JSON file."""
        with open(input_path, 'r') as f:
            data = json.load(f)
        
        kg = KnowledgeGraph()
        
        # Load entities
        for text, ent_data in data['entities'].items():
            entity = LinkedEntity(
                text=ent_data['text'],
                entity_type=ent_data['type'],
                wikipedia_id=ent_data.get('wikipedia_id'),
                wikidata_id=ent_data.get('wikidata_id'),
                confidence=ent_data.get('confidence', 0.0),
                description=ent_data.get('description')
            )
            kg.add_entity(entity)
        
        # Load triples
        for triple_data in data['triples']:
            triple = Triple(
                subject=triple_data['subject'],
                predicate=triple_data['predicate'],
                object=triple_data['object'],
                confidence=triple_data.get('confidence', 1.0),
                source=triple_data.get('source', 'unknown')
            )
            kg.add_triple(triple)
        
        logger.info(f"Loaded KG: {len(kg.entities)} entities, {len(kg.triples)} triples")
        return kg


# Usage example and testing
if __name__ == "__main__":
    print("="*70)
    print("🌐 KNOWLEDGE GRAPH EXPANSION TEST")
    print("="*70)
    
    # Initialize expander
    expander = KGExpander(db_path="test_kg.db")
    
    # Test text
    test_text = """
    Marie Curie was a Polish-French physicist and chemist who conducted 
    pioneering research on radioactivity. She was the first woman to win a 
    Nobel Prize and the only person to win Nobel Prizes in two scientific fields.
    She worked at the University of Paris and discovered polonium and radium.
    """
    
    print(f"\n📝 Test Text:\n{test_text}\n")
    
    # Expand to knowledge graph
    print("🔍 Expanding entities to knowledge graph...")
    kg = expander.expand_from_text(test_text, max_entities=3)
    
    print(f"\n📊 Knowledge Graph Statistics:")
    print(f"  Entities: {len(kg.entities)}")
    print(f"  Triples: {len(kg.triples)}")
    
    print(f"\n🔗 Entities:")
    for entity_text, entity in kg.entities.items():
        print(f"  - {entity_text} ({entity.entity_type})")
        print(f"    Wikipedia: {entity.wikipedia_id}")
        if entity.description:
            print(f"    Description: {entity.description[:80]}...")
    
    print(f"\n🔗 Sample Triples:")
    for i, triple in enumerate(list(kg.triples)[:10], 1):
        print(f"  {i}. {triple.subject} --[{triple.predicate}]-> {triple.object}")
    
    # Save KG
    output_file = "test_kg.json"
    expander.save_kg(kg, output_file)
    print(f"\n💾 Saved knowledge graph to {output_file}")
    
    print("\n" + "="*70)
