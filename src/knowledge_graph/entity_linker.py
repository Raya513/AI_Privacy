"""
Entity Linking Module for Knowledge Graph Expansion

Links detected entities to Wikipedia/Wikidata IDs for knowledge graph construction.
"""

import requests
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import spacy
from urllib.parse import quote
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LinkedEntity:
    """Represents a linked entity."""
    text: str
    entity_type: str
    wikipedia_id: Optional[str] = None
    wikidata_id: Optional[str] = None
    confidence: float = 0.0
    description: Optional[str] = None
    aliases: List[str] = None
    
    def __post_init__(self):
        if self.aliases is None:
            self.aliases = []


class EntityLinker:
    """Links entities to knowledge bases (Wikipedia/Wikidata)."""
    
    def __init__(self, use_spacy: bool = True):
        """
        Initialize entity linker.
        
        Args:
            use_spacy: Whether to use spaCy for NER
        """
        self.use_spacy = use_spacy
        self.nlp = None
        
        if use_spacy:
            try:
                self.nlp = spacy.load("en_core_web_trf")
                logger.info("✅ Loaded spaCy model for entity extraction")
            except OSError:
                logger.warning("⚠️  spaCy model not found. Install with: python -m spacy download en_core_web_sm")
                self.use_spacy = False
        
        self.session = requests.Session()
        # Set User-Agent to avoid 403 errors from Wikipedia
        self.session.headers.update({
            'User-Agent': 'HybridLLMPrivacy/1.0 (Privacy-preserving NLP research; educational use)'
        })
        self.cache = {}  # Simple cache for API calls
    
    def extract_entities(self, text: str) -> List[Dict]:
        """
        Extract named entities from text.
        
        Args:
            text: Input text
            
        Returns:
            List of entity dicts with 'text' and 'label'
        """
        if not self.use_spacy or not self.nlp:
            # Fallback: return empty list
            logger.warning("Entity extraction unavailable")
            return []
        
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            entities.append({
                'text': ent.text,
                'label': ent.label_,
                'start': ent.start_char,
                'end': ent.end_char
            })
        
        return entities
    
    def search_wikipedia(self, entity_text: str) -> Optional[Dict]:
        """
        Search Wikipedia for entity.
        
        Args:
            entity_text: Entity text to search
            
        Returns:
            Dict with Wikipedia info or None
        """
        # Check cache
        if entity_text in self.cache:
            return self.cache[entity_text]
        
        try:
            # Wikipedia API search
            search_url = "https://en.wikipedia.org/w/api.php"
            params = {
                'action': 'query',
                'format': 'json',
                'list': 'search',
                'srsearch': entity_text,
                'srlimit': 1
            }
            
            response = self.session.get(search_url, params=params, timeout=5)
            response.raise_for_status()
            data = response.json()
            
            if 'query' in data and 'search' in data['query'] and len(data['query']['search']) > 0:
                result = data['query']['search'][0]
                
                # Get page details
                page_info = self._get_wikipedia_page(result['title'])
                
                # Cache result
                self.cache[entity_text] = page_info
                return page_info
            
            return None
            
        except Exception as e:
            logger.warning(f"Wikipedia search failed for '{entity_text}': {e}")
            return None
    
    def _get_wikipedia_page(self, title: str) -> Dict:
        """Get Wikipedia page details."""
        try:
            api_url = "https://en.wikipedia.org/w/api.php"
            params = {
                'action': 'query',
                'format': 'json',
                'titles': title,
                'prop': 'info|extracts|pageprops',
                'inprop': 'url',
                'exintro': True,
                'explaintext': True,
                'redirects': 1
            }
            
            response = self.session.get(api_url, params=params, timeout=5)
            response.raise_for_status()
            data = response.json()
            
            pages = data['query']['pages']
            page_id = list(pages.keys())[0]
            page = pages[page_id]
            
            return {
                'wikipedia_id': page.get('title', ''),
                'wikidata_id': page.get('pageprops', {}).get('wikibase_item', None),
                'description': page.get('extract', '')[:500],  # First 500 chars
                'url': page.get('fullurl', '')
            }
            
        except Exception as e:
            logger.warning(f"Failed to get Wikipedia page for '{title}': {e}")
            return {}
    
    def link_entity(self, entity_text: str, entity_type: str) -> LinkedEntity:
        """
        Link a single entity to knowledge base.
        
        Args:
            entity_text: Entity text
            entity_type: Entity type (PERSON, ORG, GPE, etc.)
            
        Returns:
            LinkedEntity with KB links
        """
        # Search Wikipedia
        wiki_info = self.search_wikipedia(entity_text)
        
        if wiki_info:
            return LinkedEntity(
                text=entity_text,
                entity_type=entity_type,
                wikipedia_id=wiki_info.get('wikipedia_id'),
                wikidata_id=wiki_info.get('wikidata_id'),
                confidence=0.9 if wiki_info.get('wikipedia_id') else 0.5,
                description=wiki_info.get('description'),
                aliases=[]
            )
        else:
            return LinkedEntity(
                text=entity_text,
                entity_type=entity_type,
                confidence=0.0
            )
    
    def link_entities(self, text: str) -> List[LinkedEntity]:
        """
        Extract and link all entities in text.
        
        Args:
            text: Input text
            
        Returns:
            List of LinkedEntity objects
        """
        # Extract entities
        entities = self.extract_entities(text)
        
        # Link each entity
        linked_entities = []
        for ent in entities:
            # FIX #2: Filter to important entity types only
            if ent['label'] not in {'PERSON', 'ORG', 'GPE', 'LOC', 'FAC'}:
                continue
            
            # Skip useless entities
            if ent['text'].lower() in {'two', 'three', 'yesterday', 'today', 'tomorrow'}:
                continue
            if ent['text'].isdigit() or ent['text'] in {'44th', '1st', '2nd', '3rd'}:
                continue
            
            linked = self.link_entity(ent['text'], ent['label'])
            linked_entities.append(linked)
            time.sleep(0.1)  # Rate limiting
        
        logger.info(f"Linked {len(linked_entities)} entities from text")
        return linked_entities
    
    def get_entity_relations(self, entity_text: str) -> List[Tuple[str, str, str]]:
        """
        Get relations for an entity (subject, predicate, object triples).
        
        Args:
            entity_text: Entity text
            
        Returns:
            List of (subject, predicate, object) tuples
        """
        # This is a simplified version - in production, you'd query Wikidata SPARQL
        wiki_info = self.search_wikipedia(entity_text)
        
        if not wiki_info or not wiki_info.get('wikidata_id'):
            return []
        
        # Placeholder for Wikidata SPARQL queries
        # In production, you would query:
        # https://query.wikidata.org/sparql
        # For now, return empty list
        return []


# Usage example and testing
if __name__ == "__main__":
    print("="*70)
    print("🔗 ENTITY LINKER MODULE TEST")
    print("="*70)
    
    # Initialize linker
    linker = EntityLinker(use_spacy=True)
    
    # Test text
    test_text = """
    Albert Einstein was a theoretical physicist who developed the theory 
    of relativity. He was born in Germany and later moved to the United States.
    He worked at Princeton University and received the Nobel Prize in Physics.
    """
    
    print(f"\n📝 Test Text:\n{test_text}\n")
    
    # Extract and link entities
    linked_entities = linker.link_entities(test_text)
    
    print(f"\n🔍 Found {len(linked_entities)} entities:\n")
    print("-" * 70)
    
    for entity in linked_entities:
        print(f"\n✓ {entity.text} ({entity.entity_type})")
        print(f"  Wikipedia: {entity.wikipedia_id or 'Not found'}")
        print(f"  Wikidata: {entity.wikidata_id or 'Not found'}")
        print(f"  Confidence: {entity.confidence:.2f}")
        if entity.description:
            print(f"  Description: {entity.description[:100]}...")
    
    print("\n" + "="*70)
    print("✅ Entity linking test complete!")
