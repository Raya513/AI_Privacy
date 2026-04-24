"""
Public Knowledge Entities Filter

Distinguishes between public knowledge entities (countries, historical figures, 
scientific terms) and actual Personal Identifiable Information (PII).

This addresses the false positive issue where generic queries about "France" or 
"Einstein" were being incorrectly flagged as PII and routed to slow local processing.
"""

PUBLIC_ENTITIES = {
    # Countries & Regions
    'France', 'USA', 'United States', 'America', 'China', 'India', 'Japan',
    'Germany', 'UK', 'United Kingdom', 'Italy', 'Spain', 'Russia', 'Brazil',
    'Canada', 'Australia', 'Mexico', 'South Korea', 'Netherlands', 'Switzerland',
    'Europe', 'Asia', 'Africa', 'North America', 'South America',
    
    # Major Cities
    'Paris', 'London', 'Tokyo', 'New York', 'Berlin', 'Rome', 'Madrid',
    'Beijing', 'Delhi', 'Mumbai', 'Los Angeles', 'Chicago', 'Houston',
    'Shanghai', 'Moscow', 'Seoul', 'Mexico City', 'Bangkok', 'Singapore',
    
    # Historical Figures (Pre-1900)
    'Albert Einstein', 'Isaac Newton', 'Marie Curie', 'Leonardo da Vinci',
    'Aristotle', 'Galileo Galilei', 'Charles Darwin', 'Nikola Tesla',
    'Thomas Edison', 'Benjamin Franklin', 'Abraham Lincoln', 'Napoleon',
    'Julius Caesar', 'Alexander the Great', 'Cleopatra', 'Shakespeare',
    
    # Scientific/Technical Terms
    'climate change', 'global warming', 'climate', 'change', 'warming',
    'machine learning', 'artificial intelligence', 'supervised learning',
    'unsupervised learning', 'deep learning', 'neural network',
    'quantum computing', 'relativity', 'evolution', 'gravity', 'photosynthesis',
    'DNA', 'RNA', 'protein', 'atom', 'molecule', 'electron', 'photon',
    'ecosystem', 'biodiversity', 'renewable energy', 'solar power',
    'greenhouse gas', 'carbon dioxide', 'fossil fuel', 'deforestation',
    
    # Historical Events/Periods
    'Industrial Revolution', 'Renaissance', 'World War', 'Cold War',
    'French Revolution', 'American Revolution', 'Victorian Era',
    
    # Generic Terms (not PII)
    'patient', 'doctor', 'teacher', 'student', 'engineer', 'scientist',
    'professor', 'researcher', 'employee', 'customer'
}

def is_public_entity(text: str) -> bool:
    """
    Check if a text/entity represents public knowledge rather than PII.
    
    Args:
        text: Entity text to check
        
    Returns:
        True if public knowledge entity, False if potentially PII
    """
    if not text:
        return False
    
    # Exact match (case-insensitive)
    text_lower = text.lower().strip()
    
    for entity in PUBLIC_ENTITIES:
        if text_lower == entity.lower():
            return True
        # Also check if text contains the entity
        if entity.lower() in text_lower or text_lower in entity.lower():
            return True
    
    return False

def filter_public_entities(detections: list) -> list:
    """
    Filter out public knowledge entities from PII detections.
    
    Args:
        detections: List of PII detections
        
    Returns:
        Filtered list with only actual PII
    """
    filtered = []
    for detection in detections:
        if not is_public_entity(detection.text):
            filtered.append(detection)
    
    return filtered
