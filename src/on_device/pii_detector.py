"""
On-Device PII Detection and Masking Module

This module implements the first layer of the hybrid privacy architecture,
providing local PII detection and masking using multiple techniques and the ai4privacy dataset.

TODO List for Future Improvements:
- [ ] Implement the knowledge graph-assisted PII validation
- [ ] Develop the distilled on-device PII guardrail
- [ ] Integrate the PII detector with the hybrid routing system
- [ ] Conduct comprehensive experiments and evaluate using privacy-centric metrics
- [ ] Write the full paper based on the generated outlines
"""

import re
import spacy
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum
import logging
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PIIEntityType(Enum):
    """Enumeration of PII entity types for consistent handling."""
    PERSON = "PERSON"
    EMAIL = "EMAIL_ADDRESS"
    PHONE = "PHONE_NUMBER"
    CREDIT_CARD = "CREDIT_CARD"
    SSN = "US_SSN"
    LOCATION = "LOCATION"
    ORGANIZATION = "ORG"
    DATE = "DATE_TIME"
    IP_ADDRESS = "IP_ADDRESS"
    URL = "URL"
    IBAN = "IBAN_CODE"
    MEDICAL = "MEDICAL_LICENSE"


@dataclass
class PIIDetection:
    """Data class for PII detection results."""
    entity_type: str
    text: str
    start: int
    end: int
    confidence: float
    replacement: str


class PIIDetector:
    """
    Advanced PII detection system combining multiple approaches:
    1. spaCy NER for general entity recognition
    2. Presidio for specialized PII detection
    3. Custom regex patterns for specific formats
    4. Transformer-based models for enhanced detection
    """
    
    def __init__(self, spacy_model: str = "en_core_web_trf"):
        """Initialize the PII detector with multiple engines."""
        self.coarse_categories, self.label_mapping = self._init_category_hierarchy()
        
        # Public entities that should NOT be treated as PII (common knowledge)
        self.PUBLIC_ENTITIES = {
            # Countries
            'France', 'USA', 'United States', 'China', 'India', 'Germany', 'Japan', 
            'Brazil', 'Russia', 'United Kingdom', 'UK', 'Canada', 'Australia', 
            'Italy', 'Spain', 'Mexico', 'South Korea', 'Indonesia', 'Netherlands',
            'Saudi Arabia', 'Turkey', 'Switzerland', 'Poland', 'Belgium', 'Sweden',
            'Argentina', 'Norway', 'Austria', 'Ireland', 'Denmark', 'Singapore',
            'Israel', 'Hong Kong', 'Finland', 'Portugal', 'Greece', 'Czech Republic',
            'Romania', 'New Zealand', 'Vietnam', 'Philippines', 'Bangladesh', 'Egypt',
            'Pakistan', 'Iran', 'Iraq', 'Nigeria', 'South Africa', 'Kenya', 'Ethiopia',
            
            # Major Cities (Global)
            'Paris', 'London', 'Tokyo', 'New York', 'Los Angeles', 'Chicago',
            'Beijing', 'Shanghai', 'Moscow', 'Rome', 'Madrid', 'Berlin',
            'Sydney', 'Toronto', 'Montreal', 'Dubai', 'Mumbai', 'Delhi',
            'Bangalore', 'Bengaluru', 'Hyderabad', 'Chennai', 'Kolkata', 'Pune',
            'Seoul', 'Singapore', 'Bangkok', 'Jakarta', 'Manila', 'Ho Chi Minh City',
            'Hong Kong', 'Istanbul', 'Cairo', 'Mexico City', 'São Paulo', 'Buenos Aires',
            'Melbourne', 'Vancouver', 'Amsterdam', 'Brussels', 'Vienna', 'Copenhagen',
            'Stockholm', 'Oslo', 'Helsinki', 'Dublin', 'Zurich', 'Geneva',
            'Barcelona', 'Milan', 'Naples', 'Athens', 'Lisbon', 'Prague',
            'Warsaw', 'Budapest', 'Bucharest', 'Sofia', 'Zagreb', 'Belgrade',
            'Riyadh', 'Jeddah', 'Tel Aviv', 'Jerusalem', 'Doha', 'Abu Dhabi',
            
            # US Major Cities
            'San Francisco', 'Boston', 'Seattle', 'Washington', 'Houston', 
            'Philadelphia', 'Phoenix', 'San Diego', 'Dallas', 'San Antonio',
            'Austin', 'Miami', 'Atlanta', 'Denver', 'Las Vegas', 'Portland',
            
            # Famous Historical Figures (Public Knowledge)
            'Albert Einstein', 'Isaac Newton', 'Marie Curie', 'Galileo Galilei',
            'Charles Darwin', 'Leonardo da Vinci', 'Nikola Tesla', 'Stephen Hawking',
            'Nelson Mandela', 'Martin Luther King', 'Mahatma Gandhi', 'Winston Churchill',
            'Abraham Lincoln', 'George Washington', 'Napoleon Bonaparte',
            'Julius Caesar', 'Cleopatra', 'Alexander the Great', 'Confucius',
            'William Shakespeare', 'Mozart', 'Beethoven', 'Picasso', 'Van Gogh',
            
            # Well-known Organizations (Public)
            'United Nations', 'NASA', 'WHO', 'UNESCO', 'NATO', 'IMF', 'World Bank',
            'Google', 'Microsoft', 'Apple', 'Amazon', 'Facebook', 'Meta', 'Tesla',
            'SpaceX', 'OpenAI', 'DeepMind', 'Anthropic',
            
            # Common geographic terms
            'Europe', 'Asia', 'Africa', 'North America', 'South America', 'Antarctica',
            'Australia', 'Oceania', 'Middle East', 'Southeast Asia', 'Central America',
            'Atlantic Ocean', 'Pacific Ocean', 'Indian Ocean', 'Arctic Ocean',
            'Mediterranean Sea', 'Caribbean Sea', 'Red Sea', 'Black Sea',
            'Himalayas', 'Alps', 'Andes', 'Rockies', 'Amazon River', 'Nile River',
            'Sahara Desert', 'Arctic', 'Antarctic'
        }
        
        # Initialize per-type confidence thresholds
        self.confidence_thresholds = self._init_confidence_thresholds()
        
        # Initialize sensitivity levels for privacy scoring
        self.sensitivity_levels = {
            "IDENTITY": 0.9,
            "CONTACT": 0.95,
            "FINANCIAL": 1.0,
            "LOCATION": 0.7,
            "DEMOGRAPHIC": 0.6,
            "DEVICE_NETWORK": 0.8,
            "PROFESSIONAL": 0.5,
            "MISC": 0.4,
            # Specific types
            "PERSON": 0.8,
            "EMAIL_ADDRESS": 0.95,
            "PHONE_NUMBER": 0.9,
            "CREDIT_CARD": 1.0,
            "US_SSN": 1.0,
            "IP_ADDRESS": 0.8,
            "LOCATION": 0.7,
            "ORGANIZATION": 0.5,
        }
        
        # Load spaCy transformer model ONLY
        try:
            self.nlp = spacy.load("en_core_web_trf")
            logger.info("Loaded spaCy transformer model: en_core_web_trf")
        except OSError:
            logger.error("spaCy transformer model 'en_core_web_trf' not found. Please install it with: python -m spacy download en_core_web_trf")
            raise
        
        # Initialize Presidio engines
        self.analyzer = AnalyzerEngine()
        self.anonymizer = AnonymizerEngine()
        
        # Initialize transformer-based NER models for improved accuracy
        self._init_transformer_models()
        
        # Initialize meta-model components
        self.meta_model = None
        self.feature_scaler = None
        
        # Initialize custom patterns
        self._init_custom_patterns()
        
        # Load and preprocess training data
        self.train_data = self._load_train_data()
        
        # Train meta-model with actual training data
        self.train_meta_model(self.train_data['texts'], self.train_data['labels'])

    def _load_train_data(self):
        """Load and preprocess training data."""
        # TODO: Replace this with actual data loading from a file or database
        texts = [
            "John Doe lives at 123 Main St.",
            "Email me at jane@example.com",
            "My credit card number is 1234-5678-9012-3456",
            "Call me at (555) 123-4567",
            "My SSN is 123-45-6789",
            "Visit our website at https://www.example.com",
            "The company's IBAN is GB29NWBK60161331926819",
            "My Bitcoin address is 1BvBMSEYstWetqTFn5Au4m4GFg7xJaNVN2",
        ]
        labels = [
            ["PERSON", "O", "O", "O", "LOCATION", "LOCATION", "LOCATION"],
            ["O", "O", "O", "EMAIL_ADDRESS"],
            ["O", "O", "O", "O", "CREDIT_CARD"],
            ["O", "O", "O", "PHONE_NUMBER"],
            ["O", "O", "O", "US_SSN"],
            ["O", "O", "O", "O", "URL"],
            ["O", "O", "O", "IBAN"],
            ["O", "O", "O", "BITCOINADDRESS"],
        ]
        return {'texts': texts, 'labels': labels}

    def _init_custom_patterns(self):
        """Initialize custom regex patterns for PII detection."""
        self.custom_patterns = {
            "SSN": re.compile(r'\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b'),
            "CREDIT_CARD": re.compile(r'\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|3(?:0[0-5]|[68][0-9])[0-9]{11}|6(?:011|5[0-9]{2})[0-9]{12}|(?:2131|1800|35\d{3})\d{11})\b'),
            "PHONE": re.compile(r'\b(?:\+\d{1,2}\s?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b'),
            "EMAIL": re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
            "BITCOINADDRESS": re.compile(r'\b[13][a-km-zA-HJ-NP-Z1-9]{25,34}\b'),
            "ETHEREUMADDRESS": re.compile(r'\b0x[a-fA-F0-9]{40}\b'),
            "IBAN": re.compile(r'\b[A-Z]{2}[0-9]{2}[A-Z0-9]{4}[0-9]{7}([A-Z0-9]?){0,16}\b'),
            "MAC": re.compile(r'\b([0-9A-Fa-f]{2}[:-]){5}([0-9A-Fa-f]{2})\b'),
            "IPV4": re.compile(r'\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b'),
            "IPV6": re.compile(r'(([0-9a-fA-F]{1,4}:){7,7}[0-9a-fA-F]{1,4}|([0-9a-fA-F]{1,4}:){1,7}:|([0-9a-fA-F]{1,4}:){1,6}:[0-9a-fA-F]{1,4}|([0-9a-fA-F]{1,4}:){1,5}(:[0-9a-fA-F]{1,4}){1,2}|([0-9a-fA-F]{1,4}:){1,4}(:[0-9a-fA-F]{1,4}){1,3}|([0-9a-fA-F]{1,4}:){1,3}(:[0-9a-fA-F]{1,4}){1,4}|([0-9a-fA-F]{1,4}:){1,2}(:[0-9a-fA-F]{1,4}){1,5}|[0-9a-fA-F]{1,4}:((:[0-9a-fA-F]{1,4}){1,6})|:((:[0-9a-fA-F]{1,4}){1,7}|:)|fe80:(:[0-9a-fA-F]{0,4}){0,4}%[0-9a-zA-Z]{1,}|::(ffff(:0{1,4}){0,1}:){0,1}((25[0-5]|(2[0-4]|1{0,1}[0-9]){0,1}[0-9])\.){3,3}(25[0-5]|(2[0-4]|1{0,1}[0-9]){0,1}[0-9])|([0-9a-fA-F]{1,4}:){1,4}:((25[0-5]|(2[0-4]|1{0,1}[0-9]){0,1}[0-9])\.){3,3}(25[0-5]|(2[0-4]|1{0,1}[0-9]){0,1}[0-9]))'),
            "USERNAME": re.compile(r'\b(?:u|user|username)[:=]\s*[a-zA-Z0-9._-]+\b|\b@[a-zA-Z0-9._-]+\b'),
            "PASSWORD": re.compile(r'\b(?:p|pw|pass|password)[:=]\s*\S+\b|\b(?:password|pwd):\s*\S+\b', re.IGNORECASE),
            "ZIPCODE": re.compile(r'\b\d{5}(?:-\d{4})?\b'),
            "VEHICLEVIN": re.compile(r'\b[A-HJ-NPR-Z0-9]{17}\b'),
            "USERAGENT": re.compile(r'User-Agent:.*?(?:\r\n|\r|\n)'),
            "JOBTITLE": re.compile(r'\b(?:CEO|CTO|CFO|COO|CIO|CHRO|CMO|President|Vice President|Director|Manager|Supervisor|Coordinator|Analyst|Engineer|Developer|Designer|Architect|Consultant|Specialist|Administrator|Technician|Associate|Assistant|Intern|Contractor|Representative|Officer|Executive|Founder|Owner|Partner|Lead|Senior|Junior|Staff|Entry-level|Mid-level|Principal|Head|Chief|Team Leader|Operator|Clerk|Agent)\b', re.IGNORECASE),
            "DATE": re.compile(r'\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})\b'),
            "AGE": re.compile(r'\b(?:age|years old)[:=]?\s*\d{1,3}\b', re.IGNORECASE),
            "PASSPORT": re.compile(r'\b[A-Z]{1,2}[0-9]{6,9}\b'),
            "DRIVERLICENSE": re.compile(r'\b[A-Z]{1,2}[-\s]?\d{3,7}[-\s]?\d{3,7}\b'),
            "FIRSTNAME": re.compile(r'\b(?:first name|firstname|given name)[:=]?\s*([A-Z][a-z]+)\b', re.IGNORECASE),
            "LASTNAME": re.compile(r'\b(?:last name|lastname|surname|family name)[:=]?\s*([A-Z][a-z]+)\b', re.IGNORECASE),
            "GENDER": re.compile(r'\b(?:gender|sex)[:=]?\s*(male|female|non-binary|other)\b', re.IGNORECASE),
            "HEIGHT": re.compile(r'\b(?:height|tall)[:=]?\s*(\d+(?:\.\d+)?)\s*(cm|m|ft|feet|in|inch)\b', re.IGNORECASE),
            "WEIGHT": re.compile(r'\b(?:weight|mass)[:=]?\s*(\d+(?:\.\d+)?)\s*(kg|lbs|pounds)\b', re.IGNORECASE),
            "EYECOLOR": re.compile(r'\b(?:eye color|eye colour)[:=]?\s*(brown|blue|green|hazel|gray|black)\b', re.IGNORECASE),
            "VEHICLEVRM": re.compile(r'\b[A-Z]{2}[0-9]{2}\s?[A-Z]{3}\b'),  # UK vehicle registration
            "NEARBYGPSCOORDINATE": re.compile(r'\b(-?\d+(\.\d+)?),\s*(-?\d+(\.\d+)?)\b'),  # Latitude, Longitude
            "ACCOUNTNUMBER": re.compile(r'\b(?:account|acct)[\s#:]*(\d{6,12})\b'),
            "FULLNAME": re.compile(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b'),
            "COMPANY": re.compile(r'\b(?:company|organization|organisation|corp|inc|ltd)[:=]?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', re.IGNORECASE),
            "STREET": re.compile(r'\b\d+\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Plaza|Plz|Terrace|Ter|Place|Pl)\b', re.IGNORECASE),
            "CITY": re.compile(r'\b(?:city|town)[:=]?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', re.IGNORECASE),
            "STATE": re.compile(r'\b(?:state|province)[:=]?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', re.IGNORECASE),
            "COUNTRY": re.compile(r'\b(?:country|nation)[:=]?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', re.IGNORECASE),
            "CURRENCYCODE": re.compile(r'\b(?:USD|EUR|GBP|JPY|CHF|CAD|AUD|CNY|HKD|NZD|SEK|NOK|DKK|INR|BRL|RUB|ZAR|MXN|SGD|THB|IDR|MYR|PHP|VND|KRW|TRY|PLN|CZK|HUF|RON|BGN|HRK|RSD)\b'),
            "PHONENUMBER": re.compile(r'\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b|\b\+?\d{1,3}[-.\s]?\d{1,4}[-.\s]?\d{1,4}[-.\s]?\d{1,9}\b|\b(?:phone|mobile|cell|tel|call|number|contact)[\s:]+(\d{8,15})\b', re.IGNORECASE),
            "CREDIT_CARD_CONTEXT": re.compile(r'\b(?:card|credit|cc)[\s#:number]*(\d{4}[\s-]?\d{4,6}(?:[\s-]?\d{4,6})?)\b', re.IGNORECASE),
            "USERNAME": re.compile(r'\b(?:username|user|login)[:=\s]+([a-zA-Z0-9._-]{3,20})\b|@([a-zA-Z0-9._-]{3,20})\b', re.IGNORECASE),
            "PASSWORD": re.compile(r'\b(?:password|passwd|pwd|pass)[:=\s]+(\S{4,})\b', re.IGNORECASE),
            "STREET": re.compile(r'\b\d+\s+(?:[A-Z][a-z]+\s+){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Plaza|Plz|Circle|Cir)\b', re.IGNORECASE),
            "COUNTY": re.compile(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+County\b'),
            "PREFIX": re.compile(r'\b(?:Mr|Mrs|Ms|Dr|Prof|Rev|Hon|Sir|Dame|Lord|Lady)\.?\s+[A-Z]', re.IGNORECASE),
            "SEX": re.compile(r'\b(?:sex|gender)[:=\s]+(?:male|female|m|f|non-binary|other)\b', re.IGNORECASE),
            "SECONDARYADDRESS": re.compile(r'\b(?:Apt|Suite|Unit|Ste|#)\.?\s*[A-Z0-9]+\b', re.IGNORECASE),
        }

    def detect_pii_context_aware(self, text: str) -> List[PIIDetection]:
        """Detect PII using context-aware rules."""
        detections = []
        doc = self.nlp(text)
        
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                # Check for common name prefixes
                start = max(0, ent.start_char - 5)
                prefix = text[start:ent.start_char].strip().lower()
                if prefix in ["mr.", "ms.", "mrs.", "dr.", "prof."]:
                    detection = PIIDetection(
                        entity_type="PERSON",
                        text=text[start:ent.end_char],
                        start=start,
                        end=ent.end_char,
                        confidence=0.9,
                        replacement=f"[REDACTED_PERSON]"
                    )
                    detections.append(detection)
        
        return detections
        
        # Sensitivity levels for different entity types
        self.sensitivity_levels = {
            "IDENTITY": 0.9,
            "CONTACT": 0.95,
            "FINANCIAL": 1.0,
            "LOCATION": 0.7,
            "DEMOGRAPHIC": 0.6,
            "DEVICE_NETWORK": 0.8,
            "PROFESSIONAL": 0.5,
            "MISC": 0.4,
        }
        
    def _init_category_hierarchy(self) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
        """Initialize the coarse category hierarchy and label mapping."""
        coarse_categories = {
            "IDENTITY": ["PERSON", "FIRSTNAME", "LASTNAME", "FULLNAME", "US_SSN", "PASSPORTNUMBER"],
            "CONTACT": ["EMAIL_ADDRESS", "PHONE_NUMBER", "USERNAME"],
            "FINANCIAL": ["CREDIT_CARD", "ACCOUNTNUMBER", "IBAN", "BIC"],
            "LOCATION": ["LOCATION", "CITY", "STATE", "COUNTRY", "ZIPCODE", "STREET", "ADDRESS"],
            "DEMOGRAPHIC": ["AGE", "DOB", "GENDER", "SEX", "EYECOLOR", "HEIGHT"],
            "DEVICE_NETWORK": ["IP_ADDRESS", "IPV4", "IPV6", "MAC", "USERAGENT"],
            "PROFESSIONAL": ["ORG", "COMPANY", "JOBTITLE", "JOBAREA"],
            "MISC": ["DATE_TIME", "URL", "MEDICAL_LICENSE", "VEHICLEVIN"]
        }
        
        label_mapping = {}
        for category, labels in coarse_categories.items():
            for label in labels:
                label_mapping[label.upper()] = category
        
        return coarse_categories, label_mapping
    
    def _init_confidence_thresholds(self) -> Dict[str, float]:
        """Initialize per-type confidence thresholds."""
        return {
            "IDENTITY": 0.6,
            "CONTACT": 0.5,
            "FINANCIAL": 0.7,
            "LOCATION": 0.4,
            "DEMOGRAPHIC": 0.3,
            "DEVICE_NETWORK": 0.6,
            "PROFESSIONAL": 0.4,
            "MISC": 0.3
        }
    
    def _init_transformer_models(self):
        """Initialize transformer-based models for enhanced PII detection."""
        try:
            # Load BERT-based NER model for better entity recognition
            self.transformer_ner = pipeline(
                "ner",
                model="dbmdz/bert-large-cased-finetuned-conll03-english",
                aggregation_strategy="simple",
                device=0 if torch.cuda.is_available() else -1
            )
            logger.info("Loaded transformer NER model: BERT-large-cased")
            
            # Load specialized PII detection model
            try:
                self.pii_model = pipeline(
                    "token-classification",
                    model="microsoft/dit-base-finetuned-ner-conll2003",  # Replace with a more PII-specific model if available
                    aggregation_strategy="simple",
                    device=0 if torch.cuda.is_available() else -1
                )
                logger.info("Loaded specialized PII detection model")
            except Exception as e:
                logger.warning(f"Could not load specialized PII model: {e}")
                self.pii_model = None
                
        except Exception as e:
            logger.warning(f"Could not load transformer models: {e}")
            self.transformer_ner = None
            self.pii_model = None
    
    def detect_pii_spacy(self, text: str) -> List[PIIDetection]:
        """Detect PII using spaCy NER."""
        detections = []
        doc = self.nlp(text)
        
        for ent in doc.ents:
            if ent.label_ in ["PERSON", "GPE", "ORG", "DATE"]:
                detection = PIIDetection(
                    entity_type=ent.label_,
                    text=ent.text,
                    start=ent.start_char,
                    end=ent.end_char,
                    confidence=0.8,  # Default confidence for spaCy
                    replacement=f"[REDACTED_{ent.label_}]"
                )
                detections.append(detection)
        
        return detections
    
    def detect_pii_presidio(self, text: str) -> List[PIIDetection]:
        """Detect PII using Microsoft Presidio."""
        detections = []
        results = self.analyzer.analyze(text=text, language='en')
        
        for result in results:
            detection = PIIDetection(
                entity_type=result.entity_type,
                text=text[result.start:result.end],
                start=result.start,
                end=result.end,
                confidence=result.score,
                replacement=f"[REDACTED_{result.entity_type}]"
            )
            detections.append(detection)
        
        return detections
    
    def detect_pii_regex(self, text: str) -> List[PIIDetection]:
        """Detect PII using custom regex patterns."""
        detections = []
        
        for entity_type, pattern in self.custom_patterns.items():
            for match in pattern.finditer(text):
                detection = PIIDetection(
                    entity_type=entity_type,
                    text=match.group(),
                    start=match.start(),
                    end=match.end(),
                    confidence=0.9,  # High confidence for regex matches
                    replacement=f"[REDACTED_{entity_type}]"
                )
                detections.append(detection)
        
        return detections
    
    def detect_pii_transformer(self, text: str) -> List[PIIDetection]:
        """Detect PII using transformer-based models."""
        detections = []
        
        if self.transformer_ner is None:
            return detections
        
        try:
            # Use transformer NER model
            ner_results = self.transformer_ner(text)
            
            for result in ner_results:
                # Map transformer labels to our PII types
                entity_type = self._map_transformer_label(result['entity_group'])
                if entity_type:
                    detection = PIIDetection(
                        entity_type=entity_type,
                        text=result['word'],
                        start=result['start'],
                        end=result['end'],
                        confidence=result['score'],
                        replacement=f"[REDACTED_{entity_type}]"
                    )
                    detections.append(detection)
            
            # Use specialized PII model if available
            if self.pii_model:
                pii_results = self.pii_model(text)
                for result in pii_results:
                    entity_type = self._map_transformer_label(result['entity_group'])
                    if entity_type:
                        detection = PIIDetection(
                            entity_type=entity_type,
                            text=result['word'],
                            start=result['start'],
                            end=result['end'],
                            confidence=result['score'],
                            replacement=f"[REDACTED_{entity_type}]"
                        )
                        detections.append(detection)
            
            # Perform post-processing to improve accuracy
            detections = self._post_process_transformer_detections(detections, text)
                    
        except Exception as e:
            logger.warning(f"Error in transformer detection: {e}")
        
        return detections

    def _post_process_transformer_detections(self, detections: List[PIIDetection], text: str) -> List[PIIDetection]:
        """Post-process transformer detections to improve accuracy."""
        # Merge adjacent or overlapping detections of the same type
        merged_detections = []
        for detection in sorted(detections, key=lambda x: x.start):
            if not merged_detections or detection.start > merged_detections[-1].end:
                merged_detections.append(detection)
            elif detection.entity_type == merged_detections[-1].entity_type:
                merged_detections[-1].end = max(merged_detections[-1].end, detection.end)
                merged_detections[-1].confidence = max(merged_detections[-1].confidence, detection.confidence)
        
        # Apply context-based rules to refine detections
        refined_detections = []
        for detection in merged_detections:
            if detection.entity_type == "PERSON":
                # Check for common name prefixes
                start = max(0, detection.start - 5)
                prefix = text[start:detection.start].strip().lower()
                if prefix in ["mr.", "ms.", "mrs.", "dr.", "prof."]:
                    detection.start = start
            refined_detections.append(detection)
        
        return refined_detections
    
    def _map_transformer_label(self, label: str) -> Optional[str]:
        """Map transformer model labels to our PII entity types."""
        label_mapping = {
            'PER': 'PERSON',
            'PERSON': 'PERSON',
            'LOC': 'LOCATION',
            'LOCATION': 'LOCATION',
            'ORG': 'ORGANIZATION',
            'ORGANIZATION': 'ORGANIZATION',
            'MISC': 'MISC',
            'GPE': 'LOCATION',
        }
        return label_mapping.get(label.upper())
    
    def detect_pii(self, text: str, confidence_threshold: float = 0.5) -> List[PIIDetection]:
        """
        Comprehensive PII detection combining all methods.
        
        Args:
            text: Input text to analyze
            confidence_threshold: Minimum confidence threshold for detections (default: 0.5)
            
        Returns:
            List of PIIDetection objects sorted by position in text
        """
        all_detections = []
        
        # Combine results from all detection methods
        all_detections.extend(self.detect_pii_spacy(text))
        all_detections.extend(self.detect_pii_presidio(text))
        all_detections.extend(self.detect_pii_regex(text))
        all_detections.extend(self.detect_pii_transformer(text))
        all_detections.extend(self.detect_pii_context_aware(text))
        
        # Reduce confidence for public entities (not real PII)
        for detection in all_detections:
            # Case-insensitive matching with strip()
            detection_text_normalized = detection.text.strip().lower()
            
            # Check if detection matches any public entity
            is_public = False
            for entity in self.PUBLIC_ENTITIES:
                entity_lower = entity.lower()
                # Exact match or substring match (bidirectional)
                if (detection_text_normalized == entity_lower or 
                    entity_lower in detection_text_normalized or 
                    detection_text_normalized in entity_lower):
                    is_public = True
                    break
                # Check word-by-word for multi-word phrases
                detection_words = set(detection_text_normalized.split())
                entity_words = set(entity_lower.split())
                if len(entity_words) > 1 and entity_words.issubset(detection_words):
                    is_public = True
                    break
            
            if is_public:
                original_conf = detection.confidence
                detection.confidence *= 0.01  # Reduce to 1% (99% reduction)
                logger.info(f"🌍 Public entity filtered: '{detection.text}' ({original_conf:.2f} → {detection.confidence:.4f})")
        
        # Filter by confidence threshold
        filtered_detections = [
            detection for detection in all_detections 
            if detection.confidence >= confidence_threshold
        ]
        
        # Remove overlapping detections (keep highest confidence)
        unique_detections = self._remove_overlaps(filtered_detections)
        
        # Sort by start position
        unique_detections.sort(key=lambda x: x.start)
        
        return unique_detections
    
    def _remove_overlaps(self, detections: List[PIIDetection]) -> List[PIIDetection]:
        """Remove overlapping detections, keeping the one with highest normalized confidence."""
        if not detections:
            return []
        
        # Sort by start position
        detections.sort(key=lambda x: x.start)
        
        unique = []
        
        for current in detections:
            if not unique or current.start >= unique[-1].end:
                unique.append(current)
            else:
                last = unique[-1]
                current_norm_conf = current.confidence / self.confidence_thresholds.get(self.label_mapping.get(current.entity_type, "MISC"), 0.5)
                last_norm_conf = last.confidence / self.confidence_thresholds.get(self.label_mapping.get(last.entity_type, "MISC"), 0.5)
                
                if current_norm_conf > last_norm_conf:
                    unique[-1] = current
        
        return unique

    def export_features(self, text: str) -> List[Dict[str, Union[float, str]]]:
        """
        Export detector outputs as features for meta-model training.
        
        Args:
            text: Input text to analyze
        
        Returns:
            List of feature dictionaries for each token in the text
        """
        # Tokenize the input text
        tokens = self.nlp(text)
        
        # Get detections from all methods
        spacy_detections = self.detect_pii_spacy(text)
        presidio_detections = self.detect_pii_presidio(text)
        regex_detections = self.detect_pii_regex(text)
        transformer_detections = self.detect_pii_transformer(text)
        
        # Initialize feature list
        features = []
        
        for token in tokens:
            token_features = {
                "text": token.text,
                "start": token.idx,
                "end": token.idx + len(token.text),
                "spacy_detected": 0,
                "presidio_detected": 0,
                "regex_detected": 0,
                "transformer_detected": 0,
                "spacy_confidence": 0,
                "presidio_confidence": 0,
                "regex_confidence": 0,
                "transformer_confidence": 0,
                "is_digit": int(token.is_digit),
                "is_alpha": int(token.is_alpha),
                "is_punctuation": int(token.is_punct),
            }
            
            # Check if token is detected by each method
            for detection in spacy_detections:
                if token.idx >= detection.start and token.idx < detection.end:
                    token_features["spacy_detected"] = 1
                    token_features["spacy_confidence"] = detection.confidence
                    break
            
            for detection in presidio_detections:
                if token.idx >= detection.start and token.idx < detection.end:
                    token_features["presidio_detected"] = 1
                    token_features["presidio_confidence"] = detection.confidence
                    break
            
            for detection in regex_detections:
                if token.idx >= detection.start and token.idx < detection.end:
                    token_features["regex_detected"] = 1
                    token_features["regex_confidence"] = detection.confidence
                    break
            
            for detection in transformer_detections:
                if token.idx >= detection.start and token.idx < detection.end:
                    token_features["transformer_detected"] = 1
                    token_features["transformer_confidence"] = detection.confidence
                    break
            
            features.append(token_features)
        
        return features

    def prepare_training_data(self, texts: List[str], labels: List[List[str]]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare training data for meta-model.
        
        Args:
            texts: List of input texts
            labels: List of corresponding labels for each token in the texts
        
        Returns:
            Tuple of (X, y) where X is the feature matrix and y is the label vector
        """
        X = []
        y = []
        
        for text, text_labels in zip(texts, labels):
            features = self.export_features(text)
            
            for feature, label in zip(features, text_labels):
                feature_vector = [
                    feature["spacy_detected"],
                    feature["presidio_detected"],
                    feature["regex_detected"],
                    feature["transformer_detected"],
                    feature["spacy_confidence"],
                    feature["presidio_confidence"],
                    feature["regex_confidence"],
                    feature["transformer_confidence"],
                    feature["is_digit"],
                    feature["is_alpha"],
                    feature["is_punctuation"],
                ]
                X.append(feature_vector)
                y.append(self.label_mapping.get(label.upper(), "MISC"))
        
        return np.array(X), np.array(y)

    def train_meta_model(self, texts: List[str], labels: List[List[str]]):
        """
        Train the meta-model using logistic regression.
        
        Args:
            texts: List of input texts
            labels: List of corresponding labels for each token in the texts
        """
        X, y = self.prepare_training_data(texts, labels)
        
        # Split the data into training and validation sets
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale the features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # Train the logistic regression model
        self.meta_model = LogisticRegression(multi_class='ovr', max_iter=1000)
        self.meta_model.fit(X_train_scaled, y_train)
        
        # Evaluate the model
        train_accuracy = self.meta_model.score(X_train_scaled, y_train)
        val_accuracy = self.meta_model.score(X_val_scaled, y_val)
        
        logger.info(f"Meta-model training accuracy: {train_accuracy:.4f}")
        logger.info(f"Meta-model validation accuracy: {val_accuracy:.4f}")
        
        # Save the scaler for later use
        self.feature_scaler = scaler


    def _apply_meta_model(self, detections: List[PIIDetection], text: str) -> List[PIIDetection]:
        """Apply meta-model to make final decisions on detections."""
        features = self.export_features(text)
        
        X = np.array([[
            f["spacy_detected"],
            f["presidio_detected"],
            f["regex_detected"],
            f["transformer_detected"],
            f["spacy_confidence"],
            f["presidio_confidence"],
            f["regex_confidence"],
            f["transformer_confidence"],
            f["is_digit"],
            f["is_alpha"],
            f["is_punctuation"],
        ] for f in features])
        
        X_scaled = self.feature_scaler.transform(X)
        predictions = self.meta_model.predict(X_scaled)
        probabilities = self.meta_model.predict_proba(X_scaled)
        
        final_detections = []
        for detection in detections:
            idx = next((i for i, f in enumerate(features) if f["start"] == detection.start and f["end"] == detection.end), None)
            if idx is not None:
                pred = predictions[idx]
                prob = probabilities[idx]
                
                if pred != "MISC":
                    confidence = np.max(prob)
                    final_detection = PIIDetection(
                        entity_type=pred,
                        text=detection.text,
                        start=detection.start,
                        end=detection.end,
                        confidence=confidence,
                        replacement=f"[REDACTED_{pred}]"
                    )
                    final_detections.append(final_detection)
            else:
                logger.warning(f"No matching feature found for detection: {detection}")
        
        logger.info(f"Meta-model predictions: {len(final_detections)} out of {len(detections)}")
        return final_detections

    def _group_overlapping_detections(self, detections: List[PIIDetection]) -> List[List[PIIDetection]]:
        """Group overlapping detections."""
        sorted_detections = sorted(detections, key=lambda x: x.start)
        groups = []
        current_group = []
        
        for detection in sorted_detections:
            if not current_group or detection.start <= current_group[-1].end:
                current_group.append(detection)
            else:
                groups.append(current_group)
                current_group = [detection]
        
        if current_group:
            groups.append(current_group)
        
        return groups

    def _resolve_detection_conflicts(self, group: List[PIIDetection]) -> PIIDetection:
        """Resolve conflicts in a group of overlapping detections."""
        if len(group) == 1:
            return group[0]
        
        # Calculate weighted confidence for each detection
        weighted_confidences = []
        method_weights = {
            'spacy': 0.25,
            'presidio': 0.3,
            'regex': 0.25,
            'transformer': 0.3
        }
        
        for detection in group:
            method = detection.entity_type.lower().split('_')[0]
            method_weight = method_weights.get(method, 0.25)
            weighted_confidences.append((detection, detection.confidence * method_weight))
        
        # Select the detection with the highest weighted confidence
        best_detection = max(weighted_confidences, key=lambda x: x[1])[0]
        
        # Combine confidences
        combined_confidence = sum(d.confidence * method_weights.get(d.entity_type.lower().split('_')[0], 0.25) for d in group) / sum(method_weights.values())
        
        # Boost confidence for detections found by multiple methods
        unique_methods = set(d.entity_type.lower().split('_')[0] for d in group)
        if len(unique_methods) > 1:
            combined_confidence = min(1.0, combined_confidence * (1 + 0.1 * len(unique_methods)))
        
        # Adjust confidence based on the number of detections in the group
        combined_confidence = min(1.0, combined_confidence * (1 + 0.05 * (len(group) - 1)))
        
        return PIIDetection(
            entity_type=best_detection.entity_type,
            text=best_detection.text,
            start=best_detection.start,
            end=best_detection.end,
            confidence=combined_confidence,
            replacement=best_detection.replacement
        )

    def _apply_meta_model(self, detections: List[PIIDetection], text: str) -> List[PIIDetection]:
        """Apply meta-model to make final decisions on detections."""
        features = self.export_features(text)
        
        X = np.array([[
            f["spacy_detected"],
            f["presidio_detected"],
            f["regex_detected"],
            f["transformer_detected"],
            f["spacy_confidence"],
            f["presidio_confidence"],
            f["regex_confidence"],
            f["transformer_confidence"],
            f["is_digit"],
            f["is_alpha"],
            f["is_punctuation"],
        ] for f in features])
        
        X_scaled = self.feature_scaler.transform(X)
        predictions = self.meta_model.predict(X_scaled)
        probabilities = self.meta_model.predict_proba(X_scaled)
        
        final_detections = []
        for detection in detections:
            idx = next(i for i, f in enumerate(features) if f["start"] == detection.start and f["end"] == detection.end)
            pred = predictions[idx]
            prob = probabilities[idx]
            
            if pred != "MISC":
                confidence = np.max(prob)
                final_detection = PIIDetection(
                    entity_type=pred,
                    text=detection.text,
                    start=detection.start,
                    end=detection.end,
                    confidence=confidence,
                    replacement=f"[REDACTED_{pred}]"
                )
                final_detections.append(final_detection)
        
        return final_detections
    
    def mask_pii(self, text: str, confidence_threshold: float = 0.5) -> str:
        """
        Mask PII in text (simplified interface for compatibility).
        
        Args:
            text: Input text to mask
            confidence_threshold: Minimum confidence for masking
            
        Returns:
            Masked text with PII replaced
        """
        # Get detections directly without threshold filtering (use default method)
        detections = self.detect_pii(text)
        
        if not detections:
            return text
        
        # Apply redactions from right to left to maintain positions
        masked_text = text
        for detection in reversed(detections):
            replacement = f"[REDACTED_{detection.entity_type}]"
            masked_text = (
                masked_text[:detection.start] + 
                replacement + 
                masked_text[detection.end:]
            )
        
        return masked_text
    
    def redact_text(self, text: str, confidence_threshold: float = 0.5, 
                   preserve_format: bool = True) -> Tuple[str, List[PIIDetection]]:
        """
        Redact PII from text while preserving format.
        
        Args:
            text: Input text to redact
            confidence_threshold: Minimum confidence for redaction
            preserve_format: Whether to preserve original text formatting
            
        Returns:
            Tuple of (redacted_text, detections_list)
        """
        detections = self.detect_pii(text, confidence_threshold)
        
        if not detections:
            return text, []
        
        # Apply redactions from right to left to maintain positions
        redacted_text = text
        for detection in reversed(detections):
            if preserve_format:
                # Preserve length with asterisks
                replacement = "*" * len(detection.text)
            else:
                replacement = detection.replacement
            
            redacted_text = (
                redacted_text[:detection.start] + 
                replacement + 
                redacted_text[detection.end:]
            )
        
        return redacted_text, detections
    
    def get_privacy_score(self, detections: List[PIIDetection]) -> float:
        """
        Calculate privacy risk score based ONLY on private entities.
        Public/abstract entities are excluded entirely.
        
        Returns:
            Privacy risk score (0.0 = no risk, 1.0 = maximum risk)
        """
        if not detections:
            return 0.0
        
        # 🔴 CRITICAL FIX: Filter out public entities BEFORE aggregation
        private_detections = []
        
        for detection in detections:
            # Hard exclusion threshold: entities with confidence < 0.05 are considered public
            # (these were reduced by 99% from original ~0.8-0.9 confidence)
            if detection.confidence < 0.05:
                logger.info(f"🌍 Excluding public entity from risk score: '{detection.text}' (conf={detection.confidence:.4f})")
                continue
            
            private_detections.append(detection)
        
        # 🔐 HARD GUARANTEE: If no private entities, return 0.0
        if not private_detections:
            logger.info("🟢 No private entities detected → forcing PII score = 0.0")
            return 0.0
        
        # Calculate weighted risk based ONLY on private entities
        total_risk = 0.0
        for detection in private_detections:
            entity_sensitivity = self.sensitivity_levels.get(detection.entity_type, 0.5)
            risk_contribution = entity_sensitivity * detection.confidence
            total_risk += risk_contribution
        
        # Normalize by number of PRIVATE detections and apply ceiling
        normalized_risk = min(1.0, total_risk / len(private_detections))
        
        logger.info(f"📊 Privacy score: {normalized_risk:.2f} (based on {len(private_detections)} private entities, {len(detections) - len(private_detections)} public excluded)")
        
        return normalized_risk
    
    def generate_privacy_report(self, text: str) -> Dict:
        """Generate comprehensive privacy analysis report."""
        detections = self.detect_pii(text)
        redacted_text, _ = self.redact_text(text)
        privacy_score = self.get_privacy_score(detections)
        
        # Count entities by type
        entity_counts = {}
        for detection in detections:
            entity_counts[detection.entity_type] = entity_counts.get(detection.entity_type, 0) + 1
        
        return {
            "original_text": text,
            "redacted_text": redacted_text,
            "privacy_score": privacy_score,
            "total_entities_found": len(detections),
            "entity_breakdown": entity_counts,
            "detections": [
                {
                    "type": d.entity_type,
                    "text": d.text,
                    "confidence": d.confidence,
                    "position": (d.start, d.end)
                }
                for d in detections
            ],
            "recommendations": self._generate_recommendations(detections, privacy_score)
        }
    
    def _generate_recommendations(self, detections: List[PIIDetection], privacy_score: float) -> List[str]:
        """Generate privacy recommendations based on analysis."""
        recommendations = []
        
        if privacy_score > 0.8:
            recommendations.append("HIGH RISK: Consider processing this query locally only")
        elif privacy_score > 0.5:
            recommendations.append("MEDIUM RISK: Apply additional anonymization before cloud processing")
        else:
            recommendations.append("LOW RISK: Safe for cloud processing with standard precautions")
        
        # Specific recommendations based on entity types
        high_risk_entities = ["CREDIT_CARD", "US_SSN", "EMAIL_ADDRESS"]
        found_high_risk = [d for d in detections if d.entity_type in high_risk_entities]
        
        if found_high_risk:
            recommendations.append("Detected financial/identity information - implement additional encryption")
        
        if len(detections) > 5:
            recommendations.append("Multiple PII entities detected - consider data minimization")
        
        return recommendations

    def route_query(self, text: str) -> Tuple[str, str, Dict]:
        """
        Determine the appropriate routing for the input text based on PII analysis.

        Args:
            text: Input text to analyze and route

        Returns:
            Tuple of (routing_decision, redacted_text, report)
            routing_decision: 'local_only', 'redacted_cloud', or 'full_cloud'
            redacted_text: Text with PII redacted (if applicable)
            report: Full privacy analysis report
        """
        report = self.generate_privacy_report(text)
        privacy_score = report['privacy_score']
        
        if privacy_score > 0.8:
            return 'local_only', text, report
        elif privacy_score > 0.5:
            redacted_text, _ = self.redact_text(text)
            return 'redacted_cloud', redacted_text, report
        else:
            return 'full_cloud', text, report

    def plan_distillation(self):
        """
        Plan the distillation of the ensemble model into a smaller, more efficient model.
        """
        logger.info("Planning model distillation process...")

        # 1. Identify components of the current ensemble model
        ensemble_components = [
            "spaCy NER",
            "Presidio Analyzer",
            "Custom regex patterns",
            "Transformer-based NER (BERT)",
            "Meta-model (Logistic Regression)"
        ]
        logger.info(f"Current ensemble components: {', '.join(ensemble_components)}")

        # 2. Choose a suitable architecture for the distilled model
        distilled_architecture = "DistilBERT-based token classification model"
        logger.info(f"Chosen architecture for distilled model: {distilled_architecture}")

        # 3. Outline the distillation process
        distillation_steps = [
            "Prepare a large dataset of unlabeled text",
            "Use the ensemble model to generate soft labels for the dataset",
            "Fine-tune a DistilBERT model on the soft-labeled dataset",
            "Implement knowledge distillation loss to transfer knowledge from ensemble to DistilBERT",
            "Train the DistilBERT model with a combination of soft and hard labels",
            "Optimize the model size and inference speed for on-device use"
        ]
        logger.info("Distillation process outline:")
        for i, step in enumerate(distillation_steps, 1):
            logger.info(f"  {i}. {step}")

        # 4. Plan the evaluation of the distilled model
        evaluation_metrics = [
            "F1 score (overall and per entity type)",
            "Precision and Recall",
            "Inference time (compared to ensemble model)",
            "Model size reduction",
            "Privacy score correlation with ensemble model",
            "Qualitative analysis of missed/incorrect detections"
        ]
        logger.info("Evaluation plan for distilled model:")
        for metric in evaluation_metrics:
            logger.info(f"  - {metric}")

        logger.info("Distillation plan complete. Ready to proceed with implementation.")

    def calculate_risk_weighted_f_beta(self, detections: List[PIIDetection], ground_truth: List[Dict], beta: float = 2.0) -> float:
        """
        Calculate risk-weighted F-beta score.
        
        Args:
            detections: List of PIIDetection objects from our model
            ground_truth: List of ground truth PII entities
            beta: Weight of recall in the F-beta score (default is 2.0 to emphasize recall)
        
        Returns:
            Risk-weighted F-beta score
        """
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        
        for gt_entity in ground_truth:
            matched = False
            for detection in detections:
                if (detection.start == gt_entity['start'] and
                    detection.end == gt_entity['end'] and
                    detection.entity_type == gt_entity['entity_type']):
                    true_positives += 1
                    matched = True
                    break
            if not matched:
                false_negatives += 1
        
        false_positives = len(detections) - true_positives
        
        # Calculate risk-weighted precision and recall
        risk_weight = 1.5  # Increase weight for high-risk entities
        weighted_tp = sum(risk_weight if d.entity_type in ["CREDIT_CARD", "US_SSN", "EMAIL_ADDRESS"] else 1 for d in detections if d in ground_truth)
        weighted_fp = sum(risk_weight if d.entity_type in ["CREDIT_CARD", "US_SSN", "EMAIL_ADDRESS"] else 1 for d in detections if d not in ground_truth)
        weighted_fn = sum(risk_weight if e['entity_type'] in ["CREDIT_CARD", "US_SSN", "EMAIL_ADDRESS"] else 1 for e in ground_truth if e not in detections)
        
        precision = weighted_tp / (weighted_tp + weighted_fp) if (weighted_tp + weighted_fp) > 0 else 0
        recall = weighted_tp / (weighted_tp + weighted_fn) if (weighted_tp + weighted_fn) > 0 else 0
        
        # Calculate F-beta score
        if precision + recall > 0:
            f_beta = (1 + beta**2) * (precision * recall) / ((beta**2 * precision) + recall)
        else:
            f_beta = 0.0
        
        return f_beta

    def calculate_per_scenario_risk(self, detections: List[PIIDetection], text: str) -> Dict[str, float]:
        """
        Calculate per-scenario risk probabilities.
        
        Args:
            detections: List of PIIDetection objects
            text: Original input text
        
        Returns:
            Dictionary of risk probabilities for different scenarios
        """
        scenarios = {
            "identity_theft": ["PERSON", "US_SSN", "CREDIT_CARD"],
            "financial_fraud": ["CREDIT_CARD", "BANK_ACCOUNT", "IBAN"],
            "phishing": ["EMAIL_ADDRESS", "PHONE_NUMBER", "USERNAME"],
            "location_tracking": ["LOCATION", "GPS_COORDINATES", "IP_ADDRESS"],
        }
        
        risk_probabilities = {}
        
        for scenario, risk_entities in scenarios.items():
            scenario_detections = [d for d in detections if d.entity_type in risk_entities]
            if scenario_detections:
                # Calculate risk based on number and sensitivity of detected entities
                risk_score = sum(self.sensitivity_levels.get(d.entity_type, 0.5) * d.confidence for d in scenario_detections)
                risk_probabilities[scenario] = min(1.0, risk_score / len(risk_entities))
            else:
                risk_probabilities[scenario] = 0.0
        
        return risk_probabilities

    def calculate_leakage_adjusted_utility(self, original_text: str, redacted_text: str, task_performance: float) -> float:
        """
        Calculate Leakage-Adjusted Utility metric.
        
        Args:
            original_text: Original input text
            redacted_text: Redacted text after PII removal
            task_performance: Performance score of the downstream task (e.g., answer accuracy)
        
        Returns:
            Leakage-Adjusted Utility score
        """
        # Calculate information retention
        retention_ratio = len(redacted_text) / len(original_text)
        
        # Calculate PII leakage (inverse of retention for simplicity)
        leakage_ratio = 1 - retention_ratio
        
        # Adjust task performance based on leakage
        leakage_penalty = leakage_ratio * 0.5  # Adjust penalty factor as needed
        adjusted_performance = task_performance * (1 - leakage_penalty)
        
        return adjusted_performance

    def evaluate_privacy_centric_metrics(self, texts: List[str], ground_truth: List[List[Dict]], task_performances: List[float]) -> Dict:
        """
        Evaluate the model using privacy-centric metrics.
        
        Args:
            texts: List of input texts
            ground_truth: List of ground truth PII entities for each text
            task_performances: List of downstream task performance scores for each text
        
        Returns:
            Dictionary of privacy-centric metric results
        """
        results = {
            "risk_weighted_f_beta": [],
            "per_scenario_risks": [],
            "leakage_adjusted_utility": []
        }
        
        for text, gt, task_perf in zip(texts, ground_truth, task_performances):
            detections = self.detect_pii(text)
            
            # Calculate risk-weighted F-beta
            f_beta = self.calculate_risk_weighted_f_beta(detections, gt)
            results["risk_weighted_f_beta"].append(f_beta)
            
            # Calculate per-scenario risks
            scenario_risks = self.calculate_per_scenario_risk(detections, text)
            results["per_scenario_risks"].append(scenario_risks)
            
            # Calculate Leakage-Adjusted Utility
            redacted_text, _ = self.redact_text(text)
            lau = self.calculate_leakage_adjusted_utility(text, redacted_text, task_perf)
            results["leakage_adjusted_utility"].append(lau)
        
        # Calculate average metrics
        results["avg_risk_weighted_f_beta"] = sum(results["risk_weighted_f_beta"]) / len(results["risk_weighted_f_beta"])
        results["avg_leakage_adjusted_utility"] = sum(results["leakage_adjusted_utility"]) / len(results["leakage_adjusted_utility"])
        
        # Calculate average per-scenario risks
        avg_scenario_risks = {}
        for scenario in results["per_scenario_risks"][0].keys():
            avg_scenario_risks[scenario] = sum(r[scenario] for r in results["per_scenario_risks"]) / len(results["per_scenario_risks"])
        results["avg_per_scenario_risks"] = avg_scenario_risks
        
        return results

    def generate_paper_outlines(self) -> Dict[str, List[str]]:
        """
        Generate outlines for the Methods and Experiments sections of the paper.

        Returns:
            Dictionary containing outlines for Methods and Experiments sections
        """
        methods_outline = [
            "1. Hybrid Privacy-Aware Routing Layer",
            "   1.1. On-device PII detection ensemble",
            "      - spaCy NER",
            "      - Microsoft Presidio",
            "      - Custom regex patterns",
            "      - Transformer-based NER (BERT)",
            "   1.2. Meta-model for ensemble calibration",
            "      - Logistic regression on detector outputs",
            "      - Feature extraction and preprocessing",
            "   1.3. Privacy risk scoring",
            "      - Entity type sensitivity levels",
            "      - Confidence-weighted risk calculation",
            "   1.4. Routing decision framework",
            "      - Local-only processing",
            "      - Redacted cloud processing",
            "      - Full cloud processing",
            "2. Knowledge Graph-Assisted PII Validation",
            "   2.1. Lightweight PII ontology",
            "   2.2. Consistency checking with knowledge graph",
            "   2.3. Confidence adjustment based on KG validation",
            "3. Distilled On-Device PII Guardrail",
            "   3.1. Teacher ensemble model",
            "   3.2. Student DistilBERT model",
            "   3.3. Knowledge distillation process",
            "4. Privacy-Centric Evaluation Metrics",
            "   4.1. Risk-weighted F-beta score",
            "   4.2. Per-scenario risk curves",
            "   4.3. Leakage-Adjusted Utility metric"
        ]

        experiments_outline = [
            "1. Datasets",
            "   1.1. ai4privacy/pii-masking-200k dataset",
            "   1.2. Custom domain-specific PII datasets",
            "2. Evaluation Setup",
            "   2.1. Hardware and software specifications",
            "   2.2. Hyperparameter tuning methodology",
            "3. Baseline Models",
            "   3.1. Individual detector performance (spaCy, Presidio, regex, BERT)",
            "   3.2. Simple ensemble (majority voting)",
            "4. Ensemble Model Evaluation",
            "   4.1. Performance metrics (Precision, Recall, F1-score)",
            "   4.2. Type-specific performance analysis",
            "   4.3. Confusion matrix and error analysis",
            "5. Meta-Model Performance",
            "   5.1. Comparison with baseline ensemble",
            "   5.2. Feature importance analysis",
            "6. Routing Decision Effectiveness",
            "   6.1. Distribution of routing decisions",
            "   6.2. Privacy score correlation with ground truth sensitivity",
            "7. Knowledge Graph Validation Impact",
            "   7.1. Improvement in precision and recall",
            "   7.2. Reduction in false positives for ambiguous entities",
            "8. Distilled Model Evaluation",
            "   8.1. Performance comparison with teacher ensemble",
            "   8.2. Model size and inference time analysis",
            "   8.3. On-device resource utilization",
            "9. Privacy-Centric Metrics Analysis",
            "   9.1. Risk-weighted F-beta score results",
            "   9.2. Per-scenario risk curve interpretation",
            "   9.3. Leakage-Adjusted Utility in different use cases",
            "10. Ablation Studies",
            "    10.1. Impact of individual components on overall performance",
            "    10.2. Sensitivity analysis of confidence thresholds",
            "11. Real-world Application Case Studies",
            "    11.1. Integration with a chatbot system",
            "    11.2. Privacy-preserving data analytics pipeline"
        ]

        return {
            "methods_outline": methods_outline,
            "experiments_outline": experiments_outline
        }
    
    def init_kg_verifier(self):
        """Initialize Knowledge Graph for public entity detection (optional enhancement)."""
        try:
            from src.cloud_verification.knowledge_graph import KnowledgeGraphVerifier
            logger.info("Initializing Knowledge Graph for public entity detection...")
            self.kg_verifier = KnowledgeGraphVerifier()
            logger.info("✓ Knowledge Graph ready for entity classification")
            return True
        except Exception as e:
            logger.warning(f"Could not load Knowledge Graph: {e}")
            self.kg_verifier = None
            return False
    
    def is_public_entity(self, entity_text: str, entity_type: str, context: str = "") -> Dict:
        """
        Determine if entity is public knowledge using context-aware disambiguation.
        
        Novel Contribution: Privacy-first approach with contextual signals
        1. Check Wikipedia for the entity
        2. If found, analyze context:
           - Personal reference ("my name is", "I am") → PRIVATE
           - No personal pronoun + title/role → PUBLIC
           - Ambiguous → DEFAULT TO PRIVATE
        """
        entity_lower = entity_text.lower().strip()
        context_lower = context.lower()
        
        # STEP 1: Check for PERSONAL CONTEXT first (highest priority)
        if entity_type == "PERSON":
            # Find entity position in context
            entity_pos = context_lower.find(entity_lower)
            if entity_pos != -1:
                # Check for EXACT personal reference patterns with the entity
                exact_patterns = [
                    f"my name is {entity_lower}",
                    f"i am {entity_lower}",
                    f"i'm {entity_lower}",
                    f"call me {entity_lower}",
                    f"this is {entity_lower}",
                ]
                
                for pattern in exact_patterns:
                    if pattern in context_lower:
                        logger.info(f"Personal reference detected: '{pattern}' → PRIVATE")
                        return {
                            'is_public': False,
                            'confidence': 0.95,
                            'reasoning': f"Personal reference detected: '{pattern}' → treating as PRIVATE"
                        }
                
                # Check for personal indicators IMMEDIATELY before entity (within 15 chars max)
                before_entity = context_lower[max(0, entity_pos - 15):entity_pos].strip()
                
                # Only trigger if indicator is RIGHT before the entity
                immediate_indicators = ["my name is", "i am", "i'm", "call me"]
                for indicator in immediate_indicators:
                    if before_entity.endswith(indicator):
                        logger.info(f"Personal reference detected: '{indicator}' immediately before '{entity_text}' → PRIVATE")
                        return {
                            'is_public': False,
                            'confidence': 0.95,
                            'reasoning': f"Personal reference detected: '{indicator}' → treating as PRIVATE"
                        }
        
        # STEP 2: Check for PUBLIC ROLE/TITLE indicators
        if entity_type == "PERSON":
            public_roles = [
                'president', 'prime minister', 'king', 'queen', 'emperor',
                'ceo', 'founder', 'chairman', 'senator', 'governor',
                'mayor', 'minister', 'chancellor', 'pope', 'archbishop'
            ]
            
            # Find entity position
            entity_pos = context_lower.find(entity_lower)
            if entity_pos != -1:
                # Check words immediately before entity (within 20 chars)
                before_entity = context_lower[max(0, entity_pos - 20):entity_pos].strip()
                
                for role in public_roles:
                    # Check if role word appears RIGHT before the name (like "President Trump")
                    if before_entity.endswith(role):
                        logger.info(f"Public title detected: '{role} {entity_text}' → Checking Wikipedia")
                        # Continue to Wikipedia check with high confidence this is public
                        break
        
        # STEP 3: Try Knowledge Graph (if available)
        if hasattr(self, 'kg_verifier') and self.kg_verifier:
            try:
                query = f"Is {entity_text} a well-known entity?"
                kg_result = self.kg_verifier.verify_claim_with_graph(query)
                
                if kg_result.is_supported and kg_result.confidence_score > 0.7:
                    # Even if KG says public, check for personal context override
                    if entity_type == "PERSON":
                        # Already checked personal context above, so this is safe
                        return {
                            'is_public': True,
                            'confidence': kg_result.confidence_score,
                            'reasoning': 'Verified in knowledge graph (no personal context found)'
                        }
            except Exception as e:
                logger.debug(f"KG query failed: {e}")
        
        # STEP 4: Wikipedia API check with context awareness
        if entity_type in ["LOCATION", "GPE", "PERSON", "ORG"]:
            wiki_result = self._check_wikipedia(entity_text, entity_type)
            
            if wiki_result['is_public']:
                # For PERSON entities, be extra cautious
                if entity_type == "PERSON":
                    # Check if this looks like a personal reference
                    # (we already checked above, so if we're here, no personal indicators found)
                    
                    # Additional check: Is this a common name that might be ambiguous?
                    # For now, trust Wikipedia for non-personal contexts
                    logger.info(f"Wikipedia found '{entity_text}' but no personal context → PUBLIC")
                    return {
                        'is_public': True,
                        'confidence': wiki_result['confidence'] * 0.9,  # Slightly reduce confidence
                        'reasoning': wiki_result['reasoning'] + ' (no personal context detected)'
                    }
                else:
                    # For locations and organizations, trust Wikipedia more
                    return wiki_result
        
        # STEP 5: Default to PRIVATE (privacy-first approach)
        logger.info(f"No strong evidence for public status → DEFAULT TO PRIVATE")
        return {
            'is_public': False,
            'confidence': 0.8,
            'reasoning': 'Ambiguous or not found → defaulting to PRIVATE for safety'
        }
    
    def _check_wikipedia(self, entity_text: str, entity_type: str) -> Dict:
        """
        Check if entity exists in Wikipedia (indicating public knowledge).
        Uses Wikipedia API for real-time, scalable public entity detection.
        """
        try:
            import requests
            
            # Wikipedia API search endpoint
            url = "https://en.wikipedia.org/w/api.php"
            params = {
                'action': 'query',
                'format': 'json',
                'list': 'search',
                'srsearch': entity_text,
                'srlimit': 1
            }
            
            # Wikipedia requires a User-Agent header
            headers = {
                'User-Agent': 'HybridLLMPrivacy/1.0 (Privacy-preserving NLP research; educational use)'
            }
            
            logger.info(f"Querying Wikipedia API for '{entity_text}'...")
            response = requests.get(url, params=params, headers=headers, timeout=3)
            response.raise_for_status()
            data = response.json()
            
            logger.info(f"Wikipedia API response: {data}")
            
            if 'query' in data and 'search' in data['query'] and len(data['query']['search']) > 0:
                result = data['query']['search'][0]
                title = result.get('title', '')
                snippet = result.get('snippet', '')
                
                logger.info(f"Found Wikipedia article: '{title}'")
                
                # Check for exact or close match
                entity_lower = entity_text.lower()
                title_lower = title.lower()
                
                # Exact match or entity is in title
                if entity_lower == title_lower or entity_lower in title_lower:
                    return {
                        'is_public': True,
                        'confidence': 0.95,
                        'reasoning': f'Found in Wikipedia: {title}'
                    }
                # Title contains entity or vice versa (e.g., "Bengal" matches "West Bengal")
                elif title_lower in entity_lower or entity_lower in title_lower:
                    return {
                        'is_public': True,
                        'confidence': 0.85,
                        'reasoning': f'Related Wikipedia article: {title}'
                    }
                # Check snippet for relevance
                elif entity_lower in snippet.lower():
                    return {
                        'is_public': True,
                        'confidence': 0.75,
                        'reasoning': f'Mentioned in Wikipedia: {title}'
                    }
            else:
                logger.info(f"No Wikipedia results found for '{entity_text}'")
            
        except requests.exceptions.RequestException as e:
            logger.warning(f"Wikipedia API request failed for '{entity_text}': {e}")
        except Exception as e:
            logger.warning(f"Wikipedia API check error for '{entity_text}': {e}")
        
        return {'is_public': False, 'confidence': 0.0, 'reasoning': 'Not found in Wikipedia'}
    
    def detect_pii_with_public_filter(self, text: str) -> Dict:
        """
        Detect PII and separate private vs public entities.
        
        Returns dict with 'private_entities', 'public_entities', stats
        """
        all_detections = self.detect_pii(text)
        
        private_entities = []
        public_entities = []
        
        for detection in all_detections:
            # Always protect financial & contact info
            if detection.entity_type in ["EMAIL", "PHONE", "CREDIT_CARD", "SSN", 
                                         "PHONE_NUMBER", "EMAIL_ADDRESS", "US_SSN",
                                         "IP_ADDRESS", "PASSWORD", "USERNAME"]:
                private_entities.append(detection)
            # Check PERSON, LOCATION, ORG for public status
            elif detection.entity_type in ["PERSON", "LOCATION", "GPE", "ORG"]:
                logger.info(f"Checking if '{detection.text}' (type: {detection.entity_type}) is public...")
                public_status = self.is_public_entity(detection.text, detection.entity_type, text)
                logger.info(f"Result: is_public={public_status['is_public']}, confidence={public_status['confidence']}, reasoning={public_status['reasoning']}")
                
                if public_status['is_public'] and public_status['confidence'] > 0.6:
                    public_entities.append({
                        'detection': detection,
                        'confidence': public_status['confidence'],
                        'reasoning': public_status['reasoning']
                    })
                else:
                    private_entities.append(detection)
            else:
                # Other types: treat as private by default
                private_entities.append(detection)
        
        return {
            'private_entities': private_entities,
            'public_entities': public_entities,
            'num_private': len(private_entities),
            'num_public': len(public_entities),
            'num_total': len(all_detections)
        }


# Utility function for dataset loading (used by external evaluation modules)
def load_pii_training_data():
    """Load the ai4privacy/pii-masking-200k dataset."""
    try:
        from datasets import load_dataset
        logger.info("Loading ai4privacy/pii-masking-200k dataset...")
        dataset = load_dataset("ai4privacy/pii-masking-200k")
        logger.info(f"Dataset loaded successfully. Train: {len(dataset['train'])} samples")
        return dataset
    except Exception as e:
        logger.error(f"Failed to load ai4privacy dataset: {e}")
        logger.error("Make sure to install datasets: pip install datasets")
        return None


# Comprehensive evaluation functions integrated from proper_ai4privacy_evaluation.py
def extract_ground_truth_from_privacy_mask(sample: Dict) -> Tuple[str, List[Dict]]:
    """
    Extract ground truth entities from ai4privacy privacy_mask field.
    
    Returns:
        Tuple of (source_text, list_of_ground_truth_entities)
    """
    source_text = sample.get('source_text', '')
    privacy_mask = sample.get('privacy_mask', [])
    
    # Convert privacy_mask to our format
    entities = []
    for mask_item in privacy_mask:
        entities.append({
            'entity_type': mask_item['label'],
            'text': mask_item['value'],
            'start': mask_item['start'],
            'end': mask_item['end']
        })
    
    return source_text, entities


def calculate_entity_match(pred_entity: Dict, true_entity: Dict, 
                          overlap_threshold: float = 0.3) -> bool:
    """Calculate if predicted and true entities match."""
    pred_start, pred_end = pred_entity['start'], pred_entity['end']
    true_start, true_end = true_entity['start'], true_entity['end']
    
    # Calculate character-level overlap
    overlap_start = max(pred_start, true_start)
    overlap_end = min(pred_end, true_end)
    overlap_length = max(0, overlap_end - overlap_start)
    
    # Calculate overlap ratios
    pred_length = pred_end - pred_start
    true_length = true_end - true_start
    
    if pred_length == 0 or true_length == 0:
        return False
    
    # Use IoU (Intersection over Union) for better matching
    union_length = pred_length + true_length - overlap_length
    iou = overlap_length / union_length if union_length > 0 else 0
    
    # Use a lower threshold for better partial matches
    return iou >= overlap_threshold


def map_entity_types(predicted_type: str, true_type: str) -> bool:
    """Map between our detector's entity types and ai4privacy labels."""
    
    # Comprehensive mapping between detector types and ai4privacy types
    type_mappings = {
        'PERSON': ['FIRSTNAME', 'LASTNAME', 'FULLNAME', 'PERSON', 'MIDDLENAME', 'PREFIX'],
        'EMAIL': ['EMAIL', 'EMAIL_ADDRESS'],
        'PHONE': ['PHONE', 'PHONEIMEI', 'PHONE_NUMBER', 'PHONENUMBER'],
        'PHONENUMBER': ['PHONE', 'PHONEIMEI', 'PHONE_NUMBER', 'PHONENUMBER'],
        'CREDIT_CARD': ['CREDITCARD', 'MASKEDNUMBER', 'CREDITCARDNUMBER', 'CREDIT_CARD', 'CREDITCARDISSUER', 'CREDITCARDCVV'],
        'CREDITCARDNUMBER': ['CREDITCARD', 'MASKEDNUMBER', 'CREDITCARDNUMBER'],
        'MASKEDNUMBER': ['MASKEDNUMBER', 'CREDITCARD'],
        'SSN': ['SSN', 'US_SSN'],
        'LOCATION': ['CITY', 'STATE', 'COUNTRY', 'ADDRESS', 'BUILDINGNUMBER', 'LOCATION', 'STREET', 'COUNTY', 'ZIPCODE', 'SECONDARYADDRESS', 'ORDINALDIRECTION'],
        'CITY': ['CITY', 'LOCATION'],
        'STATE': ['STATE', 'LOCATION'],
        'COUNTY': ['COUNTY', 'LOCATION'],
        'STREET': ['STREET', 'ADDRESS', 'LOCATION'],
        'ZIPCODE': ['ZIPCODE', 'LOCATION'],
        'ORG': ['COMPANY', 'ORGANIZATION', 'COMPANYNAME', 'ORG'],
        'COMPANY': ['COMPANY', 'COMPANYNAME', 'ORG', 'ACCOUNTNAME'],
        'COMPANYNAME': ['COMPANY', 'COMPANYNAME', 'ORG'],
        'DATE': ['DATE', 'TIME', 'DOB', 'DATE_TIME'],
        'TIME': ['TIME', 'DATE_TIME'],
        'DOB': ['DOB', 'DATE'],
        'AGE': ['AGE'],
        'IP': ['IP', 'IPV4', 'IPV6', 'IP_ADDRESS'],
        'IPV4': ['IP', 'IPV4', 'IP_ADDRESS'],
        'IPV6': ['IP', 'IPV6', 'IP_ADDRESS'],
        'URL': ['URL'],
        'USERNAME': ['USERNAME', 'ACCOUNTNAME'],
        'PASSWORD': ['PASSWORD'],
        'GENDER': ['GENDER', 'SEX'],
        'SEX': ['SEX', 'GENDER'],
        'JOBTITLE': ['JOBTITLE', 'JOBTYPE', 'JOBAREA'],
        'BITCOINADDRESS': ['BITCOINADDRESS', 'LITECOINADDRESS'],
        'ETHEREUMADDRESS': ['ETHEREUMADDRESS'],
        'MAC': ['MAC'],
        'IBAN': ['IBAN', 'BIC'],
        'ACCOUNTNUMBER': ['ACCOUNTNUMBER', 'ACCOUNTNAME'],
        'VEHICLEVIN': ['VEHICLEVIN'],
        'VEHICLEVRM': ['VEHICLEVRM'],
        'USERAGENT': ['USERAGENT'],
        'NEARBYGPSCOORDINATE': ['NEARBYGPSCOORDINATE'],
        'CURRENCYCODE': ['CURRENCYCODE', 'CURRENCY', 'CURRENCYNAME', 'CURRENCYSYMBOL'],
        'EYECOLOR': ['EYECOLOR'],
        'HEIGHT': ['HEIGHT'],
        'PREFIX': ['PREFIX', 'PERSON'],
        'SECONDARYADDRESS': ['SECONDARYADDRESS', 'ADDRESS'],
        'PIN': ['PIN', 'PASSWORD'],
        'AMOUNT': ['AMOUNT'],
        'MISC': ['MISC', 'UNKNOWN']
    }
    
    # Normalize types for comparison
    pred_upper = predicted_type.upper()
    true_upper = true_type.upper()
    
    # Direct match
    if pred_upper == true_upper:
        return True
    
    # Check if predicted type maps to the true type
    for detector_type, ai4privacy_types in type_mappings.items():
        ai4privacy_upper = [t.upper() for t in ai4privacy_types]
        if pred_upper == detector_type.upper() and true_upper in ai4privacy_upper:
            return True
        if true_upper == detector_type.upper() and pred_upper in ai4privacy_upper:
            return True
        if pred_upper in ai4privacy_upper and true_upper in ai4privacy_upper:
            return True
    
    return False


def evaluate_detector_comprehensive(detector: 'PIIDetector', num_samples: int = 100) -> Dict:
    """
    Comprehensive evaluation using ai4privacy structured annotations.
    """
    print(f"Loading ai4privacy dataset for comprehensive evaluation of {num_samples} samples...")
    
    dataset = load_pii_training_data()
    if dataset is None:
        return {}
    
    # Evaluation metrics
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    total_predicted = 0
    total_true = 0
    
    # Type-specific metrics
    type_metrics = {}
    
    # Process samples
    eval_samples = dataset['train'].select(range(min(num_samples, len(dataset['train']))))
    
    for i, sample in enumerate(eval_samples):
        try:
            # Extract ground truth using privacy_mask
            source_text, true_entities = extract_ground_truth_from_privacy_mask(sample)
            
            if not source_text or not true_entities:
                continue
            
            # Get detector predictions
            detections = detector.detect_pii(source_text)
            
            # Convert predictions to comparable format
            predicted_entities = []
            for detection in detections:
                predicted_entities.append({
                    'entity_type': detection.entity_type,
                    'text': detection.text,
                    'start': detection.start,
                    'end': detection.end,
                    'confidence': detection.confidence
                })
            
            total_predicted += len(predicted_entities)
            total_true += len(true_entities)
            
            # Track type-specific counts
            for true_entity in true_entities:
                entity_type = true_entity['entity_type']
                if entity_type not in type_metrics:
                    type_metrics[entity_type] = {'tp': 0, 'fp': 0, 'fn': 0}
            
            # Find matches using optimal matching algorithm
            matched_predictions = set()
            matched_true_entities = set()
            
            for p_idx, pred_entity in enumerate(predicted_entities):
                best_match = None
                best_iou = 0
                
                for t_idx, true_entity in enumerate(true_entities):
                    if t_idx in matched_true_entities:
                        continue
                        
                    # Check if types are compatible and entities overlap
                    if (calculate_entity_match(pred_entity, true_entity, overlap_threshold=0.3) and
                        map_entity_types(pred_entity['entity_type'], true_entity['entity_type'])):
                        
                        # Calculate IoU for this match
                        overlap_start = max(pred_entity['start'], true_entity['start'])
                        overlap_end = min(pred_entity['end'], true_entity['end'])
                        overlap_length = max(0, overlap_end - overlap_start)
                        
                        pred_length = pred_entity['end'] - pred_entity['start']
                        true_length = true_entity['end'] - true_entity['start']
                        union_length = pred_length + true_length - overlap_length
                        
                        iou = overlap_length / union_length if union_length > 0 else 0
                        
                        if iou > best_iou:
                            best_iou = iou
                            best_match = t_idx
                
                # Record the best match if found
                if best_match is not None:
                    matched_predictions.add(p_idx)
                    matched_true_entities.add(best_match)
                    true_positives += 1
                    
                    # Update type-specific metrics
                    true_type = true_entities[best_match]['entity_type']
                    type_metrics[true_type]['tp'] += 1
            
            # Count false positives and false negatives
            false_positives += len(predicted_entities) - len(matched_predictions)
            false_negatives += len(true_entities) - len(matched_true_entities)
            
            # Update type-specific FP and FN
            for p_idx, pred_entity in enumerate(predicted_entities):
                if p_idx not in matched_predictions:
                    # This is a false positive
                    pred_type = pred_entity['entity_type']
                    # Find the closest true type for mapping
                    for true_entity in true_entities:
                        if map_entity_types(pred_type, true_entity['entity_type']):
                            type_metrics[true_entity['entity_type']]['fp'] += 1
                            break
            
            for t_idx, true_entity in enumerate(true_entities):
                if t_idx not in matched_true_entities:
                    type_metrics[true_entity['entity_type']]['fn'] += 1
            
            if (i + 1) % 50 == 0:
                print(f"Processed {i + 1}/{num_samples} samples...")
        
        except Exception as e:
            logger.warning(f"Error processing sample {i}: {e}")
            continue
    
    # Calculate overall metrics
    precision = true_positives / total_predicted if total_predicted > 0 else 0
    recall = true_positives / total_true if total_true > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # Calculate type-specific metrics
    type_results = {}
    for entity_type, counts in type_metrics.items():
        tp, fp, fn = counts['tp'], counts['fp'], counts['fn']
        type_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        type_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        type_f1 = 2 * (type_precision * type_recall) / (type_precision + type_recall) if (type_precision + type_recall) > 0 else 0
        
        type_results[entity_type] = {
            'precision': type_precision,
            'recall': type_recall,
            'f1_score': type_f1,
            'true_positives': tp,
            'false_positives': fp,
            'false_negatives': fn
        }
    
    results = {
        "evaluation_method": "comprehensive_ai4privacy_evaluation",
        "samples_processed": len(eval_samples),
        "total_entities_predicted": total_predicted,
        "total_entities_true": total_true,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "type_specific_results": type_results
    }
    
    return results


def print_evaluation_results(results: Dict):
    """Print comprehensive evaluation results."""
    print("\n" + "="*70)
    print("COMPREHENSIVE PII DETECTOR EVALUATION RESULTS")
    print("="*70)
    
    print("\n📊 OVERALL PERFORMANCE:")
    print(f"  Samples Processed: {results['samples_processed']}")
    print(f"  Total Entities Predicted: {results['total_entities_predicted']}")
    print(f"  Total Entities in Ground Truth: {results['total_entities_true']}")
    print(f"  Precision: {results['precision']:.3f}")
    print(f"  Recall: {results['recall']:.3f}")
    print(f"  F1 Score: {results['f1_score']:.3f}")
    
    # Performance interpretation
    f1_score = results['f1_score']
    if f1_score > 0.8:
        status = "🟢 EXCELLENT"
        interpretation = "Strong performance suitable for production use"
    elif f1_score > 0.6:
        status = "🟡 GOOD"
        interpretation = "Reasonable performance with room for improvement"
    elif f1_score > 0.4:
        status = "🟠 FAIR"
        interpretation = "Moderate performance, needs optimization"
    else:
        status = "🔴 NEEDS IMPROVEMENT"
        interpretation = "Significant issues requiring attention"
    
    print(f"\n📈 PERFORMANCE STATUS: {status}")
    print(f"  {interpretation}")
    
    # Type-specific results
    print("\n🎯 TYPE-SPECIFIC PERFORMANCE:")
    type_results = results.get('type_specific_results', {})
    
    if type_results:
        # Sort by F1 score for better readability
        sorted_types = sorted(type_results.items(), key=lambda x: x[1]['f1_score'], reverse=True)
        
        print(f"  {'Type':<15} {'Precision':<10} {'Recall':<10} {'F1':<10} {'TP':<5} {'FP':<5} {'FN':<5}")
        print(f"  {'-'*15} {'-'*10} {'-'*10} {'-'*10} {'-'*5} {'-'*5} {'-'*5}")
        
        for entity_type, metrics in sorted_types:
            print(f"  {entity_type:<15} {metrics['precision']:<10.3f} {metrics['recall']:<10.3f} "
                  f"{metrics['f1_score']:<10.3f} {metrics['true_positives']:<5d} "
                  f"{metrics['false_positives']:<5d} {metrics['false_negatives']:<5d}")
    
    print("\n💡 RECOMMENDATIONS:")
    
    # Generate specific recommendations
    precision, recall = results['precision'], results['recall']
    
    if precision < 0.5:
        print("  • High false positive rate - consider increasing confidence thresholds")
    if recall < 0.5:
        print("  • Missing many entities - consider adding more detection methods")
    if abs(precision - recall) > 0.2:
        if precision > recall:
            print("  • Precision-focused system - good for high-confidence applications")
        else:
            print("  • Recall-focused system - good for comprehensive detection")
    
    # Type-specific recommendations
    if type_results:
        weak_types = [t for t, m in type_results.items() if m['f1_score'] < 0.3]
        if weak_types:
            print(f"  • Improve detection for: {', '.join(weak_types[:10])}")
            if len(weak_types) > 10:
                print(f"    ... and {len(weak_types) - 10} more types")
    
    print("="*70)

    def route_query_strict(self, query: str, pii_entities: List['PIIEntity']) -> str:
        """
        FIX #3: Strict PII-based routing with deterministic rules.
        
        Returns: "on_device", "hybrid", or "cloud"
        """
        # STRICT RULES: These ALWAYS route to on-device
        
        # Rule 1: Credit card → ALWAYS on-device
        if any('CREDIT_CARD' in e.entity_type.upper() for e in pii_entities):
            return "on_device"
        
        # Rule 2: Email → ALWAYS on-device
        if any('EMAIL' in e.entity_type.upper() for e in pii_entities):
            return "on_device"
        
        # Rule 3: Phone → ALWAYS on-device
        if any('PHONE' in e.entity_type.upper() for e in pii_entities):
            return "on_device"
        
        # Rule 4: SSN → ALWAYS on-device
        if any('SSN' in e.entity_type.upper() for e in pii_entities):
            return "on_device"
        
        # Rule 5: Address/Location + first-person pronoun → on-device
        has_location = any(e.entity_type in ['LOCATION', 'GPE'] for e in pii_entities)
        has_first_person = any(word in query.lower() for word in [' i ', ' my ', ' me ', 'i '])
        if has_location and has_first_person:
            return "on_device"
        
        # Rule 6: Person name + first-person → on-device
        has_person = any(e.entity_type == 'PERSON' for e in pii_entities)
        if has_person and has_first_person:
            return "on_device"
        
        # For remaining cases, use privacy score with LOWERED threshold
        privacy_score = self.get_privacy_score(pii_entities)
        
        # LOWERED from 0.8 to 0.6
        if privacy_score > 0.6:
            return "on_device"
        elif privacy_score > 0.3:
            return "hybrid"  # Mask PII before cloud
        else:
            return "cloud"


if __name__ == "__main__":
    # Initialize the detector
    detector = PIIDetector()
    
    print("=== Comprehensive PII Detector Evaluation on ai4privacy Dataset ===")
    
    # Run comprehensive evaluation directly
    print("Starting comprehensive evaluation on ai4privacy dataset...")
    eval_results = evaluate_detector_comprehensive(detector, num_samples=300)
    
    # Print results
    if eval_results:
        print_evaluation_results(eval_results)
        
        # Save results
        import json
        with open('comprehensive_evaluation_results.json', 'w') as f:
            json.dump(eval_results, f, indent=2)
        print("\n📁 Detailed results saved to: comprehensive_evaluation_results.json")
    
    print("\n📊 Comprehensive evaluation completed")
    print("📈 All functionality consolidated in one file for easy use and development")
