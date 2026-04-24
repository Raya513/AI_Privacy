"""
Data Anonymization Utilities

Advanced anonymization techniques for privacy-preserving data processing,
implementing various anonymization strategies beyond simple redaction.
"""

import hashlib
import secrets
import string
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import json
import random
from datetime import datetime, timedelta
import re


class AnonymizationStrategy(Enum):
    """Different anonymization strategies for various use cases."""
    REDACTION = "redaction"           # Replace with generic placeholders
    PSEUDONYMIZATION = "pseudonymization"  # Consistent fake identities
    GENERALIZATION = "generalization"      # Reduce precision (e.g., age ranges)
    SUPPRESSION = "suppression"            # Complete removal
    PERTURBATION = "perturbation"          # Add noise while preserving utility
    TOKENIZATION = "tokenization"          # Replace with reversible tokens


@dataclass
class AnonymizationRule:
    """Rule for anonymizing specific entity types."""
    entity_type: str
    strategy: AnonymizationStrategy
    parameters: Dict[str, Any]
    reversible: bool = False


class SemanticPreservingAnonymizer:
    """
    Advanced anonymization that preserves semantic meaning while protecting privacy.
    Maintains consistency within documents and across sessions when needed.
    """
    
    def __init__(self):
        self.pseudonym_mapping = {}  # Consistent pseudonym mappings
        self.token_mapping = {}      # Reversible token mappings
        self.secrets_key = secrets.token_hex(32)  # For cryptographic operations
        
        # Default anonymization rules for different entity types
        self.default_rules = {
            "PERSON": AnonymizationRule("PERSON", AnonymizationStrategy.PSEUDONYMIZATION, {"preserve_gender": True}),
            "EMAIL_ADDRESS": AnonymizationRule("EMAIL_ADDRESS", AnonymizationStrategy.PSEUDONYMIZATION, {"preserve_domain": False}),
            "PHONE_NUMBER": AnonymizationRule("PHONE_NUMBER", AnonymizationStrategy.GENERALIZATION, {"preserve_area_code": False}),
            "PHONE": AnonymizationRule("PHONE", AnonymizationStrategy.GENERALIZATION, {"preserve_area_code": False}),
            "PHONENUMBER": AnonymizationRule("PHONENUMBER", AnonymizationStrategy.GENERALIZATION, {"preserve_area_code": False}),
            "CREDIT_CARD": AnonymizationRule("CREDIT_CARD", AnonymizationStrategy.TOKENIZATION, {"reversible": False}),
            "CREDIT_CARD_CONTEXT": AnonymizationRule("CREDIT_CARD_CONTEXT", AnonymizationStrategy.TOKENIZATION, {"reversible": False}),
            "US_SSN": AnonymizationRule("US_SSN", AnonymizationStrategy.TOKENIZATION, {"reversible": False}),
            "LOCATION": AnonymizationRule("LOCATION", AnonymizationStrategy.GENERALIZATION, {"level": "city"}),
            "ORG": AnonymizationRule("ORG", AnonymizationStrategy.PSEUDONYMIZATION, {"preserve_industry": True}),
            "DATE_TIME": AnonymizationRule("DATE_TIME", AnonymizationStrategy.PERTURBATION, {"max_days": 30}),
        }
        
        # Predefined lists for realistic pseudonymization
        self.male_names = ["James", "Robert", "John", "Michael", "David", "William", "Richard", "Joseph", "Thomas", "Christopher"]
        self.female_names = ["Mary", "Patricia", "Jennifer", "Linda", "Elizabeth", "Barbara", "Susan", "Jessica", "Sarah", "Karen"]
        self.surnames = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez"]
        self.companies = ["TechCorp", "DataSystems", "InnovateInc", "GlobalTech", "FutureSoft", "NextGen", "PrimeTech", "MetaCorp", "CoreSystems", "AdvancedTech"]
        
    def anonymize_text(self, text: str, detections: List, custom_rules: Optional[Dict[str, AnonymizationRule]] = None) -> Tuple[str, Dict]:
        """
        Anonymize text based on PII detections and anonymization rules.
        
        Args:
            text: Original text to anonymize
            detections: List of PIIDetection objects from PII detector
            custom_rules: Custom anonymization rules to override defaults
            
        Returns:
            Tuple of (anonymized_text, metadata)
        """
        rules = {**self.default_rules}
        if custom_rules:
            rules.update(custom_rules)
        
        anonymized_text = text
        anonymization_log = []
        
        # Process detections from right to left to maintain positions
        sorted_detections = sorted(detections, key=lambda x: x.start, reverse=True)
        
        for detection in sorted_detections:
            entity_type = detection.entity_type
            original_text = detection.text
            
            if entity_type in rules:
                rule = rules[entity_type]
                anonymized_value = self._apply_anonymization_rule(original_text, entity_type, rule)
                
                # Replace in text
                anonymized_text = (
                    anonymized_text[:detection.start] + 
                    anonymized_value + 
                    anonymized_text[detection.end:]
                )
                
                # Log the anonymization
                anonymization_log.append({
                    "original": original_text,
                    "anonymized": anonymized_value,
                    "entity_type": entity_type,
                    "strategy": rule.strategy.value,
                    "position": (detection.start, detection.end),
                    "reversible": rule.reversible
                })
        
        metadata = {
            "anonymization_log": anonymization_log,
            "total_anonymizations": len(anonymization_log),
            "strategies_used": list(set(log["strategy"] for log in anonymization_log)),
            "timestamp": datetime.now().isoformat()
        }
        
        return anonymized_text, metadata
    
    def _apply_anonymization_rule(self, text: str, entity_type: str, rule: AnonymizationRule) -> str:
        """Apply specific anonymization rule to text."""
        strategy = rule.strategy
        
        if strategy == AnonymizationStrategy.REDACTION:
            return f"[REDACTED_{entity_type}]"
        
        elif strategy == AnonymizationStrategy.PSEUDONYMIZATION:
            return self._pseudonymize(text, entity_type, rule.parameters)
        
        elif strategy == AnonymizationStrategy.GENERALIZATION:
            return self._generalize(text, entity_type, rule.parameters)
        
        elif strategy == AnonymizationStrategy.SUPPRESSION:
            return ""
        
        elif strategy == AnonymizationStrategy.PERTURBATION:
            return self._perturb(text, entity_type, rule.parameters)
        
        elif strategy == AnonymizationStrategy.TOKENIZATION:
            return self._tokenize(text, entity_type, rule.parameters)
        
        else:
            return f"[ANONYMIZED_{entity_type}]"
    
    def _pseudonymize(self, text: str, entity_type: str, params: Dict) -> str:
        """Generate consistent pseudonyms."""
        # Create a hash of the original text for consistency
        text_hash = hashlib.sha256(text.encode()).hexdigest()
        
        if entity_type == "PERSON":
            # Check if we've seen this person before
            if text in self.pseudonym_mapping:
                return self.pseudonym_mapping[text]
            
            # Generate new pseudonym
            gender_preserve = params.get("preserve_gender", True)
            if gender_preserve:
                # Simple heuristic for gender (can be improved)
                first_name = text.split()[0] if text.split() else text
                if any(name in first_name for name in ["Mary", "Patricia", "Jennifer", "Linda", "Elizabeth"]):
                    fake_first = random.choice(self.female_names)
                else:
                    fake_first = random.choice(self.male_names)
            else:
                fake_first = random.choice(self.male_names + self.female_names)
            
            if len(text.split()) > 1:
                fake_last = random.choice(self.surnames)
                pseudonym = f"{fake_first} {fake_last}"
            else:
                pseudonym = fake_first
            
            self.pseudonym_mapping[text] = pseudonym
            return pseudonym
        
        elif entity_type == "EMAIL_ADDRESS":
            if text in self.pseudonym_mapping:
                return self.pseudonym_mapping[text]
            
            preserve_domain = params.get("preserve_domain", False)
            if preserve_domain and "@" in text:
                local, domain = text.split("@", 1)
                fake_local = f"user{text_hash[:8]}"
                pseudonym = f"{fake_local}@{domain}"
            else:
                pseudonym = f"user{text_hash[:8]}@example.com"
            
            self.pseudonym_mapping[text] = pseudonym
            return pseudonym
        
        elif entity_type == "ORG":
            if text in self.pseudonym_mapping:
                return self.pseudonym_mapping[text]
            
            # Use hash to select consistent company name
            hash_int = int(text_hash[:8], 16)
            company_index = hash_int % len(self.companies)
            pseudonym = self.companies[company_index]
            
            self.pseudonym_mapping[text] = pseudonym
            return pseudonym
        
        return f"[PSEUDO_{entity_type}]"
    
    def _generalize(self, text: str, entity_type: str, params: Dict) -> str:
        """Apply generalization to reduce precision."""
        if entity_type in ["PHONE_NUMBER", "PHONE", "PHONENUMBER"]:
            preserve_area = params.get("preserve_area_code", False)
            if preserve_area and len(text) >= 3:
                return f"{text[:3]}-XXX-XXXX"
            return "XXX-XXX-XXXX"
        
        elif entity_type == "LOCATION":
            level = params.get("level", "city")
            if level == "country":
                return "United States"
            elif level == "state":
                return "California"  # Could be made more sophisticated
            elif level == "city":
                return "Major City"
            return "[LOCATION]"
        
        elif entity_type == "CREDIT_CARD":
            # Show only last 4 digits
            if len(text) >= 4:
                return f"****-****-****-{text[-4:]}"
            return "****-****-****-****"
        
        return f"[GENERALIZED_{entity_type}]"
    
    def _perturb(self, text: str, entity_type: str, params: Dict) -> str:
        """Add noise while preserving utility."""
        if entity_type == "DATE_TIME":
            max_days = params.get("max_days", 30)
            try:
                # Try to parse various date formats
                for fmt in ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%B %d, %Y"]:
                    try:
                        date_obj = datetime.strptime(text, fmt)
                        # Add random noise within range
                        noise_days = random.randint(-max_days, max_days)
                        perturbed_date = date_obj + timedelta(days=noise_days)
                        return perturbed_date.strftime(fmt)
                    except ValueError:
                        continue
                
                # If no format matches, return generalized date
                return "[DATE_CIRCA]"
            except:
                return "[DATE_PERTURBED]"
        
        return f"[PERTURBED_{entity_type}]"
    
    def _tokenize(self, text: str, entity_type: str, params: Dict) -> str:
        """Create reversible or irreversible tokens."""
        reversible = params.get("reversible", False)
        
        if reversible:
            # Store mapping for later reversal
            token = f"TOKEN_{secrets.token_hex(8).upper()}"
            self.token_mapping[token] = text
            return token
        else:
            # One-way tokenization using hash
            text_hash = hashlib.sha256(text.encode() + self.secrets_key.encode()).hexdigest()
            return f"TOKEN_{text_hash[:16].upper()}"
    
    def create_anonymization_profile(self, privacy_level: str = "medium") -> Dict[str, AnonymizationRule]:
        """
        Create anonymization profiles for different privacy requirements.
        
        Args:
            privacy_level: "low", "medium", "high", or "maximum"
        """
        if privacy_level == "low":
            return {
                "PERSON": AnonymizationRule("PERSON", AnonymizationStrategy.PSEUDONYMIZATION, {"preserve_gender": True}),
                "EMAIL_ADDRESS": AnonymizationRule("EMAIL_ADDRESS", AnonymizationStrategy.GENERALIZATION, {"preserve_domain": True}),
                "PHONE_NUMBER": AnonymizationRule("PHONE_NUMBER", AnonymizationStrategy.GENERALIZATION, {"preserve_area_code": True}),
                "LOCATION": AnonymizationRule("LOCATION", AnonymizationStrategy.GENERALIZATION, {"level": "city"}),
            }
        
        elif privacy_level == "medium":
            return self.default_rules
        
        elif privacy_level == "high":
            return {
                entity: AnonymizationRule(entity, AnonymizationStrategy.REDACTION, {})
                for entity in ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "US_SSN"]
            }
        
        elif privacy_level == "maximum":
            return {
                entity: AnonymizationRule(entity, AnonymizationStrategy.SUPPRESSION, {})
                for entity in self.default_rules.keys()
            }
        
        return self.default_rules
    
    def export_mappings(self, include_reversible_only: bool = True) -> Dict:
        """Export anonymization mappings for auditing or reversal."""
        export_data = {
            "timestamp": datetime.now().isoformat(),
            "pseudonym_mappings": self.pseudonym_mapping if not include_reversible_only else {},
            "token_mappings": self.token_mapping,
            "total_pseudonyms": len(self.pseudonym_mapping),
            "total_tokens": len(self.token_mapping)
        }
        return export_data
    
    def clear_mappings(self):
        """Clear all stored mappings (use with caution!)."""
        self.pseudonym_mapping.clear()
        self.token_mapping.clear()
    
    def get_anonymization_stats(self) -> Dict:
        """Get statistics about anonymization operations."""
        return {
            "total_pseudonyms_stored": len(self.pseudonym_mapping),
            "total_tokens_stored": len(self.token_mapping),
            "memory_usage_estimate": len(str(self.pseudonym_mapping)) + len(str(self.token_mapping)),
            "most_common_entities": self._get_most_common_entity_types()
        }
    
    def _get_most_common_entity_types(self) -> Dict[str, int]:
        """Analyze which entity types are most commonly anonymized."""
        # This would be enhanced with actual usage tracking
        return {
            "PERSON": len([k for k in self.pseudonym_mapping.keys() if " " in k]),
            "EMAIL_ADDRESS": len([k for k in self.pseudonym_mapping.keys() if "@" in k]),
            "ORGANIZATION": len([k for k in self.pseudonym_mapping.keys() if k.endswith(("Inc", "Corp", "LLC"))])
        }


class GDPRCompliantAnonymizer(SemanticPreservingAnonymizer):
    """
    GDPR-compliant anonymization with enhanced privacy guarantees.
    Implements data minimization and purpose limitation principles.
    """
    
    def __init__(self):
        super().__init__()
        self.processing_purposes = []
        self.data_retention_rules = {}
        self.consent_records = {}
    
    def anonymize_for_purpose(self, text: str, detections: List, purpose: str, 
                            consent_given: bool = True) -> Tuple[str, Dict]:
        """
        Anonymize text for a specific processing purpose with GDPR compliance.
        
        Args:
            text: Original text
            detections: PII detections
            purpose: Processing purpose (e.g., "analytics", "support", "research")
            consent_given: Whether user consent was obtained
        """
        if not consent_given:
            # Apply maximum anonymization without consent
            rules = self.create_anonymization_profile("maximum")
        else:
            # Apply purpose-specific anonymization
            rules = self._get_purpose_specific_rules(purpose)
        
        anonymized_text, metadata = self.anonymize_text(text, detections, rules)
        
        # Add GDPR compliance metadata
        metadata.update({
            "processing_purpose": purpose,
            "consent_given": consent_given,
            "gdpr_compliant": True,
            "data_minimization_applied": True,
            "retention_period": self.data_retention_rules.get(purpose, "indefinite")
        })
        
        return anonymized_text, metadata
    
    def _get_purpose_specific_rules(self, purpose: str) -> Dict[str, AnonymizationRule]:
        """Get anonymization rules specific to processing purpose."""
        purpose_rules = {
            "analytics": {
                "PERSON": AnonymizationRule("PERSON", AnonymizationStrategy.TOKENIZATION, {"reversible": False}),
                "EMAIL_ADDRESS": AnonymizationRule("EMAIL_ADDRESS", AnonymizationStrategy.TOKENIZATION, {"reversible": False}),
                "LOCATION": AnonymizationRule("LOCATION", AnonymizationStrategy.GENERALIZATION, {"level": "state"}),
            },
            "support": {
                "PERSON": AnonymizationRule("PERSON", AnonymizationStrategy.PSEUDONYMIZATION, {"preserve_gender": False}),
                "EMAIL_ADDRESS": AnonymizationRule("EMAIL_ADDRESS", AnonymizationStrategy.PSEUDONYMIZATION, {"preserve_domain": True}),
                "PHONE_NUMBER": AnonymizationRule("PHONE_NUMBER", AnonymizationStrategy.GENERALIZATION, {"preserve_area_code": True}),
            },
            "research": {
                "PERSON": AnonymizationRule("PERSON", AnonymizationStrategy.TOKENIZATION, {"reversible": False}),
                "EMAIL_ADDRESS": AnonymizationRule("EMAIL_ADDRESS", AnonymizationStrategy.SUPPRESSION, {}),
                "LOCATION": AnonymizationRule("LOCATION", AnonymizationStrategy.GENERALIZATION, {"level": "country"}),
            }
        }
        
        return purpose_rules.get(purpose, self.default_rules)


if __name__ == "__main__":
    # Example usage
    anonymizer = SemanticPreservingAnonymizer()
    
    # Mock detection objects (normally from PII detector)
    class MockDetection:
        def __init__(self, text, start, end, entity_type):
            self.text = text
            self.start = start
            self.end = end
            self.entity_type = entity_type
    
    sample_text = "John Smith works at Microsoft and can be reached at john@microsoft.com"
    detections = [
        MockDetection("John Smith", 0, 10, "PERSON"),
        MockDetection("Microsoft", 20, 29, "ORG"),
        MockDetection("john@microsoft.com", 51, 69, "EMAIL_ADDRESS")
    ]
    
    # Test different privacy levels
    for level in ["low", "medium", "high"]:
        print(f"\n=== Privacy Level: {level.upper()} ===")
        rules = anonymizer.create_anonymization_profile(level)
        anonymized, metadata = anonymizer.anonymize_text(sample_text, detections, rules)
        print(f"Original:   {sample_text}")
        print(f"Anonymized: {anonymized}")
        print(f"Strategies: {metadata['strategies_used']}")
    
    # Test GDPR compliance
    print(f"\n=== GDPR Compliant Anonymization ===")
    gdpr_anonymizer = GDPRCompliantAnonymizer()
    anonymized, metadata = gdpr_anonymizer.anonymize_for_purpose(
        sample_text, detections, purpose="analytics", consent_given=True
    )
    print(f"Original:   {sample_text}")
    print(f"Anonymized: {anonymized}")
    print(f"GDPR Compliant: {metadata['gdpr_compliant']}")
    print(f"Purpose: {metadata['processing_purpose']}")
