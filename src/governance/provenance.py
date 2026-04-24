"""
Provenance and Traceability Mechanism

This module implements cryptographic provenance tracking for LLM outputs,
ensuring verifiability, auditability, and compliance with GDPR principles.
Each output is signed and tagged with source evidence and sensitivity information.
"""

import hashlib
import json
import uuid
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SensitivityLevel(Enum):
    """Sensitivity classification for content."""
    PUBLIC = "PUBLIC"
    INTERNAL = "INTERNAL"
    CONFIDENTIAL = "CONFIDENTIAL"
    RESTRICTED = "RESTRICTED"
    PII_PRESENT = "PII_PRESENT"


class DataCategory(Enum):
    """GDPR Article 9 special categories + general."""
    GENERAL = "GENERAL"
    PII = "PII"  # Personal Identifiable Information
    HEALTH = "HEALTH"  # Medical/health data
    BIOMETRIC = "BIOMETRIC"  # Biometric data
    FINANCIAL = "FINANCIAL"  # Financial information
    LOCATION = "LOCATION"  # Location data
    POLITICAL = "POLITICAL"  # Political opinions
    RACIAL = "RACIAL"  # Racial/ethnic origin
    RELIGIOUS = "RELIGIOUS"  # Religious beliefs
    GENETIC = "GENETIC"  # Genetic data


@dataclass
class EvidenceSource:
    """Source of evidence for verification."""
    source_type: str  # 'fever_dataset', 'wikipedia', 'knowledge_graph'
    source_id: str
    retrieval_timestamp: str
    credibility_score: float
    evidence_text: str


@dataclass
class ProvenanceRecord:
    """Complete provenance record for an LLM output."""
    # Core identifiers
    provenance_id: str
    timestamp: str
    session_id: str
    
    # Content tracking
    original_query: str  # Kept on-device
    anonymized_query: str  # What was sent to cloud
    output_text: str
    
    # Cryptographic verification
    content_hash: str  # SHA-256 of output
    signature: str  # Digital signature
    
    # Sensitivity & Privacy
    sensitivity_level: SensitivityLevel
    data_categories: List[DataCategory]
    pii_detected: List[str]  # Types of PII found
    anonymization_applied: bool
    
    # Verification & Trust
    verification_status: str  # 'VERIFIED', 'UNVERIFIED', 'DISPUTED'
    confidence_score: float
    evidence_sources: List[EvidenceSource]
    fact_check_result: str  # 'SUPPORTS', 'REFUTES', 'NOT_ENOUGH_INFO'
    
    # Compliance
    gdpr_compliant: bool
    consent_id: Optional[str]
    processing_purpose: str
    legal_basis: str
    retention_period_days: int
    
    # Traceability
    processing_chain: List[str]  # Step-by-step processing log
    model_versions: Dict[str, str]  # Models used
    
    # Metadata
    metadata: Dict[str, Any]


class ProvenanceTracker:
    """
    Tracks provenance and generates verifiable records for LLM outputs.
    Implements cryptographic signing and comprehensive traceability.
    """
    
    def __init__(self, session_id: Optional[str] = None):
        self.session_id = session_id or f"session_{uuid.uuid4().hex[:12]}"
        self.provenance_history = []
        
        # Sensitivity keywords for auto-tagging
        self.sensitivity_keywords = {
            DataCategory.HEALTH: ['medical', 'health', 'diagnosis', 'treatment', 'patient', 'doctor', 'hospital'],
            DataCategory.FINANCIAL: ['bank', 'account', 'credit', 'loan', 'payment', 'transaction', 'balance'],
            DataCategory.LOCATION: ['address', 'location', 'gps', 'coordinates', 'street', 'city'],
            DataCategory.POLITICAL: ['politics', 'party', 'election', 'vote', 'government'],
            DataCategory.RELIGIOUS: ['religion', 'church', 'temple', 'mosque', 'faith', 'belief']
        }
    
    def create_provenance_record(
        self,
        original_query: str,
        anonymized_query: str,
        output_text: str,
        pii_detections: List[Any],
        verification_result: Optional[Any] = None,
        gdpr_log: Optional[Dict] = None,
        metadata: Optional[Dict] = None
    ) -> ProvenanceRecord:
        """
        Create a complete provenance record for an output.
        
        Args:
            original_query: Original user input (kept on-device)
            anonymized_query: Anonymized version sent to cloud
            output_text: Generated/processed output
            pii_detections: List of detected PII
            verification_result: FEVER verification result
            gdpr_log: GDPR compliance log
            metadata: Additional metadata
            
        Returns:
            ProvenanceRecord with complete tracking
        """
        # Generate unique ID
        provenance_id = f"prov_{uuid.uuid4().hex[:16]}"
        timestamp = datetime.now().isoformat()
        
        # Generate content hash and signature
        content_hash = self._generate_content_hash(output_text)
        signature = self._generate_signature(output_text, timestamp, provenance_id)
        
        # Determine sensitivity level and data categories
        sensitivity_level = self._classify_sensitivity(pii_detections, original_query)
        data_categories = self._classify_data_categories(original_query, pii_detections)
        
        # Extract PII types
        pii_types = list(set([d.entity_type for d in pii_detections])) if pii_detections else []
        
        # Extract evidence sources
        evidence_sources = []
        if verification_result:
            evidence_sources = self._extract_evidence_sources(verification_result)
        
        # Build processing chain
        processing_chain = self._build_processing_chain(
            has_pii=len(pii_detections) > 0,
            anonymized=len(pii_detections) > 0,
            verified=verification_result is not None
        )
        
        # Verification status
        verification_status = "VERIFIED" if verification_result else "UNVERIFIED"
        confidence = verification_result.confidence if verification_result else 0.0
        fact_check = verification_result.label.value if verification_result else "NOT_CHECKED"
        
        # Model versions (simplified)
        model_versions = {
            "pii_detector": "spacy_trf+presidio+bert",
            "anonymizer": "gdpr_v1.0",
            "verifier": "roberta-large-fever" if verification_result else "none"
        }
        
        # Create record
        record = ProvenanceRecord(
            provenance_id=provenance_id,
            timestamp=timestamp,
            session_id=self.session_id,
            original_query=original_query,
            anonymized_query=anonymized_query,
            output_text=output_text,
            content_hash=content_hash,
            signature=signature,
            sensitivity_level=sensitivity_level,
            data_categories=data_categories,
            pii_detected=pii_types,
            anonymization_applied=len(pii_detections) > 0,
            verification_status=verification_status,
            confidence_score=confidence,
            evidence_sources=evidence_sources,
            fact_check_result=fact_check,
            gdpr_compliant=gdpr_log.get('consent_id') is not None if gdpr_log else True,
            consent_id=gdpr_log.get('consent_id') if gdpr_log else None,
            processing_purpose=metadata.get('processing_purpose', 'demo') if metadata else 'demo',
            legal_basis="consent",
            retention_period_days=90,
            processing_chain=processing_chain,
            model_versions=model_versions,
            metadata=metadata or {}
        )
        
        # Store in history
        self.provenance_history.append(record)
        
        return record
    
    def _generate_content_hash(self, text: str) -> str:
        """Generate SHA-256 hash of content."""
        return hashlib.sha256(text.encode('utf-8')).hexdigest()
    
    def _generate_signature(self, text: str, timestamp: str, provenance_id: str) -> str:
        """
        Generate cryptographic signature for output.
        In production, this would use proper PKI signing.
        """
        # Combine text, timestamp, and ID for signature
        signature_input = f"{text}|{timestamp}|{provenance_id}"
        signature = hashlib.sha256(signature_input.encode('utf-8')).hexdigest()
        return signature
    
    def _classify_sensitivity(self, pii_detections: List[Any], text: str) -> SensitivityLevel:
        """Classify content sensitivity level."""
        if not pii_detections or len(pii_detections) == 0:
            return SensitivityLevel.PUBLIC
        
        # Count high-risk PII types
        high_risk_types = {'SSN', 'CREDIT_CARD', 'PASSPORT', 'MEDICAL_RECORD'}
        detected_types = set([d.entity_type for d in pii_detections])
        
        if detected_types & high_risk_types:
            return SensitivityLevel.RESTRICTED
        elif len(pii_detections) >= 3:
            return SensitivityLevel.CONFIDENTIAL
        elif len(pii_detections) >= 1:
            return SensitivityLevel.PII_PRESENT
        else:
            return SensitivityLevel.INTERNAL
    
    def _classify_data_categories(self, text: str, pii_detections: List[Any]) -> List[DataCategory]:
        """Classify data into GDPR categories."""
        categories = set()
        
        # Check for PII
        if pii_detections and len(pii_detections) > 0:
            categories.add(DataCategory.PII)
        
        # Check text for special category keywords
        text_lower = text.lower()
        for category, keywords in self.sensitivity_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                categories.add(category)
        
        # Default to general if no special categories
        if not categories:
            categories.add(DataCategory.GENERAL)
        
        return list(categories)
    
    def _extract_evidence_sources(self, verification_result: Any) -> List[EvidenceSource]:
        """Extract evidence sources from verification result."""
        sources = []
        
        if hasattr(verification_result, 'evidence'):
            for evidence in verification_result.evidence[:5]:
                source = EvidenceSource(
                    source_type=evidence.extraction_method,
                    source_id=evidence.source,
                    retrieval_timestamp=evidence.timestamp,
                    credibility_score=evidence.credibility_score,
                    evidence_text=evidence.text[:200]  # Truncate for storage
                )
                sources.append(source)
        
        return sources
    
    def _build_processing_chain(self, has_pii: bool, anonymized: bool, verified: bool) -> List[str]:
        """Build step-by-step processing chain."""
        chain = [
            f"[{datetime.now().isoformat()}] Input received"
        ]
        
        if has_pii:
            chain.append(f"[{datetime.now().isoformat()}] PII detected")
            if anonymized:
                chain.append(f"[{datetime.now().isoformat()}] On-device anonymization applied")
        else:
            chain.append(f"[{datetime.now().isoformat()}] No PII detected")
        
        if verified:
            chain.append(f"[{datetime.now().isoformat()}] Cloud verification completed")
        
        chain.append(f"[{datetime.now().isoformat()}] Output generated with provenance")
        
        return chain
    
    def verify_signature(self, record: ProvenanceRecord) -> bool:
        """Verify the cryptographic signature of a record."""
        # Regenerate signature
        expected_signature = self._generate_signature(
            record.output_text,
            record.timestamp,
            record.provenance_id
        )
        
        return record.signature == expected_signature
    
    def export_record(self, record: ProvenanceRecord, format: str = 'json') -> str:
        """Export provenance record in specified format."""
        if format == 'json':
            # Convert to dictionary
            record_dict = asdict(record)
            # Handle enums
            record_dict['sensitivity_level'] = record.sensitivity_level.value
            record_dict['data_categories'] = [cat.value for cat in record.data_categories]
            # Handle nested dataclasses
            record_dict['evidence_sources'] = [asdict(source) for source in record.evidence_sources]
            
            return json.dumps(record_dict, indent=2)
        
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def get_session_summary(self) -> Dict[str, Any]:
        """Get summary of provenance records for current session."""
        if not self.provenance_history:
            return {
                "total_records": 0,
                "session_id": self.session_id
            }
        
        return {
            "total_records": len(self.provenance_history),
            "session_id": self.session_id,
            "sensitivity_distribution": self._count_by_sensitivity(),
            "verification_stats": self._count_verification_status(),
            "data_categories_seen": self._count_data_categories(),
            "total_pii_detected": sum(len(r.pii_detected) for r in self.provenance_history),
            "average_confidence": sum(r.confidence_score for r in self.provenance_history) / len(self.provenance_history)
        }
    
    def _count_by_sensitivity(self) -> Dict[str, int]:
        """Count records by sensitivity level."""
        counts = {}
        for record in self.provenance_history:
            level = record.sensitivity_level.value
            counts[level] = counts.get(level, 0) + 1
        return counts
    
    def _count_verification_status(self) -> Dict[str, int]:
        """Count records by verification status."""
        counts = {}
        for record in self.provenance_history:
            status = record.verification_status
            counts[status] = counts.get(status, 0) + 1
        return counts
    
    def _count_data_categories(self) -> Dict[str, int]:
        """Count occurrences of each data category."""
        counts = {}
        for record in self.provenance_history:
            for category in record.data_categories:
                cat_name = category.value
                counts[cat_name] = counts.get(cat_name, 0) + 1
        return counts


class TrustScoreCalculator:
    """
    Calculate comprehensive trust scores based on multiple factors.
    """
    
    def __init__(self):
        # Weight factors for trust calculation
        self.weights = {
            'privacy': 0.30,      # Privacy protection strength
            'verification': 0.25,  # Fact-check confidence
            'provenance': 0.15,    # Evidence quality
            'compliance': 0.20,    # GDPR compliance
            'consistency': 0.10    # Knowledge graph consistency
        }
    
    def calculate_trust_score(
        self,
        privacy_score: float,
        verification_confidence: float,
        evidence_quality: float,
        gdpr_compliant: bool,
        kg_consistent: bool
    ) -> Dict[str, Any]:
        """
        Calculate overall trust score from multiple components.
        
        Returns:
            Dictionary with trust score and breakdown
        """
        # Normalize scores to 0-1
        privacy_norm = privacy_score / 100.0
        verification_norm = verification_confidence
        evidence_norm = evidence_quality
        compliance_norm = 1.0 if gdpr_compliant else 0.0
        consistency_norm = 1.0 if kg_consistent else 0.5
        
        # Calculate weighted trust score
        trust_score = (
            self.weights['privacy'] * privacy_norm +
            self.weights['verification'] * verification_norm +
            self.weights['provenance'] * evidence_norm +
            self.weights['compliance'] * compliance_norm +
            self.weights['consistency'] * consistency_norm
        )
        
        # Determine trust level
        if trust_score >= 0.8:
            trust_level = "HIGH"
            recommendation = "Output is highly trustworthy and safe to use"
        elif trust_score >= 0.6:
            trust_level = "MEDIUM"
            recommendation = "Output is generally reliable but verify critical information"
        elif trust_score >= 0.4:
            trust_level = "LOW"
            recommendation = "Exercise caution - output may contain issues"
        else:
            trust_level = "VERY_LOW"
            recommendation = "Do not rely on this output - significant concerns detected"
        
        return {
            'overall_score': trust_score,
            'trust_level': trust_level,
            'recommendation': recommendation,
            'component_scores': {
                'privacy': privacy_norm,
                'verification': verification_norm,
                'evidence_quality': evidence_norm,
                'compliance': compliance_norm,
                'consistency': consistency_norm
            },
            'weights_used': self.weights
        }
    
    def calculate_evidence_quality(self, evidence_sources: List[EvidenceSource]) -> float:
        """Calculate overall quality score for evidence sources."""
        if not evidence_sources:
            return 0.0
        
        # Average credibility weighted by source type priority
        source_priority = {
            'wikipedia_api': 1.0,
            'fever_dataset': 0.9,
            'knowledge_graph': 0.8,
            'provided_context': 0.6
        }
        
        total_weighted = 0.0
        total_weight = 0.0
        
        for source in evidence_sources:
            priority = source_priority.get(source.source_type, 0.5)
            total_weighted += source.credibility_score * priority
            total_weight += priority
        
        return total_weighted / total_weight if total_weight > 0 else 0.0
    
    def should_accept_output(self, trust_score: float, threshold: float = 0.6) -> bool:
        """
        Determine if output should be accepted based on trust score.
        
        Args:
            trust_score: Overall trust score (0-1)
            threshold: Minimum acceptable threshold
            
        Returns:
            True if output meets trust threshold
        """
        return trust_score >= threshold


if __name__ == "__main__":
    # Example usage
    from src.on_device.pii_detector import PIIDetection
    
    # Simulate provenance tracking
    tracker = ProvenanceTracker()
    
    # Create mock detection
    mock_detection = PIIDetection(
        text="John Smith",
        entity_type="PERSON",
        start=0,
        end=10,
        confidence=0.95,
        detection_method="ensemble"
    )
    
    # Create provenance record
    record = tracker.create_provenance_record(
        original_query="My name is John Smith and Paris is in France",
        anonymized_query="My name is Robert Johnson and Paris is in France",
        output_text="Based on the evidence, Paris is indeed in France.",
        pii_detections=[mock_detection],
        verification_result=None,
        gdpr_log={'consent_id': 1, 'processing_id': 1}
    )
    
    print("=== Provenance Record ===")
    print(f"ID: {record.provenance_id}")
    print(f"Timestamp: {record.timestamp}")
    print(f"Sensitivity: {record.sensitivity_level.value}")
    print(f"Data Categories: {[c.value for c in record.data_categories]}")
    print(f"Content Hash: {record.content_hash[:16]}...")
    print(f"Signature: {record.signature[:16]}...")
    print(f"GDPR Compliant: {record.gdpr_compliant}")
    print(f"\nProcessing Chain:")
    for step in record.processing_chain:
        print(f"  {step}")
    
    # Calculate trust score
    trust_calc = TrustScoreCalculator()
    trust_result = trust_calc.calculate_trust_score(
        privacy_score=85.0,
        verification_confidence=0.87,
        evidence_quality=0.8,
        gdpr_compliant=True,
        kg_consistent=True
    )
    
    print(f"\n=== Trust Score ===")
    print(f"Overall Score: {trust_result['overall_score']:.2%}")
    print(f"Trust Level: {trust_result['trust_level']}")
    print(f"Recommendation: {trust_result['recommendation']}")
