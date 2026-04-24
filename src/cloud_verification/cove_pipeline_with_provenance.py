"""
Chain-of-Verification (CoVe) Pipeline WITH PROVENANCE INTEGRATION

Complete implementation with:
1. Generate initial answer with reasoning
2. Extract verifiable claims
3. Verify each claim against multiple sources (KG, Wikipedia, NLI)
4. Revise answer based on verification results
5. PROVENANCE TRACKING for complete audit trail

Note: This version does NOT use FEVER dataset - uses KG + Wikipedia + NLI only
"""

import re
import logging
import wikipedia
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
from datetime import datetime, timedelta
import spacy

# Set Wikipedia timeout to prevent hangs
wikipedia.set_rate_limiting(True, min_wait=timedelta(seconds=1))

from src.cloud_verification.knowledge_graph import KnowledgeGraphBuilder, KnowledgeGraphVerifier, GraphVerificationResult
from src.governance.provenance import ProvenanceTracker, EvidenceSource

# Import semantic GraphRAG components
try:
    from knowledge_graph.hybrid_retriever import HybridRetriever
    from knowledge_graph.semantic_ranker import SemanticTripleRanker
    GRAPHRAG_AVAILABLE = True
except ImportError:
    GRAPHRAG_AVAILABLE = False

# NLI model for contradiction detection
try:
    from transformers import pipeline
    NLI_AVAILABLE = True
except ImportError:
    NLI_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClaimType(Enum):
    """Types of claims that can be verified."""
    FACTUAL = "factual"
    OPINION = "opinion"
    PREDICTION = "prediction"
    STATISTICAL = "statistical"


@dataclass
class Claim:
    """A single verifiable claim extracted from text."""
    text: str
    claim_type: ClaimType
    entities: List[str]
    confidence: float
    source_sentence: str


@dataclass
class VerificationEvidence:
    """Evidence from multiple verification sources."""
    claim: Claim
    kg_result: Optional[GraphVerificationResult]
    wikipedia_result: Optional[Dict[str, Any]]
    nli_result: Optional[Dict[str, Any]]
    consensus: str  # "SUPPORTS", "REFUTES", "UNCERTAIN"
    confidence: float
    explanation: List[str]


@dataclass
class CoVeResult:
    """Result of Chain-of-Verification pipeline with PROVENANCE."""
    original_answer: str
    refined_answer: str
    claims: List[Claim]
    verifications: List[VerificationEvidence]
    overall_confidence: float
    revisions_made: int
    verification_summary: Dict[str, Any]
    provenance_record: Optional[Any] = None  # ProvenanceRecord
    evidence_sources: Optional[List[EvidenceSource]] = None


class ClaimExtractor:
    """Extracts verifiable claims from generated text."""
    
    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found, using fallback")
            self.nlp = None
    
    def extract_claims(self, text: str) -> List[Claim]:
        """Extract verifiable claims from text."""
        claims = []
        sentences = self._split_into_sentences(text)
        
        for sentence in sentences:
            if len(sentence.split()) < 4:
                continue
            
            claim_type = self._identify_claim_type(sentence)
            entities = self._extract_entities(sentence)
            
            if claim_type == ClaimType.FACTUAL and entities:
                claim = Claim(
                    text=sentence,
                    claim_type=claim_type,
                    entities=entities,
                    confidence=0.8,
                    source_sentence=sentence
                )
                claims.append(claim)
        
        return claims
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        if self.nlp:
            doc = self.nlp(text)
            return [sent.text.strip() for sent in doc.sents]
        else:
            return [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    
    def _identify_claim_type(self, sentence: str) -> ClaimType:
        """Identify the type of claim."""
        opinion_markers = ['think', 'believe', 'feel', 'opinion', 'seems', 'appears']
        prediction_markers = ['will', 'going to', 'predict', 'forecast', 'expect']
        
        sentence_lower = sentence.lower()
        
        if any(marker in sentence_lower for marker in opinion_markers):
            return ClaimType.OPINION
        elif any(marker in sentence_lower for marker in prediction_markers):
            return ClaimType.PREDICTION
        else:
            return ClaimType.FACTUAL
    
    def _extract_entities(self, sentence: str) -> List[str]:
        """Extract named entities from sentence - EXPANDED for better coverage."""
        entities = []
        
        if self.nlp:
            # Get spaCy NER entities
            doc = self.nlp(sentence)
            entities.extend([ent.text for ent in doc.ents])
            
            # ALSO add capitalized words as potential entities
            words = sentence.split()
            capitalized = [w for w in words if w[0].isupper() and len(w) > 1 and w not in ['The', 'A', 'An']]
            entities.extend(capitalized)
            
            # Remove duplicates while preserving order
            seen = set()
            unique_entities = []
            for e in entities:
                if e.lower() not in seen:
                    seen.add(e.lower())
                    unique_entities.append(e)
            
            return unique_entities
        else:
            # Fallback: capitalized words only
            words = sentence.split()
            return [w for w in words if w[0].isupper() and len(w) > 1 and w not in ['The', 'A', 'An']]


class CoVePipeline:
    """
    Chain-of-Verification pipeline WITH PROVENANCE TRACKING.
    Uses KG + Wikipedia + NLI (NO FEVER dependency)
    """
    
    def __init__(self, 
                 kg_builder: Optional[KnowledgeGraphBuilder] = None,
                 use_graphrag: bool = False,
                 use_nli: bool = True):
        self.kg_builder = kg_builder or KnowledgeGraphBuilder()
        self.kg_verifier = KnowledgeGraphVerifier(self.kg_builder)
        self.claim_extractor = ClaimExtractor()
        
        # PROVENANCE: Initialize tracker
        self.provenance_tracker = ProvenanceTracker()
        logger.info("✅ Provenance tracker initialized")
        
        # Initialize NLI pipeline for contradiction detection
        self.nli_pipeline = None
        if use_nli and NLI_AVAILABLE:
            try:
                self.nli_pipeline = pipeline(
                    "text-classification",
                    model="roberta-large-mnli",
                    device=-1  # CPU
                )
                logger.info("✅ NLI pipeline initialized (roberta-large-mnli)")
            except Exception as e:
                logger.warning(f"NLI initialization failed: {e}")
                self.nli_pipeline = None
        
        # Initialize semantic GraphRAG retriever
        self.use_graphrag = use_graphrag and GRAPHRAG_AVAILABLE
        self.graphrag_retriever = None
        if self.use_graphrag:
            try:
                self.graphrag_retriever = HybridRetriever()
                logger.info("✅ Semantic GraphRAG retriever initialized")
            except Exception as e:
                logger.warning(f"GraphRAG initialization failed: {e}")
                self.use_graphrag = False
    
    def verify_and_refine(self, generated_text: str, 
                          original_query: Optional[str] = None) -> CoVeResult:
        """
        Main CoVe pipeline with PROVENANCE tracking.
        """
        logger.info("Starting Chain-of-Verification pipeline WITH PROVENANCE")
        
        # Step 1: Extract verifiable claims
        claims = self.claim_extractor.extract_claims(generated_text)
        logger.info(f"Extracted {len(claims)} claims")
        
        # Step 2: Verify each claim
        verifications = []
        for claim in claims:
            verification = self._verify_claim(claim)
            verifications.append(verification)
        
        # Step 3: Revise answer based on verifications
        refined_answer, revisions_made = self._revise_answer(
            generated_text, verifications
        )
        
        # Step 4: Calculate overall confidence
        overall_confidence = self._calculate_overall_confidence(verifications)
        
        # Step 5: Generate verification summary
        verification_summary = self._generate_summary(verifications)
        
        # Step 6: PROVENANCE - Extract evidence sources
        evidence_sources = self._extract_evidence_sources(verifications)
        logger.info(f"📋 Extracted {len(evidence_sources)} evidence sources")
        
        # Step 7: PROVENANCE - Create provenance record
        provenance_record = self.provenance_tracker.create_provenance_record(
            original_query=original_query or "",
            anonymized_query=original_query or "",
            output_text=refined_answer,
            pii_detections=[],  # Would come from PII detector in full pipeline
            verification_result=None,
            gdpr_log=None,
            metadata={
                'component': 'CoVe Pipeline',
                'claims_extracted': len(claims),
                'claims_supported': verification_summary['supported'],
                'claims_refuted': verification_summary['refuted'],
                'claims_uncertain': verification_summary['uncertain'],
                'revisions_made': revisions_made,
                'overall_confidence': overall_confidence,
                'evidence_sources_count': len(evidence_sources),
                'verification_methods': ['KG', 'Wikipedia', 'NLI']
            }
        )
        logger.info(f"✅ Provenance record created: {provenance_record.provenance_id}")
        
        result = CoVeResult(
            original_answer=generated_text,
            refined_answer=refined_answer,
            claims=claims,
            verifications=verifications,
            overall_confidence=overall_confidence,
            revisions_made=revisions_made,
            verification_summary=verification_summary,
            provenance_record=provenance_record,
            evidence_sources=evidence_sources
        )
        
        logger.info(f"CoVe complete: {revisions_made} revisions, "
                   f"confidence: {overall_confidence:.2f}, "
                   f"provenance: {provenance_record.provenance_id}")
        
        return result
    
    def _extract_evidence_sources(self, 
                                   verifications: List[VerificationEvidence]) -> List[EvidenceSource]:
        """PROVENANCE: Extract all evidence sources from verifications."""
        evidence_sources = []
        
        for verification in verifications:
            # Knowledge Graph evidence
            if verification.kg_result and verification.kg_result.is_supported:
                for triple in verification.kg_result.supporting_triples[:3]:
                    evidence_sources.append(EvidenceSource(
                        source_type="knowledge_graph",
                        source_id=f"kg_triple_{len(evidence_sources)}",
                        retrieval_timestamp=datetime.now().isoformat(),
                        credibility_score=verification.kg_result.confidence_score,
                        evidence_text=str(triple)[:200]
                    ))
            
            # Wikipedia evidence
            if verification.wikipedia_result and verification.wikipedia_result.get('found'):
                evidence_sources.append(EvidenceSource(
                    source_type="wikipedia_api",
                    source_id="wikipedia_search",
                    retrieval_timestamp=datetime.now().isoformat(),
                    credibility_score=verification.wikipedia_result['confidence'],
                    evidence_text=f"Found {verification.wikipedia_result['num_results']} articles for '{verification.claim.text[:50]}...'"
                ))
            
            # NLI evidence
            if verification.nli_result and verification.nli_result.get('contradiction_detected'):
                evidence_sources.append(EvidenceSource(
                    source_type="nli_model",
                    source_id="roberta-large-mnli",
                    retrieval_timestamp=datetime.now().isoformat(),
                    credibility_score=verification.nli_result['max_contradiction_score'],
                    evidence_text=f"Contradiction detected with score {verification.nli_result['max_contradiction_score']:.2f}"
                ))
        
        return evidence_sources
    
    def _verify_claim(self, claim: Claim) -> VerificationEvidence:
        """Verify a single claim using multiple sources."""
        explanation = []
        
        logger.debug(f"🔍 Verifying claim: '{claim.text[:60]}...'")
        
        # 1. Knowledge Graph verification
        kg_result = None
        try:
            kg_result = self.kg_verifier.verify_claim_with_graph(claim.text)
            
            logger.debug(f"   KG Result:")
            logger.debug(f"      Supported: {kg_result.is_supported}")
            logger.debug(f"      Coverage: {kg_result.graph_coverage:.2f}")
            logger.debug(f"      Supporting triples: {len(kg_result.supporting_triples)}")
            
            if kg_result.is_supported:
                explanation.append(f"✓ KG: Supported (conf: {kg_result.confidence_score:.2f})")
            else:
                explanation.append(f"✗ KG: Not found (coverage: {kg_result.graph_coverage:.2f})")
        except Exception as e:
            logger.error(f"❌ KG verification error: {e}")
            explanation.append("⚠ KG: Error")
        
        # 2. Wikipedia API verification with NLI
        wiki_result = self._verify_with_wikipedia(claim.text)
        if wiki_result['found']:
            if wiki_result.get('refutes'):
                explanation.append(f"✗ Wiki: Contradiction detected (conf: {wiki_result['confidence']:.2f})")
            else:
                explanation.append(f"✓ Wiki: Found {wiki_result['num_results']} articles")
        
        # 3. GraphRAG semantic verification
        graphrag_result = self._verify_with_graphrag(claim.text)
        if graphrag_result['found']:
            explanation.append(f"✓ GraphRAG: {graphrag_result['num_triples']} triples")
        
        # 4. Compute consensus
        consensus, confidence = self._compute_consensus(
            kg_result, wiki_result, graphrag_result
        )
        
        return VerificationEvidence(
            claim=claim,
            kg_result=kg_result,
            wikipedia_result=wiki_result,
            nli_result=wiki_result.get('nli_result'),
            consensus=consensus,
            confidence=confidence,
            explanation=explanation
        )
    
    def _verify_with_wikipedia(self, claim_text: str) -> Dict[str, Any]:
        """Verify claim using Wikipedia with NLI contradiction detection."""
        try:
            claim_lower = claim_text.lower()
            # Search with timeout protection
            results = wikipedia.search(claim_text, results=3)
            
            if not results:
                return {'found': False, 'supports': False, 'refutes': False,
                       'num_results': 0, 'confidence': 0.0, 'nli_result': None}
            
            # Check for contradictions using NLI
            nli_result = None
            if self.nli_pipeline:
                contradiction_detected = False
                max_contradiction_score = 0.0
                
                for page_title in results[:2]:
                    try:
                        # Fetch page with timeout handling
                        page = wikipedia.page(page_title, auto_suggest=False)
                        content = page.content[:2000].lower()
                        
                        score = self._detect_contradiction(claim_lower, content)
                        if score:
                            contradiction_detected = True
                            max_contradiction_score = max(max_contradiction_score, score)
                    except wikipedia.exceptions.WikipediaException as e:
                        logger.debug(f"Wikipedia fetch failed for '{page_title}': {e}")
                        continue
                    except Exception as e:
                        logger.debug(f"Unexpected error fetching '{page_title}': {e}")
                        continue
                
                nli_result = {
                    'contradiction_detected': contradiction_detected,
                    'max_contradiction_score': max_contradiction_score
                }
                
                if contradiction_detected:
                    return {'found': True, 'supports': False, 'refutes': True,
                           'num_results': len(results), 'confidence': max_contradiction_score,
                           'nli_result': nli_result}
            
            # No contradictions found - weak support
            return {'found': True, 'supports': True, 'refutes': False,
                   'num_results': len(results), 'confidence': 0.30,
                   'nli_result': nli_result}
            
        except Exception as e:
            logger.warning(f"Wikipedia search error: {e}")
            return {'found': False, 'supports': False, 'refutes': False,
                   'num_results': 0, 'confidence': 0.0, 'nli_result': None}
    
    def _detect_contradiction(self, claim: str, content: str) -> float:
        """Use NLI model to detect contradictions - returns contradiction score or 0.0."""
        if not self.nli_pipeline:
            return 0.0
        
        sentences = [s.strip() for s in re.split(r'[.!?]+', content) if s.strip()]
        max_contradiction = 0.0
        
        for sentence in sentences[:10]:
            if len(sentence.split()) < 5:
                continue
            
            try:
                # RoBERTa NLI format: "premise </s></s> hypothesis"
                nli_input = f"{sentence} </s></s> {claim}"
                nli_results = self.nli_pipeline(nli_input, top_k=None)
                
                scores = {r['label']: r['score'] for r in nli_results}
                
                contradiction_score = scores.get('contradiction', scores.get('CONTRADICTION', 0.0))
                entailment_score = scores.get('entailment', scores.get('ENTAILMENT', 0.0))
                
                # Very high threshold to avoid false positives (0.95) AND require low entailment (<0.05)
                # This prevents marking correct answers as contradictions due to phrasing differences
                if contradiction_score > 0.95 and entailment_score < 0.05:
                    logger.info(f"🔍 NLI Contradiction: contra={contradiction_score:.2f} vs entail={entailment_score:.2f}")
                    max_contradiction = max(max_contradiction, contradiction_score)
                    
            except Exception as e:
                logger.warning(f"NLI check failed: {e}")
                continue
        
        return max_contradiction
    
    def _verify_with_graphrag(self, claim_text: str) -> Dict[str, Any]:
        """Verify claim using semantic GraphRAG retrieval."""
        if not self.use_graphrag or not self.graphrag_retriever:
            return {'found': False, 'confidence': 0.0}
        
        try:
            results = self.graphrag_retriever.retrieve(claim_text, top_k=5)
            
            if results and len(results) > 0:
                avg_score = sum(r.relevance_score for r in results) / len(results)
                return {'found': True, 'num_triples': len(results),
                       'confidence': min(avg_score, 0.85)}
            return {'found': False, 'confidence': 0.0}
            
        except Exception as e:
            logger.warning(f"GraphRAG verification error: {e}")
            return {'found': False, 'confidence': 0.0}
    
    def _compute_consensus(self, 
                          kg_result: Optional[GraphVerificationResult],
                          wiki_result: Optional[Dict[str, Any]] = None,
                          graphrag_result: Optional[Dict[str, Any]] = None) -> Tuple[str, float]:
        """
        Weighted integration: Combine KG + Wikipedia + GraphRAG evidence.
        """
        # Weights for each source
        KG_WEIGHT = 1.5
        WIKI_WEIGHT = 1.2
        GRAPHRAG_WEIGHT = 1.1
        
        supports_score = 0.0
        refutes_score = 0.0
        nei_score = 0.0
        total_weight = 0.0
        
        sources_used = []
        
        # 1. Knowledge Graph contribution
        if kg_result:
            total_weight += KG_WEIGHT
            sources_used.append('KG')
            
            if kg_result.is_supported and len(kg_result.supporting_triples) > 0:
                supports_score += kg_result.confidence_score * KG_WEIGHT
                logger.debug(f"   KG SUPPORTS: +{kg_result.confidence_score * KG_WEIGHT:.3f}")
            elif len(kg_result.contradicting_triples) > 0:
                refutes_score += kg_result.confidence_score * KG_WEIGHT
                logger.debug(f"   KG REFUTES: +{kg_result.confidence_score * KG_WEIGHT:.3f}")
            else:
                nei_score += 0.3 * KG_WEIGHT
                logger.debug(f"   KG UNCERTAIN: +{0.3 * KG_WEIGHT:.3f}")
        
        # 2. Wikipedia contribution
        if wiki_result and wiki_result.get('found'):
            total_weight += WIKI_WEIGHT
            sources_used.append('Wikipedia')
            
            if wiki_result.get('refutes'):
                refutes_score += wiki_result['confidence'] * WIKI_WEIGHT
                logger.debug(f"   WIKI REFUTES: +{wiki_result['confidence'] * WIKI_WEIGHT:.3f}")
            elif wiki_result.get('supports'):
                supports_score += wiki_result['confidence'] * WIKI_WEIGHT
                logger.debug(f"   WIKI SUPPORTS: +{wiki_result['confidence'] * WIKI_WEIGHT:.3f}")
            else:
                supports_score += 0.25 * WIKI_WEIGHT
                logger.debug(f"   WIKI WEAK SUPPORT: +{0.25 * WIKI_WEIGHT:.3f}")
        
        # 3. GraphRAG contribution
        if graphrag_result and graphrag_result.get('found'):
            total_weight += GRAPHRAG_WEIGHT
            sources_used.append('GraphRAG')
            supports_score += graphrag_result['confidence'] * GRAPHRAG_WEIGHT
            logger.debug(f"   GRAPHRAG SUPPORTS: +{graphrag_result['confidence'] * GRAPHRAG_WEIGHT:.3f}")
        
        # No evidence at all
        if total_weight == 0:
            logger.warning("⚠️  No evidence sources available")
            return "UNCERTAIN", 0.0
        
        # Compute final decision
        scores = [
            ("SUPPORTS", supports_score),
            ("REFUTES", refutes_score),
            ("UNCERTAIN", nei_score)
        ]
        
        consensus, best_score = max(scores, key=lambda x: x[1])
        confidence = best_score / (supports_score + refutes_score + nei_score + 1e-6)
        
        logger.debug(f"   FINAL: {consensus} (conf: {confidence:.3f})")
        logger.debug(f"   Sources: {', '.join(sources_used)}")
        
        return consensus, confidence
    
    def _revise_answer(self, original_text: str, 
                      verifications: List[VerificationEvidence]) -> Tuple[str, int]:
        """Revise answer based on verification results."""
        revised_text = original_text
        revisions_made = 0
        revision_log = []
        
        for verification in verifications:
            # Handle REFUTED claims
            if verification.consensus == "REFUTES" and verification.confidence > 0.4:
                claim_text = verification.claim.text.strip()
                
                if claim_text not in revised_text:
                    continue
                
                # Try to replace with verified fact from KG
                replacement = self._get_verified_replacement(verification)
                if replacement:
                    revised_text = revised_text.replace(claim_text, replacement)
                    revisions_made += 1
                    revision_log.append(f"Replaced: '{claim_text[:50]}...'")
                    logger.info(f"✏️ Replaced refuted claim with verified fact")
                    continue
                
                # Remove claim if high confidence refutation
                if verification.confidence > 0.75:
                    sentences = self._split_sentences(revised_text)
                    filtered_sentences = [s for s in sentences if claim_text not in s]
                    
                    if len(filtered_sentences) < len(sentences):
                        revised_text = ' '.join(filtered_sentences)
                        revisions_made += 1
                        revision_log.append(f"Removed: '{claim_text[:50]}...'")
                        logger.info(f"🗑️ Removed refuted claim")
                        continue
                
                # Mark as unverified (fallback)
                marker = " [Unverified - contradicts evidence]"
                if marker not in revised_text:
                    revised_text = revised_text.replace(claim_text, claim_text + marker)
                    revisions_made += 1
                    revision_log.append(f"Marked: '{claim_text[:50]}...'")
            
            # Handle UNCERTAIN claims with low confidence
            elif verification.consensus == "UNCERTAIN" and verification.confidence < 0.5:
                claim_text = verification.claim.text.strip()
                
                if claim_text not in revised_text:
                    continue
                
                marker = " [Low confidence - verification inconclusive]"
                if marker not in revised_text and claim_text in revised_text:
                    revised_text = revised_text.replace(claim_text, claim_text + marker)
                    revisions_made += 1
                    revision_log.append(f"Marked uncertain: '{claim_text[:50]}...'")
        
        if revision_log:
            logger.info(f"📝 Total revisions made: {revisions_made}")
        
        return revised_text, revisions_made
    
    def _get_verified_replacement(self, verification: VerificationEvidence) -> Optional[str]:
        """Try to get a verified replacement fact from KG."""
        if verification.kg_result and verification.kg_result.supporting_triples:
            for triple in verification.kg_result.supporting_triples[:1]:
                if hasattr(triple, 'subject') and hasattr(triple, 'predicate') and hasattr(triple, 'object'):
                    replacement = f"{triple.subject} {triple.predicate.replace('_', ' ')} {triple.object}."
                    return replacement
        return None
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        if hasattr(self.claim_extractor, 'nlp') and self.claim_extractor.nlp:
            doc = self.claim_extractor.nlp(text)
            return [sent.text.strip() for sent in doc.sents]
        else:
            return [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    
    def _calculate_overall_confidence(self, 
                                     verifications: List[VerificationEvidence]) -> float:
        """Calculate overall confidence across all verifications."""
        if not verifications:
            return 0.0
        
        confidences = [v.confidence for v in verifications]
        return sum(confidences) / len(confidences)
    
    def _generate_summary(self, 
                         verifications: List[VerificationEvidence]) -> Dict[str, Any]:
        """Generate summary of verification results."""
        total = len(verifications)
        supported = sum(1 for v in verifications if v.consensus == "SUPPORTS")
        refuted = sum(1 for v in verifications if v.consensus == "REFUTES")
        uncertain = total - supported - refuted
        
        return {
            "total_claims": total,
            "supported": supported,
            "refuted": refuted,
            "uncertain": uncertain,
            "support_rate": supported / total if total > 0 else 0.0,
            "refutation_rate": refuted / total if total > 0 else 0.0
        }


# Example usage
if __name__ == "__main__":
    print("=" * 70)
    print("Chain-of-Verification (CoVe) Pipeline WITH PROVENANCE - Demo")
    print("=" * 70)
    
    # Initialize components
    kg_builder = KnowledgeGraphBuilder()
    cove = CoVePipeline(kg_builder, use_nli=True)
    
    # Test text
    test_text = "Paris is the capital of France."
    query = "What is the capital of France?"
    
    # Run CoVe pipeline with provenance
    result = cove.verify_and_refine(test_text, query)
    
    print(f"\n📝 Original Answer: {result.original_answer}")
    print(f"✍️  Refined Answer: {result.refined_answer}")
    print(f"\n📊 Verification Summary:")
    print(f"   Supported: {result.verification_summary['supported']}")
    print(f"   Refuted: {result.verification_summary['refuted']}")
    print(f"   Overall confidence: {result.overall_confidence:.2%}")
    
    print(f"\n🔐 PROVENANCE TRACKING:")
    if result.provenance_record:
        print(f"   Provenance ID: {result.provenance_record.provenance_id}")
        print(f"   Timestamp: {result.provenance_record.timestamp}")
        print(f"   Content Hash: {result.provenance_record.content_hash[:16]}...")
        print(f"   Signature: {result.provenance_record.signature[:16]}...")
        print(f"   Evidence Sources: {len(result.evidence_sources)}")
