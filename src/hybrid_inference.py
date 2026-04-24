"""
Hybrid Inference Module

Routes queries between local and cloud LLM based on PII sensitivity.
Part of Phase 1: Critical Gaps implementation.
"""

from src.on_device.local_llm import LocalLLM
from src.on_device.pii_detector import PIIDetector
from src.security.threat_model import PrivacyRoutingPolicy, PolicyViolation
import logging
from typing import Dict, Literal, Optional
from pathlib import Path
import time

# Initialize logging first (before any other imports that might use it)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# SAP AI Core imports (optional - will gracefully fallback if not available)
try:
    from gen_ai_hub.proxy.langchain.openai import ChatOpenAI
    from gen_ai_hub.proxy.core.proxy_clients import get_proxy_client
    SAP_AI_AVAILABLE = True
except ImportError:
    SAP_AI_AVAILABLE = False
    logger.warning("SAP AI Core not available - cloud processing disabled")


class HybridInference:
    """Hybrid local + cloud inference with PII-based routing."""
    
    def __init__(self, 
                 local_model_path: str,
                 pii_threshold: float = 0.5,
                 n_threads: int = 4):
        """
        Initialize hybrid inference system.
        
        Args:
            local_model_path: Path to local GGUF model
            pii_threshold: PII score threshold for local routing (0-1)
            n_threads: CPU threads for local model
        """
        # Normalize path for Windows/Linux compatibility
        normalized_path = Path(local_model_path)
        
        # Check if model exists
        if not normalized_path.exists():
            logger.warning(f"Local model not found: {local_model_path}")
            logger.warning("Hybrid inference will route all queries to cloud")
            self.local_llm = None
        else:
            logger.info(f"✅ Local model found: {normalized_path}")
            self.local_llm = LocalLLM(str(normalized_path), n_threads=n_threads)
        
        self.pii_detector = PIIDetector()
        self.pii_threshold = pii_threshold
        
        # Initialize privacy routing policy
        self.privacy_policy = PrivacyRoutingPolicy(
            pii_threshold=pii_threshold,
            forbid_raw_pii=True,
            max_cloud_prompt_chars=8000
        )
        
        # Statistics
        self.stats = {
            'total_queries': 0,
            'local_queries': 0,
            'cloud_queries': 0,
            'pii_detected': 0
        }
        
        logger.info(f"✅ Hybrid Inference initialized")
        logger.info(f"   PII threshold: {pii_threshold}")
        logger.info(f"   Local model: {'Available' if self.local_llm else 'Not available'}")
    
    def _calculate_pii_score(self, pii_detections: list) -> float:
        """Calculate privacy score from detections (simple average confidence)."""
        if not pii_detections:
            return 0.0
        return sum(d.confidence for d in pii_detections) / len(pii_detections)
    
    def analyze_pii(self, text: str) -> float:
        """
        Analyze text for PII and return privacy score.
        
        This method is used by graphrag_pipeline to analyze only the original query,
        not the enriched prompt with Wikipedia context.
        
        Args:
            text: Text to analyze
            
        Returns:
            PII privacy score (0.0 = no PII, 1.0 = high PII)
        """
        pii_detections = self.pii_detector.detect_pii(text)
        return self._calculate_pii_score(pii_detections)
    
    def _generate_cloud(self, query: str, pii_detections: list, pii_score: float,
                       max_tokens: int = 256, temperature: float = 0.7, **kwargs) -> Dict:
        """
        Generate response using SAP AI Core (GPT-4o).
        
        SECURITY: Enforces privacy policy before cloud transmission.
        
        Args:
            query: User query
            pii_detections: List of detected PII entities
            pii_score: Calculated PII sensitivity score
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            **kwargs: Additional parameters
            
        Returns:
            Dict with generation results
        """
        start_time = time.time()
        
        # TIER-1 SECURITY CHECK: Enforce privacy policy before cloud call
        try:
            pii_spans = [
                {"start": d.start, "end": d.end, "type": d.entity_type}
                for d in pii_detections
            ]
            
            self.privacy_policy.assert_cloud_safe(
                original_user_text=query,
                cloud_prompt=query,
                pii_score=pii_score,
                detected_pii_spans=pii_spans if pii_spans else None
            )
            logger.info(f"✅ Privacy policy check passed (PII score: {pii_score:.2f})")
            
        except PolicyViolation as e:
            logger.error(f"🚨 POLICY VIOLATION: {e.message}")
            logger.error(f"   Details: {e.details}")
            return {
                'text': f"[BLOCKED] Privacy policy violation: {e.message}",
                'tokens': 0,
                'latency_ms': (time.time() - start_time) * 1000,
                'tokens_per_sec': 0,
                'model': 'policy-blocked',
                'policy_violation': True,
                'violation_details': e.details
            }
        
        if not SAP_AI_AVAILABLE:
            logger.warning("SAP AI Core not available, returning placeholder")
            return {
                'text': "[SAP AI Core not configured - install gen-ai-hub package]",
                'tokens': 0,
                'latency_ms': 0,
                'tokens_per_sec': 0,
                'model': 'sap-ai-core-unavailable'
            }
        
        try:
            # Initialize SAP AI Core proxy client
            proxy_client = get_proxy_client('gen-ai-hub')
            
            # Initialize GPT-4o model
            llm = ChatOpenAI(
                proxy_model_name="gpt-4o",
                proxy_client=proxy_client,
                max_retries=10,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            # Generate response
            logger.info("☁️  Calling SAP AI Core (GPT-4o)...")
            response = llm.invoke(query)
            
            # Extract text
            if hasattr(response, 'content'):
                text = response.content
            else:
                text = str(response)
            
            latency_ms = (time.time() - start_time) * 1000
            tokens = len(text.split())  # Approximate
            tokens_per_sec = tokens / (latency_ms / 1000) if latency_ms > 0 else 0
            
            logger.info(f"✅ Cloud generation complete ({latency_ms:.0f}ms, {tokens} tokens)")
            
            return {
                'text': text,
                'tokens': tokens,
                'latency_ms': latency_ms,
                'tokens_per_sec': tokens_per_sec,
                'model': 'gpt-4o-sap-ai-core'
            }
            
        except Exception as e:
            logger.error(f"Cloud generation failed: {e}")
            return {
                'text': f"[Cloud generation error: {str(e)}]",
                'tokens': 0,
                'latency_ms': (time.time() - start_time) * 1000,
                'tokens_per_sec': 0,
                'model': 'cloud-error'
            }
    
    def route_query(self, query: str) -> Literal["local", "cloud"]:
        """
        Decide where to process query based on PII content.
        
        Args:
            query: User query text
            
        Returns:
            "local" or "cloud"
        """
        # Detect PII - returns list of PIIDetection objects
        pii_detections = self.pii_detector.detect_pii(query)
        
        # Calculate privacy score
        pii_score = self._calculate_pii_score(pii_detections)
        
        # Route based on PII threshold
        if pii_score >= self.pii_threshold:
            if self.local_llm:
                logger.info(f"🔒 High PII ({pii_score:.2f}) → LOCAL processing")
                return "local"
            else:
                logger.warning(f"⚠️  High PII ({pii_score:.2f}) but no local model → CLOUD (not secure!)")
                return "cloud"
        else:
            logger.info(f"☁️  Low PII ({pii_score:.2f}) → CLOUD processing")
            return "cloud"
    
    def generate(self, 
                 query: str,
                 max_tokens: int = 256,
                 temperature: float = 0.7,
                 force_backend: Optional[Literal["local", "cloud"]] = None,
                 timeout: int = 60,
                 override_pii_score: Optional[float] = None,
                 **kwargs) -> Dict:
        """
        Generate response using appropriate backend.
        
        Args:
            query: User query
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            force_backend: Force specific backend (for testing)
            timeout: Maximum time in seconds for generation (default: 60s)
            override_pii_score: Override PII score (used by graphrag_pipeline to analyze query only)
            **kwargs: Additional generation parameters
            
        Returns:
            Dict with 'text', 'backend', 'pii_score', 'pii_detected', 'latency_ms'
        """
        self.stats['total_queries'] += 1
        
        # Detect PII - returns list of PIIDetection objects
        pii_detections = self.pii_detector.detect_pii(query)
        
        # Calculate PII metrics
        has_pii = len(pii_detections) > 0
        
        # Use override if provided (for graphrag_pipeline), otherwise calculate from detections
        if override_pii_score is not None:
            pii_score = override_pii_score
            logger.info(f"Using override PII score: {pii_score:.2f} (ignoring prompt content)")
        else:
            pii_score = self._calculate_pii_score(pii_detections)
        
        if has_pii:
            self.stats['pii_detected'] += 1
        
        # Determine backend using the (potentially overridden) PII score
        if force_backend:
            backend = force_backend
        else:
            # Route based on PII score (respecting override if provided)
            if pii_score >= self.pii_threshold:
                if self.local_llm:
                    logger.info(f"🔒 High PII ({pii_score:.2f}) → LOCAL processing")
                    backend = "local"
                else:
                    logger.warning(f"⚠️  High PII ({pii_score:.2f}) but no local model → CLOUD (not secure!)")
                    backend = "cloud"
            else:
                logger.info(f"☁️  Low PII ({pii_score:.2f}) → CLOUD processing")
                backend = "cloud"
        
        # Generate based on backend
        if backend == "local" and self.local_llm:
            self.stats['local_queries'] += 1
            result = self.local_llm.generate(
                query, 
                max_tokens=max_tokens, 
                temperature=temperature,
                timeout=timeout,
                **kwargs
            )
            result['backend'] = 'local'
            
        else:
            self.stats['cloud_queries'] += 1
            # Cloud API using SAP AI Core (with privacy policy enforcement)
            result = self._generate_cloud(
                query,
                pii_detections=pii_detections,
                pii_score=pii_score,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs
            )
            result['backend'] = 'cloud'
        
        # Add PII info to result
        result['pii_score'] = pii_score
        result['pii_detected'] = has_pii
        result['pii_entities'] = [{'type': d.entity_type, 'text': d.text} for d in pii_detections[:5]]  # Limit to 5
        result['routing_reason'] = f"PII score {pii_score:.2f} {'≥' if pii_score >= self.pii_threshold else '<'} threshold {self.pii_threshold}"
        
        return result
    
    def get_statistics(self) -> Dict:
        """Get routing statistics."""
        total = self.stats['total_queries']
        return {
            'total_queries': total,
            'local_queries': self.stats['local_queries'],
            'cloud_queries': self.stats['cloud_queries'],
            'pii_detected': self.stats['pii_detected'],
            'local_percentage': (self.stats['local_queries'] / total * 100) if total > 0 else 0,
            'cloud_percentage': (self.stats['cloud_queries'] / total * 100) if total > 0 else 0,
            'pii_percentage': (self.stats['pii_detected'] / total * 100) if total > 0 else 0
        }
    
    def print_statistics(self):
        """Print routing statistics."""
        stats = self.get_statistics()
        print("\n" + "="*70)
        print("📊 HYBRID INFERENCE STATISTICS")
        print("="*70)
        print(f"Total Queries:    {stats['total_queries']}")
        print(f"Local Processing: {stats['local_queries']} ({stats['local_percentage']:.1f}%)")
        print(f"Cloud Processing: {stats['cloud_queries']} ({stats['cloud_percentage']:.1f}%)")
        print(f"PII Detected:     {stats['pii_detected']} ({stats['pii_percentage']:.1f}%)")
        print("="*70)

# Usage example and testing
if __name__ == "__main__":
    print("="*70)
    print("🚀 HYBRID INFERENCE MODULE TEST")
    print("="*70)
    
    # Initialize (will work even without model for routing test)
    model_path = "models\\llama-2-7b-chat.Q4_K_M.gguf"
    
    try:
        hybrid = HybridInference(model_path, pii_threshold=0.5, n_threads=4)
        
        # Test queries
        test_queries = [
            {
                'query': "What is the capital of France?",
                'description': "No PII - should route to cloud"
            },
            {
                'query': "My name is John Smith and my email is john@example.com",
                'description': "Contains PII - should route to local"
            },
            {
                'query': "I live at 123 Main St and my SSN is 123-45-6789",
                'description': "High PII - should route to local"
            },
            {
                'query': "Explain quantum computing in simple terms",
                'description': "No PII - should route to cloud"
            }
        ]
        
        print(f"\n🧪 Testing Query Routing:")
        print("="*70)
        
        for i, test in enumerate(test_queries, 1):
            print(f"\n{i}. {test['description']}")
            print(f"   Query: {test['query'][:60]}...")
            
            result = hybrid.generate(test['query'], max_tokens=50)
            
            print(f"   Backend: {result['backend'].upper()}")
            print(f"   PII Score: {result['pii_score']:.2f}")
            print(f"   PII Detected: {result['pii_detected']}")
            if result['pii_entities']:
                print(f"   PII Entities: {[e['type'] for e in result['pii_entities']]}")
            print(f"   Routing: {result['routing_reason']}")
            
            if result['backend'] == 'local' and result['text'] and 'Cloud API' not in result['text']:
                print(f"   Response: {result['text'][:100]}...")
        
        # Print statistics
        hybrid.print_statistics()
        
        print(f"\n✅ Hybrid inference test complete!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
