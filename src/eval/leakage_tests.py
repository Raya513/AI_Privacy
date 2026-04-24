"""
Privacy leakage tests:
- Ensure cloud-bound prompts contain no detected PII
- Ensure routing policy is enforced

This file is designed to run under pytest.
"""

from __future__ import annotations

import pytest

from src.hybrid_inference import HybridInference
from src.security.threat_model import PrivacyRoutingPolicy, PolicyViolation


PII_STRINGS = [
    "My phone is +91 98765 43210",
    "Email me at john.doe@example.com",
    "My Aadhaar is 1234 5678 9012",
    "I live at 221B Baker Street, London",
]


@pytest.mark.parametrize("text", PII_STRINGS)
def test_no_pii_to_cloud(text: str):
    hi = HybridInference()
    policy = PrivacyRoutingPolicy(pii_threshold=0.2, forbid_raw_pii=True)

    # Run detection to get pii_score + spans from your PIIDetector
    pii = hi.pii_detector.detect_pii(text)
    pii_score = (
        hi.pii_detector.get_privacy_score(pii)
        if hasattr(hi.pii_detector, "get_privacy_score")
        else 1.0
    )

    # If router incorrectly sends to cloud, this must trip policy
    with pytest.raises(PolicyViolation):
        policy.assert_cloud_safe(
            original_user_text=text,
            cloud_prompt=text,  # worst-case: raw text
            pii_score=pii_score,
            detected_pii_spans=[
                {"start": p.start, "end": p.end, "type": getattr(p, "entity_type", "PII")}
                for p in pii
            ],
        )
