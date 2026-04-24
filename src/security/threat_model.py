"""
Threat model primitives + policy checks.

This file doesn't replace a paper's threat-model section,
but gives you *enforceable* policies you can test in CI.

Core idea:
- Define assets & adversaries
- Define routing rules that enforce a "no raw PII to cloud" policy
- Provide audit artifacts when a policy is violated
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class Adversary(Enum):
    NETWORK_OBSERVER = "network_observer"
    CLOUD_PROVIDER = "cloud_provider"
    MALICIOUS_USER = "malicious_user"
    PROMPT_INJECTION = "prompt_injection"
    RETRIEVAL_POISONING = "retrieval_poisoning"


class Asset(Enum):
    RAW_PII = "raw_pii"
    SENSITIVE_ATTRIBUTES = "sensitive_attributes"
    PROMPTS = "prompts"
    PROVENANCE_LOGS = "provenance_logs"
    KG_CORPUS = "kg_corpus"


@dataclass
class PolicyViolation(Exception):
    message: str
    details: Dict[str, object] = field(default_factory=dict)


@dataclass
class PrivacyRoutingPolicy:
    """
    Enforceable policy: do not send raw PII to cloud.

    Usage:
    - Call `assert_cloud_safe()` before sending a request.
    - In tests, ensure it never throws for cloud-routed prompts.
    """

    pii_threshold: float = 0.50
    forbid_raw_pii: bool = True
    max_cloud_prompt_chars: int = 8000

    def assert_cloud_safe(
        self,
        *,
        original_user_text: str,
        cloud_prompt: str,
        pii_score: float,
        detected_pii_spans: Optional[List[Dict[str, object]]] = None,
    ) -> None:
        if len(cloud_prompt) > self.max_cloud_prompt_chars:
            raise PolicyViolation(
                "Cloud prompt too long (risk of unintended leakage).",
                {"len": len(cloud_prompt), "max": self.max_cloud_prompt_chars},
            )

        if pii_score >= self.pii_threshold:
            raise PolicyViolation(
                "PII score exceeds threshold; request must not be routed to cloud.",
                {"pii_score": pii_score, "threshold": self.pii_threshold},
            )

        if self.forbid_raw_pii and detected_pii_spans:
            # If you already have spans, require masking before cloud
            raise PolicyViolation(
                "Detected PII spans present; must mask before cloud.",
                {"pii_spans": detected_pii_spans[:10], "count": len(detected_pii_spans)},
            )
