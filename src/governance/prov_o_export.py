"""
Export provenance to PROV-JSON / JSON-LD-like structures (PROV-O mapping).

This improves 'tier-1' credibility by aligning your provenance with a standard model:
- Entity: the produced answer artifact
- Activity: generation + verification activity
- Agent: the system version / model identity

You can store this alongside your existing provenance record.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def to_prov_json(
    *,
    provenance_id: str,
    created_at_iso: str,
    system_agent: str,
    model_id: str,
    answer_hash: str,
    sources: list[dict[str, Any]],
    sensitivity: dict[str, Any],
    verification: Optional[dict[str, Any]] = None,
) -> Dict[str, Any]:
    entity_id = f"urn:provenance:entity:{provenance_id}"
    activity_id = f"urn:provenance:activity:{provenance_id}"
    agent_id = f"urn:provenance:agent:{system_agent}"

    prov = {
        "prefix": {"prov": "http://www.w3.org/ns/prov#", "xsd": "http://www.w3.org/2001/XMLSchema#"},
        "entity": {
            entity_id: {
                "prov:label": "LLM Answer Artifact",
                "prov:type": "llm:Answer",
                "llm:hash": answer_hash,
                "llm:model": model_id,
                "llm:sensitivity": sensitivity,
                "llm:sources": sources,
            }
        },
        "activity": {
            activity_id: {
                "prov:label": "LLM Generation + Verification",
                "prov:type": "llm:GenerateVerify",
                "prov:startTime": created_at_iso,
                "llm:verification": verification or {},
            }
        },
        "agent": {agent_id: {"prov:label": system_agent, "prov:type": "prov:SoftwareAgent"}},
        "wasGeneratedBy": {f"_:wgb_{provenance_id}": {"prov:entity": entity_id, "prov:activity": activity_id}},
        "wasAssociatedWith": {f"_:waw_{provenance_id}": {"prov:activity": activity_id, "prov:agent": agent_id}},
    }
    return prov
