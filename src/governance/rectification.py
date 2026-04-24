"""
GDPR-inspired rectification workflow (accuracy/rectification).

Implements:
- Append-only output registry
- Mark an output as superseded (rectified)
- Link old provenance_id -> new provenance_id
- Provide an audit query API

This lets you *demonstrate* GDPR accuracy/rectification in a concrete way.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Optional


@dataclass
class OutputRecord:
    provenance_id: str
    created_at: str
    prompt_hash: str
    answer_hash: str
    status: str  # ACTIVE | SUPERSEDED | REVOKED
    superseded_by: Optional[str] = None
    rectification_reason: Optional[str] = None


class OutputRegistry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write({"records": []})

    def _read(self) -> Dict:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, obj: Dict) -> None:
        self.path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

    def add(self, rec: OutputRecord) -> None:
        obj = self._read()
        obj["records"].append(asdict(rec))
        self._write(obj)

    def get(self, provenance_id: str) -> Optional[OutputRecord]:
        obj = self._read()
        for r in obj["records"]:
            if r["provenance_id"] == provenance_id:
                return OutputRecord(**r)
        return None

    def rectify(self, old_provenance_id: str, new_provenance_id: str, *, reason: str) -> None:
        obj = self._read()
        found = False
        for r in obj["records"]:
            if r["provenance_id"] == old_provenance_id:
                r["status"] = "SUPERSEDED"
                r["superseded_by"] = new_provenance_id
                r["rectification_reason"] = reason
                found = True
                break
        if not found:
            raise KeyError(f"Unknown provenance_id: {old_provenance_id}")
        self._write(obj)
