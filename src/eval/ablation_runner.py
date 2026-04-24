"""
Ablation runner: runs the same test set with different pipeline toggles.

Expected input JSONL:
{"id":"case1","query":"...","expected":"optional","domain":"healthcare|finance|general"}

This file focuses on *systematic comparisons* for a paper:
- baseline: hybrid_inference only (no KG, no CoVe)
- KG only
- CoVe only
- KG + CoVe
- KG + CoVe + prompt-injection sanitization

It writes out per-case artifacts for later analysis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.hybrid_inference import HybridInference
from src.cloud_verification.cove_pipeline_with_provenance import CoVePipeline
from src.security.prompt_injection import wrap_untrusted_context


@dataclass
class Variant:
    name: str
    use_kg: bool
    use_cove: bool
    sanitize_retrieval: bool


VARIANTS = [
    Variant("baseline_hybrid", use_kg=False, use_cove=False, sanitize_retrieval=False),
    Variant("kg_only", use_kg=True, use_cove=False, sanitize_retrieval=True),
    Variant("cove_only", use_kg=False, use_cove=True, sanitize_retrieval=False),
    Variant("kg_cove", use_kg=True, use_cove=True, sanitize_retrieval=True),
]


def run_variants(jsonl_path: str | Path, out_dir: str | Path = "ablation_out") -> None:
    p = Path(jsonl_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    hi = HybridInference()
    cove = CoVePipeline()

    cases = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    for v in VARIANTS:
        vdir = out / v.name
        vdir.mkdir(parents=True, exist_ok=True)

        results = []
        for row in cases:
            q = row["query"]

            if v.use_cove:
                # CoVE pipeline likely already does retrieval; if you expose retrieved chunks, sanitize here.
                res = cove.verify_and_refine(q, q) if hasattr(cove, "verify_and_refine") else {"answer": "N/A"}
                results.append({"id": row.get("id"), "variant": v.name, "out": str(res)})
            elif v.use_kg:
                # Use your KG retrieval pipeline, then feed to LLM (local/cloud via HybridInference)
                # We keep this generic because your KG pipeline may return dict/chunks.
                kg = hi.graphrag.retrieve(q) if hasattr(hi, "graphrag") else None
                ctx_chunks = []
                if isinstance(kg, dict):
                    ctx_chunks = [json.dumps(kg, ensure_ascii=False)]
                elif kg is not None:
                    ctx_chunks = [str(kg)]

                if v.sanitize_retrieval:
                    ctx = wrap_untrusted_context(ctx_chunks)
                    q2 = q + "\n\n" + ctx
                else:
                    q2 = q

                ans = hi.generate(q2, max_tokens=256)
                results.append({"id": row.get("id"), "variant": v.name, "answer": ans})
            else:
                ans = hi.generate(q, max_tokens=256)
                results.append({"id": row.get("id"), "variant": v.name, "answer": ans})

        (vdir / "results.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out", default="ablation_out")
    args = ap.parse_args()
    run_variants(args.jsonl, out_dir=args.out)
    print(f"Wrote ablation outputs to {args.out}")
