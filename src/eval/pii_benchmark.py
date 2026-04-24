"""
PII detector benchmark runner.

Input format (JSONL):
{"text":"...", "spans":[{"start":0,"end":4,"label":"PERSON"}, ...]}
OR (token-level not required). Labels are flexible.

Outputs:
- micro/macro precision, recall, F1
- false-negative examples saved for inspection

This is intentionally framework-agnostic to fit your current PIIDetector outputs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from src.on_device.pii_detector import PIIDetector


@dataclass
class Span:
    start: int
    end: int
    label: str


def _iou(a: Span, b: Span) -> float:
    inter = max(0, min(a.end, b.end) - max(a.start, b.start))
    union = max(a.end, b.end) - min(a.start, b.start)
    return inter / union if union else 0.0


def _match_spans(gold: List[Span], pred: List[Span], iou_thresh: float = 0.5) -> Tuple[int, int, int]:
    """
    Greedy matching by IoU.
    Returns (tp, fp, fn)
    """
    used = set()
    tp = 0
    for g in gold:
        best_i = None
        best = 0.0
        for i, p in enumerate(pred):
            if i in used:
                continue
            if g.label != p.label:
                continue
            score = _iou(g, p)
            if score > best:
                best = score
                best_i = i
        if best_i is not None and best >= iou_thresh:
            tp += 1
            used.add(best_i)

    fp = len(pred) - len(used)
    fn = len(gold) - tp
    return tp, fp, fn


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}


def run_pii_benchmark(
    jsonl_path: str | Path,
    *,
    spacy_model: str = "en_core_web_trf",
    out_dir: str | Path = "eval_out",
) -> Dict[str, float]:
    path = Path(jsonl_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    det = PIIDetector(spacy_model=spacy_model)

    tp = fp = fn = 0
    fn_examples = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            row = json.loads(line)
            text = row["text"]
            gold = [Span(**s) for s in row.get("spans", [])]

            # Your PIIDetector returns entities; normalize here
            detected = det.detect_pii(text)
            pred = []
            for e in detected:
                # expected fields: start, end, type/label
                label = (
                    getattr(e, "entity_type", None)
                    or getattr(e, "label", None)
                    or getattr(e, "type", None)
                    or "PII"
                )
                pred.append(Span(start=int(e.start), end=int(e.end), label=str(label)))

            tpi, fpi, fni = _match_spans(gold, pred)
            tp += tpi
            fp += fpi
            fn += fni

            if fni > 0:
                fn_examples.append(
                    {
                        "line": line_no,
                        "text": text[:500],
                        "gold": [s.__dict__ for s in gold],
                        "pred": [s.__dict__ for s in pred],
                    }
                )

    metrics = prf(tp, fp, fn)
    (out / "pii_metrics.json").write_text(
        json.dumps({"tp": tp, "fp": fp, "fn": fn, **metrics}, indent=2),
        encoding="utf-8",
    )
    (out / "false_negatives.json").write_text(
        json.dumps(fn_examples[:200], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metrics


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out", default="eval_out")
    args = ap.parse_args()
    m = run_pii_benchmark(args.jsonl, out_dir=args.out)
    print(json.dumps(m, indent=2))
