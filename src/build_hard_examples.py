"""Build a BoolGeom hard-example pool from evaluation results."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def load_results(path: Path) -> Tuple[Dict, List[Dict]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    samples = data.get("sample_predictions")
    if not isinstance(samples, list):
        raise ValueError(f"{path} does not look like eval_boolgeom_qwen3vl results.json")
    return data, samples


def softmax_confidence(candidate_scores: Dict[str, float]) -> Tuple[float, float]:
    if not candidate_scores:
        return 0.0, 0.0
    values = list(candidate_scores.values())
    m = max(values)
    exps = [math.exp(v - m) for v in values]
    total = sum(exps)
    probs = sorted((v / total for v in exps), reverse=True)
    top = probs[0] if probs else 0.0
    margin = top - probs[1] if len(probs) > 1 else top
    return float(top), float(margin)


def hard_reasons(row: Dict, min_gap: int, high_confidence: float) -> Tuple[List[str], float, float]:
    pred = int(row["prediction"])
    gt = int(row["ground_truth"])
    visible = int(row["visible_count"])
    gap = int(row["surface_cause_gap"])
    wrong = pred != gt
    confidence, margin = softmax_confidence(row.get("candidate_scores", {}))
    reasons = []
    if wrong:
        reasons.append("wrong")
    if wrong and pred == visible and gt != visible:
        reasons.append("visible_collapse")
    if wrong and row["profile"] == "difference":
        reasons.append("difference_wrong")
    if wrong and gap >= min_gap:
        reasons.append("high_gap_wrong")
    if wrong and confidence >= high_confidence:
        reasons.append("high_confidence_wrong")
    return reasons, confidence, margin


def hard_score(row: Dict, reasons: Iterable[str], confidence: float, margin: float) -> float:
    score = 0.0
    weights = {
        "wrong": 1.0,
        "visible_collapse": 2.0,
        "difference_wrong": 1.5,
        "high_gap_wrong": 1.5,
        "high_confidence_wrong": 1.0,
    }
    for reason in reasons:
        score += weights.get(reason, 0.0)
    score += 0.25 * int(row["surface_cause_gap"])
    score += confidence + 0.5 * margin
    return float(score)


def build_hard_examples(samples: List[Dict], min_gap: int, high_confidence: float) -> List[Dict]:
    out = []
    for row in samples:
        reasons, confidence, margin = hard_reasons(row, min_gap, high_confidence)
        if not reasons:
            continue
        record = {
            "key": f"{row['profile']}::{row['sample_id']}",
            "sample_id": row["sample_id"],
            "profile": row["profile"],
            "ground_truth": int(row["ground_truth"]),
            "prediction": int(row["prediction"]),
            "visible_count": int(row["visible_count"]),
            "surface_cause_gap": int(row["surface_cause_gap"]),
            "error_type": row["error_type"],
            "reasons": reasons,
            "candidate_confidence": confidence,
            "candidate_margin": margin,
        }
        record["hard_score"] = hard_score(row, reasons, confidence, margin)
        out.append(record)
    out.sort(key=lambda x: x["hard_score"], reverse=True)
    return out


def write_jsonl(path: Path, records: List[Dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build hard-example JSONL from BoolGeom eval results")
    parser.add_argument("--results", required=True, help="Path to eval results.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-gap", type=int, default=2)
    parser.add_argument("--high-confidence", type=float, default=0.55)
    parser.add_argument("--max-examples", type=int, default=None)
    args = parser.parse_args()

    data, samples = load_results(Path(args.results))
    hard = build_hard_examples(samples, min_gap=args.min_gap, high_confidence=args.high_confidence)
    if args.max_examples:
        hard = hard[: args.max_examples]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hard_path = output_dir / "hard_examples.jsonl"
    write_jsonl(hard_path, hard)

    reason_counts = Counter(reason for row in hard for reason in row["reasons"])
    profile_counts = Counter(row["profile"] for row in hard)
    summary = {
        "source_results": str(args.results),
        "source_model": data.get("model"),
        "source_input": data.get("input"),
        "total_eval_samples": len(samples),
        "hard_examples": len(hard),
        "reason_counts": dict(reason_counts),
        "profile_counts": dict(profile_counts),
        "min_gap": args.min_gap,
        "high_confidence": args.high_confidence,
        "output": str(hard_path),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
