"""Evaluate Qwen3-VL checkpoints on BoolGeom with count-action scoring."""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

from train_boolgeom_qwen3vl import (
    COUNT_PROMPT,
    BOOLEAN_PROFILES,
    INPUT_CHOICES,
    answer_logprob,
    boolgeom_samples,
    load_images,
    parse_candidates,
    sample_image_paths,
)


def classify_error_type(pred: int, y: int, v: int) -> str:
    if pred == y:
        return "correct"
    if pred == v:
        return "visible_collapse"
    if abs(pred - y) == 1:
        return "near_miss"
    if pred < y:
        return "undercount"
    return "overcount"


def parse_count(response: str) -> int:
    numbers = re.findall(r"\b(\d+)\b", response or "")
    return int(numbers[-1]) if numbers else -1


def load_model_and_processor(args):
    import torch
    from transformers import AutoProcessor

    try:
        from transformers import Qwen3VLForConditionalGeneration as ModelCls
    except ImportError:
        try:
            from transformers import AutoModelForVision2Seq as ModelCls
        except ImportError:
            from transformers import AutoModelForCausalLM as ModelCls

    processor_name = args.processor or args.model
    processor = AutoProcessor.from_pretrained(processor_name, trust_remote_code=True)
    dtype = torch.bfloat16 if args.bf16 else torch.float16
    model = ModelCls.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=args.device_map,
        trust_remote_code=True,
    )
    if args.adapter:
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise ImportError("Install peft to load LoRA adapters: pip install peft>=0.11.0") from exc
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    return model, processor


def basic_metrics(samples: List[Dict]) -> Dict:
    if not samples:
        return {"n": 0}
    preds = np.array([s["prediction"] for s in samples])
    gts = np.array([s["ground_truth"] for s in samples])
    vis = np.array([s["visible_count"] for s in samples])
    valid = preds > 0
    acc = float((preds == gts).mean())
    if valid.any():
        mae = float(np.abs(preds[valid] - gts[valid]).mean())
        rmse = float(np.sqrt(np.mean((preds[valid] - gts[valid]) ** 2)))
        obo = float((np.abs(preds[valid] - gts[valid]) <= 1).mean())
        bias = float((preds[valid] - gts[valid]).mean())
    else:
        mae = rmse = obo = bias = 0.0
    return {
        "n": len(samples),
        "valid": int(valid.sum()),
        "ACC": acc,
        "MAE": mae,
        "RMSE": rmse,
        "OBO": obo,
        "Bias": bias,
        "visible_collapse_rate": float(((preds == vis) & (gts != vis)).mean()),
        "undercount_rate": float(((preds > 0) & (preds < gts)).mean()),
        "near_miss_rate": float(((preds > 0) & (preds != gts) & (np.abs(preds - gts) == 1)).mean()),
    }


def compute_metrics(results: List[Dict]) -> Dict:
    out = {"overall": basic_metrics(results)}
    bool_results = [r for r in results if r["is_boolean"]]
    out["boolean_avg"] = basic_metrics(bool_results)
    out["per_profile"] = {}
    for profile in ["visible_control", "union", "intersection", "difference"]:
        out["per_profile"][profile] = basic_metrics([r for r in results if r["profile"] == profile])
    out["per_gap"] = {}
    for gap in sorted({int(r["surface_cause_gap"]) for r in results}):
        out["per_gap"][str(gap)] = basic_metrics([r for r in results if int(r["surface_cause_gap"]) == gap])
    high_gap = [r for r in results if int(r["surface_cause_gap"]) >= 2]
    out["high_gap"] = basic_metrics(high_gap)
    out["per_count"] = {}
    for count in sorted({int(r["ground_truth"]) for r in results}):
        out["per_count"][str(count)] = basic_metrics([r for r in results if int(r["ground_truth"]) == count])
    out["error_type_counts"] = dict(Counter(r["error_type"] for r in results))
    out["boolean_error_type_counts"] = dict(Counter(r["error_type"] for r in bool_results))
    out["collapse_diagnostics"] = collapse_diagnostics(results)
    out["confusion"] = confusion_counts(results)
    return out


def collapse_diagnostics(results: List[Dict]) -> Dict:
    if not results:
        return {"n": 0}
    preds = np.array([r["prediction"] for r in results])
    gts = np.array([r["ground_truth"] for r in results])
    vis = np.array([r["visible_count"] for r in results])
    profiles = np.array([r["profile"] for r in results])
    gaps = np.array([int(r["surface_cause_gap"]) for r in results])
    valid = preds > 0
    diff = profiles == "difference"
    high_gap = gaps >= 2
    return {
        "n": len(results),
        "prediction_1_rate": float((preds == 1).mean()),
        "visible_collapse_rate": float(((preds == vis) & (gts != vis)).mean()),
        "valid_undercount_rate": float(((valid) & (preds < gts)).mean()),
        "difference_undercount_rate": float(((diff) & valid & (preds < gts)).sum() / max(int(diff.sum()), 1)),
        "gap_ge_2_acc": float((preds[high_gap] == gts[high_gap]).mean()) if high_gap.any() else 0.0,
        "gap_ge_2_visible_collapse_rate": (
            float(((preds[high_gap] == vis[high_gap]) & (gts[high_gap] != vis[high_gap])).mean())
            if high_gap.any()
            else 0.0
        ),
    }


def confusion_counts(results: List[Dict]) -> Dict[str, Dict[str, int]]:
    matrix: Dict[str, Dict[str, int]] = {}
    for row in results:
        gt = str(row["ground_truth"])
        pred = str(row["prediction"])
        matrix.setdefault(gt, {})
        matrix[gt][pred] = matrix[gt].get(pred, 0) + 1
    return matrix


def format_metric_row(name: str, block: Dict) -> str:
    return (
        f"{name:<18s} n={block.get('n', 0):5d} "
        f"ACC={block.get('ACC', 0.0):.3f} MAE={block.get('MAE', 0.0):.3f} "
        f"Bias={block.get('Bias', 0.0):+.3f} Collapse={block.get('visible_collapse_rate', 0.0):.3f} "
        f"Under={block.get('undercount_rate', 0.0):.3f}"
    )


def write_metrics_summary(output_dir: Path, metrics: Dict) -> None:
    lines = ["# BoolGeom checkpoint metrics", ""]
    lines.append(format_metric_row("overall", metrics["overall"]))
    lines.append(format_metric_row("boolean_avg", metrics["boolean_avg"]))
    lines.append("")
    lines.append("## Per Profile")
    for name, block in metrics["per_profile"].items():
        lines.append(format_metric_row(name, block))
    lines.append("")
    lines.append("## Per Gap")
    for name, block in metrics["per_gap"].items():
        lines.append(format_metric_row(f"gap={name}", block))
    lines.append("")
    lines.append("## Per Latent Count")
    for name, block in metrics["per_count"].items():
        lines.append(format_metric_row(f"count={name}", block))
    lines.append("")
    lines.append("## Collapse Diagnostics")
    for key, value in metrics["collapse_diagnostics"].items():
        lines.append(f"{key}: {value}")
    lines.append("")
    lines.append(f"error_type_counts: {metrics['error_type_counts']}")
    (output_dir / "metrics_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def candidate_score_prediction(model, processor, labeled_images, candidates: List[int]) -> Dict:
    import torch

    scores = []
    with torch.no_grad():
        for c in candidates:
            lp = answer_logprob(model, processor, labeled_images, COUNT_PROMPT, str(c))
            scores.append(float(lp.detach().cpu()))
    best_idx = int(np.argmax(scores))
    return {
        "prediction": int(candidates[best_idx]),
        "candidate_scores": {str(c): s for c, s in zip(candidates, scores)},
    }


def greedy_prediction(model, processor, labeled_images, max_new_tokens: int) -> Dict:
    import torch

    content = []
    for label, image in labeled_images:
        content.append({"type": "text", "text": f"[{label}]"})
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": COUNT_PROMPT})
    messages = [{"role": "user", "content": content}]
    images = [image for _, image in labeled_images]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, return_tensors="pt", padding=True)
    device = model.device if hasattr(model, "device") else next(model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    prompt_len = inputs["input_ids"].shape[1]
    response = processor.decode(output_ids[0][prompt_len:], skip_special_tokens=True).strip()
    return {"prediction": parse_count(response), "response": response}


def main():
    parser = argparse.ArgumentParser(description="Evaluate Qwen3-VL BoolGeom checkpoint")
    parser.add_argument("--dataset", default="data/boolgeom-val")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--processor", default=None, help="Optional processor path/name")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter path")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--no-bf16", dest="bf16", action="store_false")
    parser.add_argument("--input", default="6view", choices=INPUT_CHOICES)
    parser.add_argument("--profiles", default="visible_control,union,intersection,difference")
    parser.add_argument("--split", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--mode", default="candidate", choices=["candidate", "greedy"])
    parser.add_argument("--count-candidates", default="1,2,3,4,5,6,7,8,9,10")
    parser.add_argument("--max-new-tokens", type=int, default=4)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    dataset_index, samples = boolgeom_samples(Path(args.dataset), profiles=profiles, split=args.split)
    if args.max_samples:
        samples = samples[: args.max_samples]
    candidates = parse_candidates(args.count_candidates)
    model, processor = load_model_and_processor(args)

    results = []
    t0 = time.time()
    for i, sample in enumerate(samples):
        start = time.time()
        image_paths = sample_image_paths(Path(args.dataset), dataset_index, sample, args.input)
        labeled_images = load_images(image_paths)
        if args.mode == "candidate":
            pred_data = candidate_score_prediction(model, processor, labeled_images, candidates)
            response = ""
        else:
            pred_data = greedy_prediction(model, processor, labeled_images, args.max_new_tokens)
            response = pred_data.get("response", "")
        pred = int(pred_data["prediction"])
        result = {
            "sample_id": sample.sample_id,
            "profile": sample.profile,
            "ground_truth": sample.latent_count,
            "visible_count": sample.visible_count,
            "surface_cause_gap": sample.gap,
            "is_boolean": sample.profile in BOOLEAN_PROFILES,
            "prediction": pred,
            "response": response,
            "correct": pred == sample.latent_count,
            "error_type": classify_error_type(pred, sample.latent_count, sample.visible_count),
            "elapsed": time.time() - start,
            "error": None,
        }
        if "candidate_scores" in pred_data:
            result["candidate_scores"] = pred_data["candidate_scores"]
        results.append(result)
        if i == 0 or (i + 1) % 20 == 0:
            valid = [r for r in results if r["prediction"] > 0]
            acc = sum(r["correct"] for r in results) / len(results)
            print(f"[{i+1}/{len(samples)}] pred={pred} gt={sample.latent_count} profile={sample.profile} ACC={acc:.3f} valid={len(valid)}")

    metrics = compute_metrics(results)
    data = {
        "model": args.model if not args.adapter else f"{args.model}+{args.adapter}",
        "adapter": args.adapter,
        "input": args.input,
        "mode": args.mode,
        "dataset": args.dataset,
        "prompt": COUNT_PROMPT,
        "total_samples": len(results),
        "valid_predictions": int(sum(r["prediction"] > 0 for r in results)),
        "invalid_predictions": int(sum(r["prediction"] <= 0 for r in results)),
        "metrics": metrics,
        "total_time": time.time() - t0,
        "sample_predictions": results,
    }
    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    write_metrics_summary(output_dir, metrics)
    print(f"Results saved to {output_dir / 'results.json'}")
    print(f"Metric summary saved to {output_dir / 'metrics_summary.txt'}")


if __name__ == "__main__":
    main()
