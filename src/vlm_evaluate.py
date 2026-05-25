"""Evaluate VLM counting on BoolGeom multi-view renders.

Pipeline:
1. Load dataset samples
2. Render 6 orthographic views per sample
3. Feed multi-view grid to VLM with counting prompt
4. Parse VLM response for count prediction
5. Compute ACC, MAE, OBO metrics
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

from multiview_renderer import load_ply_points, render_multiview, create_multiview_grid


DEFAULT_STORAGE_LAYOUT = {
    "point_cloud": "{profile_id}/{sample_id}/point_cloud.ply",
    "point_cloud_perturbed": "{profile_id}/{sample_id}/point_cloud_perturbed.ply",
    "image_3view": "{profile_id}/{sample_id}/image_3view.png",
    "image_3view_pc": "{profile_id}/{sample_id}/image_3view_pc.png",
    "image_3view_perturbed": "{profile_id}/{sample_id}/image_3view_perturbed.png",
    "image_6view": "{profile_id}/{sample_id}/image_6view.png",
    "image_6view_pc": "{profile_id}/{sample_id}/image_6view_pc.png",
    "image_6view_perturbed": "{profile_id}/{sample_id}/image_6view_perturbed.png",
    "single_view": "{profile_id}/{sample_id}/single_view.png",
    "single_view_pc": "{profile_id}/{sample_id}/single_view_pc.png",
    "single_view_perturbed": "{profile_id}/{sample_id}/single_view_perturbed.png",
}

IMAGE_INPUTS = {
    "image_3view",
    "image_6view",
    "image_3view_pc",
    "image_6view_pc",
    "image_3view_perturbed",
    "image_6view_perturbed",
}


def load_dataset_index(dataset_dir: str) -> Dict:
    with open(Path(dataset_dir) / "dataset_index.json") as f:
        return json.load(f)


def sample_profile_id(sample: Dict) -> str:
    return sample["profile"]["id"]


def sample_target_count(sample: Dict) -> int:
    return int(sample["targets"]["latent_primitive_count"])


def sample_artifact_path(dataset_dir: Path, dataset_index: Dict, sample: Dict, artifact: str) -> Path:
    layout = {**DEFAULT_STORAGE_LAYOUT, **dataset_index.get("storage_layout", {})}
    template = layout[artifact]
    return dataset_dir / template.format(
        profile_id=sample_profile_id(sample),
        sample_id=sample["sample_id"],
    )


def sample_point_cloud_path(
    dataset_dir: Path,
    dataset_index: Dict,
    sample: Dict,
    point_cloud_input: str = "point_cloud",
) -> Path:
    if not sample["inputs"].get(point_cloud_input, {}).get("available", False):
        raise ValueError(f"sample {sample['sample_id']} has no {point_cloud_input} input")
    return sample_artifact_path(dataset_dir, dataset_index, sample, point_cloud_input)


def sample_image_path(dataset_dir: Path, dataset_index: Dict, sample: Dict, image_input: str) -> Path:
    if not sample["inputs"].get(image_input, {}).get("available", False):
        raise ValueError(f"sample {sample['sample_id']} has no {image_input} input")
    return sample_artifact_path(dataset_dir, dataset_index, sample, image_input)


def load_vlm(model_name: str = "Qwen/Qwen3-VL-4B-Instruct", device: str = "cuda:0"):
    """Load Qwen3-VL model and processor."""
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    print(f"Loading model: {model_name}")
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    device_map = "auto" if device == "auto" else device
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()
    print(f"Model loaded on {device}")
    return model, processor


def ask_vlm_count(
    model,
    processor,
    image: Image.Image,
    prompt: str = "This 3D shape was generated from primitive solids. Some primitives may be combined, intersected, or subtracted. Count the total number of primitive solids used to generate the shape, including primitives that add or remove material. Answer with a single integer.",
    max_new_tokens: int = 32,
) -> str:
    """Ask VLM to count primitive causes from a rendered image grid."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    inputs = inputs.to(model.device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    input_len = inputs["input_ids"].shape[1]
    generated = output_ids[0][input_len:]
    response = processor.decode(generated, skip_special_tokens=True).strip()
    return response


def parse_count(response: str) -> int:
    """Extract a number from VLM response."""
    numbers = re.findall(r'\b(\d+)\b', response)
    if numbers:
        return int(numbers[0])
    return -1


def compute_metrics(preds: np.ndarray, gts: np.ndarray) -> Dict:
    acc = (preds == gts).mean()
    mae = np.abs(preds - gts).mean()
    obo = (np.abs(preds - gts) <= 1).mean()
    return {"ACC": float(acc), "MAE": float(mae), "OBO": float(obo)}


def compute_per_count_metrics(preds: np.ndarray, gts: np.ndarray) -> Dict:
    results = {}
    for count in range(1, 11):
        mask = gts == count
        if mask.sum() == 0:
            continue
        p, g = preds[mask], gts[mask]
        results[str(count)] = {
            "n": int(mask.sum()),
            "ACC": float((p == g).mean()),
            "MAE": float(np.abs(p - g).mean()),
            "OBO": float((np.abs(p - g) <= 1).mean()),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate VLM counting on BoolGeom")
    parser.add_argument("--dataset", default="data/boolgeom-v1",
                        help="Path to BoolGeom dataset directory")
    parser.add_argument("--output", default="results/vlm_multiview",
                        help="Output directory for results")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct",
                        help="VLM model name or path")
    parser.add_argument("--device", default="auto",
                        help="Device (cuda:0, cpu, auto)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Max samples to evaluate (None=all)")
    parser.add_argument("--img-size", type=int, default=224,
                        help="Image size per view")
    parser.add_argument(
        "--input",
        default="image_6view",
        choices=[
            "image_3view",
            "image_6view",
            "image_3view_pc",
            "image_6view_pc",
            "image_3view_perturbed",
            "image_6view_perturbed",
            "render_from_point_cloud",
            "render_from_perturbed_point_cloud",
        ],
        help="Image input condition for VLM evaluation",
    )
    parser.add_argument("--cache-images", action="store_true",
                        help="Pre-render and cache images")
    parser.add_argument("--image-cache-dir", default=None,
                        help="Directory for cached images")
    parser.add_argument("--prompt",
                        default="This 3D shape was generated from primitive solids. Some primitives may be combined, intersected, or subtracted. Count the total number of primitive solids used to generate the shape, including primitives that add or remove material. Answer with a single integer.",
                        help="Prompt for VLM")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    dataset_index = load_dataset_index(str(dataset_dir))
    samples = dataset_index["samples"]
    if args.max_samples:
        samples = samples[:args.max_samples]
    n = len(samples)
    print(f"Evaluating {n} samples")

    # Load VLM
    model, processor = load_vlm(args.model, args.device)

    # Image cache setup
    image_cache_dir = None
    if args.cache_images:
        image_cache_dir = Path(args.image_cache_dir or (output_dir / "image_cache"))
        image_cache_dir.mkdir(parents=True, exist_ok=True)

    # Evaluate
    preds = []
    gts = []
    responses = []
    timings = []
    invalid_count = 0

    for i, sample in enumerate(samples):
        gt = sample_target_count(sample)
        sample_id = sample["sample_id"]

        t0 = time.time()

        if args.input in IMAGE_INPUTS:
            image_path = sample_image_path(dataset_dir, dataset_index, sample, args.input)
            grid_img = Image.open(image_path).convert("RGB")
        elif image_cache_dir:
            point_cloud_input = (
                "point_cloud_perturbed"
                if args.input == "render_from_perturbed_point_cloud"
                else "point_cloud"
            )
            ply_path = sample_point_cloud_path(dataset_dir, dataset_index, sample, point_cloud_input)
            cache_path = image_cache_dir / args.input / f"{sample_id}.png"
            if cache_path.exists():
                grid_img = Image.open(cache_path).convert("RGB")
            else:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                points = load_ply_points(str(ply_path))
                views = render_multiview(points, img_size=args.img_size)
                grid_img = create_multiview_grid(views)
                grid_img.save(cache_path)
        else:
            point_cloud_input = (
                "point_cloud_perturbed"
                if args.input == "render_from_perturbed_point_cloud"
                else "point_cloud"
            )
            ply_path = sample_point_cloud_path(dataset_dir, dataset_index, sample, point_cloud_input)
            points = load_ply_points(str(ply_path))
            views = render_multiview(points, img_size=args.img_size)
            grid_img = create_multiview_grid(views)

        response = ask_vlm_count(model, processor, grid_img, prompt=args.prompt)
        pred = parse_count(response)

        t1 = time.time()
        timings.append(t1 - t0)

        if pred < 0:
            invalid_count += 1
            pred = -1

        preds.append(pred)
        gts.append(gt)
        responses.append(response)

        if (i + 1) % 10 == 0 or i == 0:
            elapsed = sum(timings)
            avg_time = elapsed / len(timings)
            eta = avg_time * (n - i - 1)
            valid_preds = [p for p in preds if p > 0]
            valid_gts = [g for p, g in zip(preds, gts) if p > 0]
            if valid_preds:
                acc_so_far = sum(p == g for p, g in zip(valid_preds, valid_gts)) / len(valid_preds)
            else:
                acc_so_far = 0
            print(f"[{i+1}/{n}] pred={pred} gt={gt} resp='{response}' | "
                  f"ACC_so_far={acc_so_far:.3f} invalid={invalid_count} | "
                  f"elapsed={elapsed:.1f}s eta={eta:.0f}s")

    # Compute metrics
    preds_arr = np.array(preds)
    gts_arr = np.array(gts)
    valid_mask = preds_arr > 0
    valid_preds = preds_arr[valid_mask]
    valid_gts = gts_arr[valid_mask]

    metrics_all = compute_metrics(preds_arr.clip(1, 10), gts_arr)
    metrics_valid = compute_metrics(valid_preds, valid_gts) if len(valid_preds) > 0 else {}
    per_count = compute_per_count_metrics(preds_arr.clip(1, 10), gts_arr)

    print(f"\n=== VLM Multi-view Results ===")
    print(f"Total samples: {n}")
    print(f"Valid predictions: {valid_mask.sum()} ({valid_mask.mean()*100:.1f}%)")
    print(f"Invalid predictions: {invalid_count}")
    print(f"\nAll predictions (invalid clipped):")
    print(f"  ACC={metrics_all['ACC']:.3f}  MAE={metrics_all['MAE']:.3f}  OBO={metrics_all['OBO']:.3f}")
    if metrics_valid:
        print(f"\nValid predictions only:")
        print(f"  ACC={metrics_valid['ACC']:.3f}  MAE={metrics_valid['MAE']:.3f}  OBO={metrics_valid['OBO']:.3f}")

    # Save results
    results = {
        "model": args.model,
        "dataset_size": n,
        "valid_predictions": int(valid_mask.sum()),
        "invalid_predictions": invalid_count,
        "prompt": args.prompt,
        "input": args.input,
        "img_size": args.img_size,
        "overall_all": metrics_all,
        "overall_valid": metrics_valid,
        "per_count": per_count,
        "avg_time_per_sample": float(np.mean(timings)),
        "total_time": float(sum(timings)),
        "sample_predictions": [
            {
                "sample_id": sid,
                "profile": sample_profile_id(sample),
                "ground_truth": int(gt),
                "prediction": int(pred),
                "response": resp,
                "correct": int(pred) == int(gt),
            }
            for sample, sid, gt, pred, resp in zip(
                samples, [s["sample_id"] for s in samples], gts, preds, responses
            )
        ],
    }

    with open(output_dir / "vlm_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_dir / 'vlm_results.json'}")

    summary = {
        "method": f"{args.model} {args.input}",
        "ACC": metrics_all["ACC"],
        "MAE": metrics_all["MAE"],
        "OBO": metrics_all["OBO"],
        "valid_pct": float(valid_mask.mean()),
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
