"""Evaluate VLM counting on BoolGeom via OpenAI-compatible API (fill-in-the-blank).

Evaluates and analyzes in one run: after API inference, automatically computes all
BoolGeom experiment-plan metrics and prints analysis report.

Checkpoint / Resume:
    Results are incrementally saved to <output_dir>/_checkpoint.jsonl after each
    sample. If the run is interrupted, simply re-run the same command to resume
    from where it left off. Completed samples are skipped automatically.
    Use --restart to ignore the checkpoint and start from scratch.

Usage:
    python src/eval_api.py --config eval_config.json --dataset data/boolgeom-4x1000 --input 3view
    python src/eval_api.py --config eval_config.json --dataset data/boolgeom-4x1000 --input 6view
    python src/eval_api.py --config eval_config.json --dataset data/boolgeom-4x1000 --input 6view --profiles union,difference
    python src/eval_api.py --config eval_config.json --dataset data/boolgeom-4x1000 --input 3view --max-samples 100
    python src/eval_api.py --config eval_config.json --dataset data/boolgeom-4x1000 --input 3view --restart

    # Analyze already-saved results (skip API calls):
    python src/eval_api.py --analyze results/api_gpt-4o_6view/results.json
    python src/eval_api.py --analyze results/api_gpt-4o_3view/results.json results/api_gpt-4o_6view/results.json

Config file (eval_config.json):
    api_key       - Your API key
    base_url      - API base URL (OpenAI-compatible)
    model         - Model name (e.g. gpt-4o, Qwen/Qwen2.5-VL-7B-Instruct)
    max_concurrent - Max parallel requests (default 8)
    max_retries   - Max retries per request (default 5)
    retry_delay   - Seconds between retries (default 2)
    temperature   - Sampling temperature (default 0.0)
    max_tokens    - Max tokens in response (default 64)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    from openai import AsyncOpenAI
except ImportError:
    print("Please install openai: pip install openai>=1.0")
    raise

INPUT_MODES = {
    "3view": "image_3view",
    "6view": "image_6view",
}

ALL_PROFILES = ["visible_control", "union", "intersection", "difference"]
PROFILE_SHORT = {
    "visible_control": "Visible",
    "union": "Union",
    "intersection": "Intersect",
    "difference": "Difference",
}


# ─── Helpers ───────────────────────────────────────────────────

def load_config(config_path: str) -> Dict:
    with open(config_path) as f:
        return json.load(f)


def load_dataset_index(dataset_dir: str) -> Dict:
    with open(Path(dataset_dir) / "dataset_index.json") as f:
        return json.load(f)


def image_to_data_url(image_path: str) -> str:
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    ext = Path(image_path).suffix.lower()
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(ext, "image/png")
    return f"data:{mime};base64,{b64}"


def parse_count(response: str) -> int:
    if not response or not response.strip():
        return -1
    # Priority 1: explicit "Answer: X" pattern
    answer_matches = list(re.finditer(r'[Aa]nswer\s*[:：]\s*(\d+)', response))
    if answer_matches:
        return int(answer_matches[-1].group(1))
    # Priority 2: patterns like "Total count: X" or "Number of primitives: X"
    keyword_match = re.search(r'(?:total\s+count|number\s+of\s+primitives?|final\s+count|result)\s*[:：=]?\s*(\d+)', response, re.IGNORECASE)
    if keyword_match:
        return int(keyword_match.group(1))
    # Priority 3: last non-empty line's number(s)
    lines = response.strip().split('\n')
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        line_nums = re.findall(r'\b(\d+)\b', line)
        if line_nums:
            return int(line_nums[-1])
    # Priority 4: last number in entire response
    numbers = re.findall(r'\b(\d+)\b', response)
    if numbers:
        return int(numbers[-1])
    return -1
    answer_match = re.search(r'(?:answer|total|count|result|number\s+of\s+primitives?)\s*[:：=]?\s*(\d+)', response, re.IGNORECASE)
    if answer_match:
        return int(answer_match.group(1))
    lines = response.strip().split('\n')
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        line_nums = re.findall(r'\b(\d+)\b', line)
        if line_nums:
            return int(line_nums[-1])
    numbers = re.findall(r'\b(\d+)\b', response)
    if numbers:
        return int(numbers[-1])
    return -1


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


# ─── Metrics ──────────────────────────────────────────────────

def compute_basic_metrics(preds: np.ndarray, gts: np.ndarray) -> Dict:
    acc = float((preds == gts).mean())
    mae = float(np.abs(preds - gts).mean())
    rmse = float(np.sqrt(np.mean((preds - gts) ** 2)))
    obo = float((np.abs(preds - gts) <= 1).mean())
    bias = float((preds - gts).mean())
    return {"ACC": acc, "MAE": mae, "RMSE": rmse, "OBO": obo, "Bias": bias}


def compute_boolgeom_metrics(preds_list, gts_list, vis_list, gap_list, profiles_list) -> Dict:
    preds = np.array(preds_list)
    gts = np.array(gts_list)
    vis = np.array(vis_list)
    gaps = np.array(gap_list)
    bool_mask = np.array([p != "visible_control" for p in profiles_list])

    overall = compute_basic_metrics(preds, gts)

    per_profile = {}
    for profile in ALL_PROFILES:
        mask = np.array([p == profile for p in profiles_list])
        if mask.sum() == 0:
            continue
        p, g, v = preds[mask], gts[mask], vis[mask]
        m = compute_basic_metrics(p, g)
        m["n"] = int(mask.sum())
        m["collapse_rate"] = float(np.mean(p == v)) if mask.sum() > 0 else 0.0
        if profile == "difference":
            dp = preds[mask]
            dg = gts[mask]
            dv = vis[mask]
            under = dp < dg
            m["subtractive_miss_rate"] = float(under.mean()) if under.sum() > 0 else 0.0
            strict = (dp == dv) & (dg != dv)
            m["strict_collapse_rate"] = float(strict.mean())
            if under.sum() > 0:
                m["mean_undercount"] = float(np.mean(dg[under] - dp[under]))
            else:
                m["mean_undercount"] = 0.0
        per_profile[profile] = m

    bool_preds = preds[bool_mask]
    bool_gts = gts[bool_mask]
    bool_vis = vis[bool_mask]
    boolean_metrics = compute_basic_metrics(bool_preds, bool_gts) if bool_mask.sum() > 0 else {}
    visible_acc = per_profile.get("visible_control", {}).get("ACC", 0.0)
    boolean_acc = boolean_metrics.get("ACC", 0.0)
    boolean_drop = visible_acc - boolean_acc if bool_mask.sum() > 0 else 0.0

    bool_err_mask = bool_mask & (preds != gts) & (preds > 0)
    if bool_err_mask.sum() > 0:
        et_counts = Counter()
        for i in range(len(preds)):
            if bool_err_mask[i]:
                et = classify_error_type(int(preds[i]), int(gts[i]), int(vis[i]))
                if et != "correct":
                    et_counts[et] += 1
        et_total = sum(et_counts.values())
        error_decomposition = {k: {"count": v, "rate": v / et_total} for k, v in et_counts.items()}
    else:
        error_decomposition = {}

    gap_metrics = {}
    for g_val in sorted(set(gaps)):
        mask = gaps == g_val
        if mask.sum() == 0:
            continue
        p, g, v = preds[mask], gts[mask], vis[mask]
        m = compute_basic_metrics(p, g)
        m["n"] = int(mask.sum())
        m["collapse_rate"] = float(np.mean(p == v))
        gap_metrics[f"gap_{int(g_val)}"] = m

    high_gap_mask = gaps >= 2
    high_gap_metrics = compute_basic_metrics(preds[high_gap_mask], gts[high_gap_mask]) if high_gap_mask.sum() > 0 else {}
    high_gap_metrics["n"] = int(high_gap_mask.sum())

    per_count = {}
    for cnt in sorted(set(gts)):
        mask = gts == cnt
        if mask.sum() == 0:
            continue
        p, g, v = preds[mask], gts[mask], vis[mask]
        m = compute_basic_metrics(p, g)
        m["n"] = int(mask.sum())
        m["collapse_rate"] = float(np.mean(p == v))
        per_count[str(int(cnt))] = m

    return {
        "overall": overall,
        "per_profile": per_profile,
        "boolean_avg": boolean_metrics,
        "boolean_drop": float(boolean_drop),
        "collapse_rate": float(np.mean(preds == vis)),
        "boolean_collapse_rate": float(np.mean(bool_preds == bool_vis)) if bool_mask.sum() > 0 else 0.0,
        "error_decomposition": error_decomposition,
        "per_gap": gap_metrics,
        "high_gap": high_gap_metrics,
        "per_count": per_count,
    }


# ─── API Inference ─────────────────────────────────────────────

async def call_api(client, model, prompt, image_data_urls, image_labels, max_retries, retry_delay, temperature, max_tokens) -> Tuple[str, Dict]:
    content_parts = []
    for url, label in zip(image_data_urls, image_labels):
        content_parts.append({"type": "text", "text": f"[{label}]"})
        content_parts.append({"type": "image_url", "image_url": {"url": url}})
    content_parts.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content_parts}]
    last_error = None
    for attempt in range(max_retries):
        try:
            create_kwargs = dict(model=model, messages=messages)
            if temperature is not None and temperature > 0:
                create_kwargs["temperature"] = temperature
            create_kwargs["max_completion_tokens"] = max_tokens
            if any(kw in model.lower() for kw in ["mimo", "o1", "o3", "o4"]):
                create_kwargs["reasoning_effort"] = "low"
            resp = await client.chat.completions.create(**create_kwargs)
            msg = resp.choices[0].message
            content = msg.content if msg.content else ""
            if not content.strip() and hasattr(msg, 'reasoning_content') and msg.reasoning_content:
                content = msg.reasoning_content
            content = content.strip()
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens if resp.usage else None,
                "completion_tokens": resp.usage.completion_tokens if resp.usage else None,
                "total_tokens": resp.usage.total_tokens if resp.usage else None,
            }
            return content, usage
        except Exception as e:
            last_error = e
            await asyncio.sleep(retry_delay * (attempt + 1))
    raise RuntimeError(f"All {max_retries} retries failed: {last_error}")


VIEW_LABELS_3 = ["Front view", "Right view", "Top view"]
VIEW_LABELS_6 = ["Front view", "Back view", "Left view", "Right view", "Top view", "Bottom view"]

DEFAULT_PROFILE_PROMPTS = {
    "visible_control": (
        "The above images show the same 3D shape from different viewing angles. "
        "This shape is composed of several basic primitive solids (spheres, boxes, cylinders, or cones) "
        "that are placed separately without any Boolean operations — every primitive is directly visible. "
        "Simply count how many distinct primitive solids you can see. "
        "At the end of your response, write your final answer on a separate line in the format: Answer: X"
    ),
    "union": (
        "The above images show the same 3D shape from different viewing angles. "
        "This shape was constructed by UNIONING (merging) several basic primitive solids such as spheres, boxes, cylinders, and cones. "
        "When primitives are unioned, they merge into a single connected surface, so multiple overlapping primitives may look like one object. "
        "Your task is to count the TOTAL number of primitive solids that were used, including those whose surfaces overlap and are no longer distinguishable. "
        "Look for clues like surface curvature changes, unusual bulges, or seams that suggest overlapping primitives. "
        "At the end of your response, write your final answer on a separate line in the format: Answer: X"
    ),
    "intersection": (
        "The above images show the same 3D shape from different viewing angles. "
        "This shape was constructed by INTERSECTING several basic primitive solids such as spheres, boxes, cylinders, and cones. "
        "The intersection keeps only the region common to ALL primitives, so the visible shape is only a fraction of each original primitive. "
        "Your task is to count the TOTAL number of primitive solids that were used, including those that were clipped away. "
        "Look for clues like sharp edges, flat faces in unexpected orientations, or curvature transitions that suggest where one primitive was cut by another. "
        "At the end of your response, write your final answer on a separate line in the format: Answer: X"
    ),
    "difference": (
        "The above images show the same 3D shape from different viewing angles. "
        "This shape was constructed by SUBTRACTING (carving out) some primitive solids from a base primitive using Boolean difference operations. "
        "The subtractive primitives are completely removed and invisible, but they leave behind cavities, holes, or indentations on the surface. "
        "Your task is to count the TOTAL number of primitive solids, including BOTH the base primitive(s) AND the subtractive cutters that were removed. "
        "Look for clues like holes, concave dents, or carved-out regions that indicate a hidden subtractive primitive. "
        "At the end of your response, write your final answer on a separate line in the format: Answer: X"
    ),
}


def get_view_images(sample, image_key_str, dataset_dir):
    sample_id = sample["sample_id"]
    profile = sample["profile"]["id"]
    sample_dir = dataset_dir / profile / profile / sample_id
    if image_key_str == "image_3view":
        subdir = sample_dir / "3view"
        view_files = ["view_front.png", "view_right.png", "view_top.png"]
        view_labels = VIEW_LABELS_3
    else:
        subdir = sample_dir / "6view"
        view_files = ["view_front.png", "view_back.png", "view_left.png", "view_right.png", "view_top.png", "view_bottom.png"]
        view_labels = VIEW_LABELS_6
    urls = []
    labels = []
    for vf, vl in zip(view_files, view_labels):
        p = subdir / vf
        if p.exists():
            urls.append(image_to_data_url(str(p)))
            labels.append(vl)
    if not urls:
        p = sample_dir / f"{image_key_str}.png"
        if p.exists():
            from PIL import Image as _Image
            import io as _io
            img = _Image.open(str(p))
            w, h = img.size
            if image_key_str == "image_3view":
                tile_w = w // 3
                all_labels = VIEW_LABELS_3
                tiles = [img.crop((i * tile_w, 0, (i + 1) * tile_w, h)) for i in range(3)]
            else:
                tile_w = w // 3
                tile_h = h // 2
                positions = [(0, 0), (tile_w, 0), (2 * tile_w, 0),
                             (0, tile_h), (tile_w, tile_h), (2 * tile_w, tile_h)]
                tiles = [img.crop((x, y, x + tile_w, y + tile_h)) for x, y in positions]
                all_labels = VIEW_LABELS_6
            for tile, vl in zip(tiles, all_labels):
                buf = _io.BytesIO()
                tile.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                urls.append(f"data:image/png;base64,{b64}")
                labels.append(vl)
        else:
            return [], []
    return urls, labels


def _make_sample_key(sample) -> str:
    return f"{sample['profile']['id']}::{sample['sample_id']}"


def load_checkpoint(output_dir: Path) -> Dict[str, Dict]:
    ckpt_path = output_dir / "_checkpoint.jsonl"
    done = {}
    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                key = f"{r['profile']}::{r['sample_id']}"
                done[key] = r
        print(f"  Loaded checkpoint: {len(done)} samples already completed")
    return done


def append_checkpoint(output_dir: Path, result: Dict):
    ckpt_path = output_dir / "_checkpoint.jsonl"
    with open(ckpt_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


async def evaluate(client, config, samples, dataset_dir, image_key, semaphore, output_dir=None, existing_results=None) -> List[Dict]:
    base_prompt = config.get("prompt", "")
    profile_prompts = config.get("profile_prompts", {})
    model = config["model"]
    max_retries = config.get("max_retries", 5)
    retry_delay = config.get("retry_delay", 2)
    temperature = config.get("temperature", 0.0)
    max_tokens = config.get("max_tokens", 64)

    done_keys = set()
    results = []
    if existing_results:
        for r in existing_results:
            key = f"{r['profile']}::{r['sample_id']}"
            done_keys.add(key)
            results.append(r)

    pending = [s for s in samples if _make_sample_key(s) not in done_keys]
    skipped = len(samples) - len(pending)
    if skipped > 0:
        print(f"  Resuming: skipping {skipped} already-completed samples, {len(pending)} remaining")

    def get_prompt(profile_id: str) -> str:
        if profile_id in profile_prompts:
            return profile_prompts[profile_id]
        if base_prompt:
            return base_prompt
        return DEFAULT_PROFILE_PROMPTS.get(profile_id, base_prompt)

    async def eval_one(idx, sample):
        profile = sample["profile"]["id"]
        prompt = get_prompt(profile)
        sample_id = sample["sample_id"]
        y = sample["targets"]["latent_primitive_count"]
        v = sample["targets"]["visible_component_count"]
        g = sample["targets"]["surface_cause_gap"]
        data_urls, labels = get_view_images(sample, image_key, dataset_dir)
        if not data_urls:
            image_path = dataset_dir / profile / profile / sample_id / f"{image_key}.png"
            return {"sample_id": sample_id, "profile": profile, "ground_truth": y,
                    "visible_count": v, "surface_cause_gap": g, "is_boolean": sample["profile"]["is_boolean"],
                    "prediction": -1, "response": "", "correct": False, "error_type": "invalid",
                    "error": f"Image not found: {image_path}", "usage": {}}
        async with semaphore:
            t0 = time.time()
            response, usage = await call_api(client, model, prompt, data_urls, labels, max_retries, retry_delay, temperature, max_tokens)
            elapsed = time.time() - t0
        pred = parse_count(response)
        etype = "invalid" if pred < 0 else classify_error_type(pred, y, v)
        return {"sample_id": sample_id, "profile": profile, "ground_truth": y,
                "visible_count": v, "surface_cause_gap": g, "is_boolean": sample["profile"]["is_boolean"],
                "prediction": pred, "response": response, "correct": pred == y,
                "error_type": etype, "elapsed": round(elapsed, 3), "error": None, "usage": usage,
                "prompt_used": prompt}

    tasks = [eval_one(i, s) for i, s in enumerate(pending)]
    completed = 0
    total = len(tasks)
    for coro in asyncio.as_completed(tasks):
        result = await coro
        results.append(result)
        completed += 1
        if output_dir is not None:
            append_checkpoint(output_dir, result)
        if completed % 50 == 0 or completed == total:
            valid = [r for r in results if r["error"] is None and r["prediction"] > 0]
            acc_so_far = sum(r["correct"] for r in valid) / len(valid) if valid else 0
            print(f"  [{len(done_keys) + completed}/{len(done_keys) + total}] ACC_so_far={acc_so_far:.3f}")
    results.sort(key=lambda r: (ALL_PROFILES.index(r["profile"]) if r["profile"] in ALL_PROFILES else 99, r["sample_id"]))
    return results


# ─── Analysis Report ──────────────────────────────────────────

def build_analysis_report(data: Dict) -> str:
    samples = data["sample_predictions"]
    preds = np.array([s["prediction"] for s in samples])
    gts = np.array([s["ground_truth"] for s in samples])
    vis = np.array([s["visible_count"] for s in samples])
    gaps = np.array([s["surface_cause_gap"] for s in samples])
    profiles = [s["profile"] for s in samples]
    valid = preds > 0
    model = data.get("model", "?")
    inp = data.get("input", "?")

    L = []
    L.append(f"\n{'#'*80}")
    L.append(f"# BoolGeom Analysis Report: {model} | {inp}")
    L.append(f"# Samples: {len(samples)} (valid: {valid.sum()}, invalid: {(~valid).sum()})")
    L.append(f"{'#'*80}")

    # ── Table 1: Main Results ──
    L.append(f"\n{'='*95}")
    L.append(f"Table 1: Main Results")
    L.append(f"{'='*95}")
    L.append(f"{'Profile':<20s} {'n':>5s} {'ACC':>7s} {'MAE':>7s} {'RMSE':>7s} {'OBO':>7s} {'Bias':>7s} {'Collapse':>9s} {'BoolDrop':>9s}")
    L.append("-" * 95)

    vis_acc = None
    for profile in ALL_PROFILES:
        mask = np.array([p == profile for p in profiles]) & valid
        if mask.sum() == 0:
            continue
        p, g, v = preds[mask], gts[mask], vis[mask]
        m = {"n": int(mask.sum()), "ACC": (p==g).mean(), "MAE": np.abs(p-g).mean(),
             "RMSE": np.sqrt(np.mean((p-g)**2)), "OBO": (np.abs(p-g)<=1).mean(),
             "Bias": (p-g).mean(), "Collapse": (p==v).mean()}
        if profile == "visible_control":
            vis_acc = m["ACC"]
        sname = PROFILE_SHORT.get(profile, profile)
        L.append(f"{sname:<20s} {m['n']:5d} {m['ACC']:7.3f} {m['MAE']:7.3f} {m['RMSE']:7.3f} {m['OBO']:7.3f} {m['Bias']:7.3f} {m['Collapse']:9.3f} {'':>9s}")

    bool_mask = np.array([p != "visible_control" for p in profiles]) & valid
    if bool_mask.sum() > 0:
        bp, bg, bv = preds[bool_mask], gts[bool_mask], vis[bool_mask]
        bm = {"ACC": (bp==bg).mean(), "MAE": np.abs(bp-bg).mean(),
              "RMSE": np.sqrt(np.mean((bp-bg)**2)), "OBO": (np.abs(bp-bg)<=1).mean(),
              "Bias": (bp-bg).mean(), "Collapse": (bp==bv).mean()}
        bd = vis_acc - bm["ACC"] if vis_acc is not None else 0.0
        L.append(f"{'Boolean avg':<20s} {int(bool_mask.sum()):5d} {bm['ACC']:7.3f} {bm['MAE']:7.3f} {bm['RMSE']:7.3f} {bm['OBO']:7.3f} {bm['Bias']:7.3f} {bm['Collapse']:9.3f} {bd:+9.3f}")

    ovr_m = {"ACC": (preds[valid]==gts[valid]).mean(), "MAE": np.abs(preds[valid]-gts[valid]).mean(),
             "RMSE": np.sqrt(np.mean((preds[valid]-gts[valid])**2)),
             "OBO": (np.abs(preds[valid]-gts[valid])<=1).mean(), "Bias": (preds[valid]-gts[valid]).mean()}
    L.append(f"{'Overall':<20s} {int(valid.sum()):5d} {ovr_m['ACC']:7.3f} {ovr_m['MAE']:7.3f} {ovr_m['RMSE']:7.3f} {ovr_m['OBO']:7.3f} {ovr_m['Bias']:7.3f}")

    # ── Figure 2: Surface-Cause Gap Curve ──
    L.append(f"\n{'='*70}")
    L.append(f"Figure 2: Surface-Cause Gap Curve")
    L.append(f"{'='*70}")
    L.append(f"{'Gap':>5s} {'n':>5s} {'ACC':>7s} {'MAE':>7s} {'Collapse':>10s} {'Bias':>7s}")
    L.append("-" * 70)
    for g_val in sorted(set(gaps)):
        mask = (gaps == g_val) & valid
        if mask.sum() == 0:
            continue
        p, g, v = preds[mask], gts[mask], vis[mask]
        L.append(f"{int(g_val):5d} {int(mask.sum()):5d} {(p==g).mean():7.3f} {np.abs(p-g).mean():7.3f} {(p==v).mean():10.3f} {(p-g).mean():7.3f}")
    hg = (gaps >= 2) & valid
    if hg.sum() > 0:
        L.append(f"{'≥2':>5s} {int(hg.sum()):5d} {(preds[hg]==gts[hg]).mean():7.3f} {np.abs(preds[hg]-gts[hg]).mean():7.3f} {(preds[hg]==vis[hg]).mean():10.3f} {(preds[hg]-gts[hg]).mean():7.3f}")

    # ── Table 3: Error Type Decomposition ──
    L.append(f"\n{'='*65}")
    L.append(f"Table 3: Error Type Decomposition (Boolean errors)")
    L.append(f"{'='*65}")
    bool_err = [i for i in range(len(samples)) if profiles[i] != "visible_control" and valid[i] and preds[i] != gts[i]]
    if bool_err:
        et_counter = Counter()
        for i in bool_err:
            et = classify_error_type(int(preds[i]), int(gts[i]), int(vis[i]))
            if et != "correct":
                et_counter[et] += 1
        total_err = sum(et_counter.values())
        L.append(f"  Boolean error samples: {len(bool_err)}")
        L.append(f"  P(error type | p != y, Boolean):")
        for etype in ["visible_collapse", "near_miss", "undercount", "overcount"]:
            cnt = et_counter.get(etype, 0)
            L.append(f"    {etype:<20s}: {cnt:4d} ({cnt/total_err:.1%})" if total_err else f"    {etype:<20s}:    0 (0.0%)")
        dominant = et_counter.most_common(1)[0][0] if et_counter else "none"
        L.append(f"  Dominant error: {dominant}")

        for profile in ["union", "intersection", "difference"]:
            prof_idx = [i for i in range(len(samples)) if profiles[i] == profile and valid[i] and preds[i] != gts[i]]
            if not prof_idx:
                continue
            pet = Counter()
            for i in prof_idx:
                et = classify_error_type(int(preds[i]), int(gts[i]), int(vis[i]))
                if et != "correct":
                    pet[et] += 1
            pt = sum(pet.values())
            L.append(f"\n  {PROFILE_SHORT[profile]}:")
            for etype in ["visible_collapse", "near_miss", "undercount", "overcount"]:
                cnt = pet.get(etype, 0)
                L.append(f"    {etype:<20s}: {cnt:4d} ({cnt/pt:.1%})" if pt else f"    {etype:<20s}:    0 (0.0%)")
    else:
        L.append("  No Boolean errors found.")

    # ── Difference Deep Dive ──
    L.append(f"\n{'='*60}")
    L.append(f"Difference Profile Deep Dive")
    L.append(f"{'='*60}")
    diff_mask = np.array([p == "difference" for p in profiles]) & valid
    if diff_mask.sum() > 0:
        dp, dg, dv = preds[diff_mask], gts[diff_mask], vis[diff_mask]
        L.append(f"  n={int(diff_mask.sum())}")
        L.append(f"  ACC={(dp==dg).mean():.3f}  MAE={np.abs(dp-dg).mean():.3f}")
        L.append(f"  Collapse (p=v): {(dp==dv).mean():.3f}")
        strict = (dp == dv) & (dg != dv)
        L.append(f"  Strict Collapse (p=v & y!=v): {strict.mean():.3f}")
        under = dp < dg
        L.append(f"  Subtractive Miss Rate (p<y): {under.mean():.3f}")
        if under.sum() > 0:
            L.append(f"  Mean Undercount: {(dg[under] - dp[under]).mean():.3f}")

    # ── Per-Count Breakdown ──
    L.append(f"\n{'='*70}")
    L.append(f"Supplementary: Per-Count Metrics")
    L.append(f"{'='*70}")
    L.append(f"{'Count':>5s} {'n':>5s} {'ACC':>7s} {'MAE':>7s} {'RMSE':>7s} {'OBO':>7s} {'Bias':>7s} {'Collapse':>9s}")
    L.append("-" * 70)
    for cnt in sorted(set(gts[valid])):
        mask = (gts == cnt) & valid
        if mask.sum() == 0:
            continue
        p, g, v = preds[mask], gts[mask], vis[mask]
        L.append(f"{int(cnt):5d} {int(mask.sum()):5d} {(p==g).mean():7.3f} {np.abs(p-g).mean():7.3f} {np.sqrt(np.mean((p-g)**2)):7.3f} {(np.abs(p-g)<=1).mean():7.3f} {(p-g).mean():7.3f} {(p==v).mean():9.3f}")

    L.append(f"\nPer Profile x Count:")
    for profile in ALL_PROFILES:
        pmask = np.array([p == profile for p in profiles]) & valid
        if pmask.sum() == 0:
            continue
        L.append(f"  {PROFILE_SHORT[profile]}:")
        for cnt in sorted(set(gts[pmask])):
            mask = pmask & (gts == cnt)
            if mask.sum() == 0:
                continue
            p, g, v = preds[mask], gts[mask], vis[mask]
            L.append(f"    count={int(cnt)}: n={int(mask.sum()):4d}  ACC={(p==g).mean():.3f}  MAE={np.abs(p-g).mean():.3f}  Collapse={(p==v).mean():.3f}")

    # ── Confusion Matrix ──
    L.append(f"\nConfusion Matrix (GT x Pred):")
    for profile in ALL_PROFILES:
        pmask = np.array([p == profile for p in profiles]) & valid
        if pmask.sum() == 0:
            continue
        pp, gg = preds[pmask], gts[pmask]
        all_vals = sorted(set(list(gg.astype(int))) | set(list(pp.astype(int))))
        L.append(f"\n  {PROFILE_SHORT[profile]}:")
        header = "  GT\\P  " + "  ".join(f"{v:>3d}" for v in all_vals)
        L.append(header)
        for gv in all_vals:
            row_mask = gg == gv
            row = f"  {gv:>3d}   "
            for pv in all_vals:
                row += f"  {int((pp[row_mask] == pv).sum()):>3d}"
            L.append(row)

    return "\n".join(L)


def build_view_comparison(data_3v: Dict, data_6v: Dict) -> str:
    L = []
    L.append(f"\n{'='*100}")
    L.append(f"Table 4: 3-View vs 6-View Comparison — {data_3v.get('model', '?')}")
    L.append(f"{'='*100}")
    L.append(f"{'Profile':<20s} | {'3v ACC':>7s} {'3v MAE':>7s} {'3v Coll':>8s} | {'6v ACC':>7s} {'6v MAE':>7s} {'6v Coll':>8s} | {'dACC':>6s} {'dMAE':>6s} {'dColl':>6s}")
    L.append("-" * 100)

    for d3, d6, label in [(data_3v, data_6v, None)]:
        for profile in ALL_PROFILES + ["Boolean", "Overall"]:
            def get_m(d, prof):
                ss = [s for s in d["sample_predictions"] if s["prediction"] > 0]
                if prof == "Boolean":
                    ss = [s for s in ss if s["is_boolean"]]
                elif prof == "Overall":
                    pass
                else:
                    ss = [s for s in ss if s["profile"] == prof]
                if not ss:
                    return None
                p = np.array([s["prediction"] for s in ss])
                g = np.array([s["ground_truth"] for s in ss])
                v = np.array([s["visible_count"] for s in ss])
                return {"n": len(ss), "ACC": (p==g).mean(), "MAE": np.abs(p-g).mean(), "Collapse": (p==v).mean()}

            m3 = get_m(data_3v, profile)
            m6 = get_m(data_6v, profile)
            sname = PROFILE_SHORT.get(profile, profile) if profile != "Boolean" else "Boolean avg" if profile != "Overall" else "Overall"
            if m3 and m6:
                dac = m6["ACC"] - m3["ACC"]
                dmae = m3["MAE"] - m6["MAE"]
                dcoll = m3["Collapse"] - m6["Collapse"]
                L.append(f"{sname:<20s} | {m3['ACC']:7.3f} {m3['MAE']:7.3f} {m3['Collapse']:8.3f} | {m6['ACC']:7.3f} {m6['MAE']:7.3f} {m6['Collapse']:8.3f} | {dac:+6.3f} {dmae:+6.3f} {dcoll:+6.3f}")
    return "\n".join(L)


# ─── Main ─────────────────────────────────────────────────────

def run_eval(args):
    config = load_config(args.config)
    dataset_dir = Path(args.dataset)
    image_key = INPUT_MODES[args.input]
    model_name = config["model"]
    model_slug = re.sub(r"[^a-zA-Z0-9]", "_", model_name)
    output_dir = Path(args.output) if args.output else Path(f"results/api_{model_slug}_{args.input}")
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_index = load_dataset_index(str(dataset_dir))
    samples = dataset_index["samples"]

    if args.profiles:
        profile_set = set(args.profiles.split(","))
        samples = [s for s in samples if s["profile"]["id"] in profile_set]
    if args.max_samples:
        per_profile = {}
        filtered = []
        for s in samples:
            pid = s["profile"]["id"]
            per_profile.setdefault(pid, 0)
            if per_profile[pid] < args.max_samples:
                filtered.append(s)
                per_profile[pid] += 1
        samples = filtered

    existing_results = None
    if not getattr(args, "restart", False):
        done_map = load_checkpoint(output_dir)
        existing_results = list(done_map.values())

    print(f"Dataset: {dataset_dir}")
    print(f"Model: {model_name}")
    print(f"Input: {args.input} ({image_key})")
    print(f"Samples: {len(samples)}")
    print(f"Output: {output_dir}\n")

    client = AsyncOpenAI(api_key=config["api_key"], base_url=config["base_url"])
    semaphore = asyncio.Semaphore(config.get("max_concurrent", 8))

    t0 = time.time()
    results = asyncio.run(evaluate(client, config, samples, dataset_dir, image_key, semaphore, output_dir=output_dir, existing_results=existing_results))
    total_time = time.time() - t0

    valid_mask = np.array([r["prediction"] > 0 for r in results])
    preds_list = [r["prediction"] for r in results]
    gts_list = [r["ground_truth"] for r in results]
    vis_list = [r["visible_count"] for r in results]
    gap_list = [r["surface_cause_gap"] for r in results]
    profiles_list = [r["profile"] for r in results]

    metrics = compute_boolgeom_metrics(preds_list, gts_list, vis_list, gap_list, profiles_list)

    completion_tokens = [r["usage"]["completion_tokens"] for r in results if r["usage"] and r["usage"].get("completion_tokens") is not None]
    prompt_tokens = [r["usage"]["prompt_tokens"] for r in results if r["usage"] and r["usage"].get("prompt_tokens") is not None]
    response_lengths = [len(r["response"]) for r in results]
    avg_completion_tokens = float(np.mean(completion_tokens)) if completion_tokens else 0
    avg_prompt_tokens = float(np.mean(prompt_tokens)) if prompt_tokens else 0
    avg_response_length = float(np.mean(response_lengths))
    avg_response_length_valid = float(np.mean([len(r["response"]) for r in results if r["prediction"] > 0])) if valid_mask.sum() > 0 else 0

    print(f"\n--- Token Usage ---")
    print(f"  Avg prompt tokens:      {avg_prompt_tokens:.1f}")
    print(f"  Avg completion tokens:   {avg_completion_tokens:.1f}")
    print(f"  Avg response length:    {avg_response_length:.0f} chars")
    print(f"  Avg response (valid):   {avg_response_length_valid:.0f} chars")
    print(f"  Total tokens (approx):  {sum(prompt_tokens) + sum(completion_tokens):,}")

    save_data = {
        "model": model_name, "input": args.input, "image_key": image_key,
        "dataset": str(dataset_dir), "prompt": config.get("prompt", ""),
        "profile_prompts": config.get("profile_prompts", {}),
        "temperature": config.get("temperature", 0.0),
        "total_samples": len(results), "valid_predictions": int(valid_mask.sum()),
        "invalid_predictions": int((~valid_mask).sum()),
        "metrics": metrics, "total_time": round(total_time, 2),
        "avg_time_per_sample": round(total_time / max(len(results), 1), 3),
        "avg_prompt_tokens": avg_prompt_tokens,
        "avg_completion_tokens": avg_completion_tokens,
        "avg_response_length_chars": avg_response_length,
        "avg_response_length_valid_chars": avg_response_length_valid,
        "sample_predictions": results,
    }

    report = build_analysis_report(save_data)

    # Check for 3view counterpart for view comparison
    counterpart_dir = None
    if args.input == "6view":
        counterpart_dir = output_dir.parent / f"api_{model_slug}_3view" / "results.json"
    elif args.input == "3view":
        counterpart_dir = output_dir.parent / f"api_{model_slug}_6view" / "results.json"
    if counterpart_dir and counterpart_dir.exists():
        with open(counterpart_dir) as f:
            counterpart_data = json.load(f)
        if args.input == "6view":
            report += "\n" + build_view_comparison(counterpart_data, save_data)
        else:
            report += "\n" + build_view_comparison(save_data, counterpart_data)

    print(report)

    with open(output_dir / "results.json", "w") as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)
    with open(output_dir / "analysis_report.txt", "w") as f:
        f.write(report)

    # Save raw responses per profile
    for profile in ALL_PROFILES:
        profile_results = [r for r in results if r["profile"] == profile]
        if not profile_results:
            continue
        raw_path = output_dir / f"raw_responses_{profile}.jsonl"
        with open(raw_path, "w", encoding="utf-8") as f:
            for r in profile_results:
                entry = {
                    "sample_id": r["sample_id"],
                    "ground_truth": r["ground_truth"],
                    "visible_count": r["visible_count"],
                    "prediction": r["prediction"],
                    "response": r["response"],
                    "response_length": len(r["response"]),
                    "completion_tokens": r["usage"].get("completion_tokens") if r["usage"] else None,
                    "prompt_tokens": r["usage"].get("prompt_tokens") if r["usage"] else None,
                    "correct": r["correct"],
                    "error_type": r["error_type"],
                }
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"\nResults: {output_dir / 'results.json'}")
    print(f"Report:  {output_dir / 'analysis_report.txt'}")
    print(f"Raw responses per profile saved to: {output_dir}")

    ckpt_path = output_dir / "_checkpoint.jsonl"
    if ckpt_path.exists():
        ckpt_path.unlink()
        print(f"  Checkpoint cleared (run complete)")


def run_analyze(args):
    all_results = []
    for p in args.analyze:
        with open(p) as f:
            all_results.append(json.load(f))

    full_report = ""
    for data in all_results:
        full_report += build_analysis_report(data) + "\n"

    # View comparison
    res_3v = [d for d in all_results if d.get("input") == "3view"]
    res_6v = [d for d in all_results if d.get("input") == "6view"]
    if res_3v and res_6v:
        models_3v = {d["model"]: d for d in res_3v}
        models_6v = {d["model"]: d for d in res_6v}
        for model in sorted(set(models_3v) & set(models_6v)):
            full_report += "\n" + build_view_comparison(models_3v[model], models_6v[model]) + "\n"

    print(full_report)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            f.write(full_report)
        print(f"\nReport saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate & analyze BoolGeom via OpenAI-compatible API")
    parser.add_argument("--config", default="eval_config.json", help="Path to config JSON")
    parser.add_argument("--dataset", default="data/boolgeom-4x1000", help="Dataset directory")
    parser.add_argument("--output", default=None, help="Output directory (default: results/api_{model}_{input})")
    parser.add_argument("--input", choices=["3view", "6view"], default="6view", help="Image input mode")
    parser.add_argument("--profiles", default=None, help="Comma-separated profiles (default: all)")
    parser.add_argument("--max-samples", type=int, default=None, help="Max samples per profile")
    parser.add_argument("--restart", action="store_true", help="Ignore checkpoint and restart from scratch")
    parser.add_argument("--analyze", nargs="+", default=None, help="Analyze existing results.json files (skip API calls)")
    args = parser.parse_args()

    if args.analyze:
        run_analyze(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    main()