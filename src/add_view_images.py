"""Add individual view images to an existing BoolGeom dataset (multiprocess)."""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import numpy as np

from multiview_renderer import load_ply_with_attributes, render_multiview, VIEWPOINTS

VIEW_NAMES_6 = list(VIEWPOINTS.keys())


def render_one_sample(args):
    sample_dir_str, img_size, point_size = args
    sample_dir = Path(sample_dir_str)
    ply_path = sample_dir / "point_cloud_perturbed.ply"
    if not ply_path.exists():
        ply_path = sample_dir / "point_cloud.ply"
    if not ply_path.exists():
        return sample_dir_str, False, "no ply"

    try:
        points, normals, colors = load_ply_with_attributes(str(ply_path))
        views = render_multiview(
            points, img_size=img_size, point_size=point_size,
            views=VIEW_NAMES_6, colors=colors,
        )
        for view_name, view_img in views.items():
            view_img.save(sample_dir / f"view_{view_name}.png")
        return sample_dir_str, True, "ok"
    except Exception as e:
        return sample_dir_str, False, str(e)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--point-size", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    tasks = []

    for profile in ["visible_control", "union", "intersection", "difference"]:
        profile_subdir = dataset_dir / profile / profile
        if not profile_subdir.is_dir():
            continue
        for sample_dir in sorted(profile_subdir.iterdir()):
            if not sample_dir.is_dir():
                continue
            if (sample_dir / "view_front.png").exists():
                continue

            meta_path = sample_dir / "meta.json"
            img_size = args.img_size
            point_size_val = args.point_size
            if meta_path.exists():
                with open(meta_path) as f:
                    meta = json.load(f)
                gen = meta.get("generation", {})
                img_size = gen.get("img_size", img_size)
                point_size_val = gen.get("point_size", point_size_val)

            tasks.append((str(sample_dir), img_size, point_size_val))

    if not tasks:
        print("All samples already have view images.")
        return

    print(f"Rendering {len(tasks)} samples with {args.workers} workers...")
    t0 = time.time()
    done = 0
    errors = 0

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(render_one_sample, t): t for t in tasks}
        for future in as_completed(futures):
            sample_dir_str, success, msg = future.result()
            done += 1
            if not success:
                errors += 1
                print(f"  ERROR: {sample_dir_str}: {msg}")
            if done % 100 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                rate = done / elapsed
                eta = (len(tasks) - done) / rate if rate > 0 else 0
                print(f"  [{done}/{len(tasks)}] {rate:.1f}/s ETA={eta:.0f}s errors={errors}")

    elapsed = time.time() - t0
    print(f"Done! {done} samples in {elapsed:.1f}s ({done/elapsed:.1f}/s), {errors} errors")

    # Update metadata
    print("Updating metadata...")
    updated = 0
    for profile in ["visible_control", "union", "intersection", "difference"]:
        profile_subdir = dataset_dir / profile / profile
        if not profile_subdir.is_dir():
            continue
        for sample_dir in sorted(profile_subdir.iterdir()):
            if not sample_dir.is_dir():
                continue
            view_front = sample_dir / "view_front.png"
            meta_path = sample_dir / "meta.json"
            if not view_front.exists() or not meta_path.exists():
                continue
            with open(meta_path) as f:
                meta = json.load(f)
            meta["inputs"]["view_images"] = {
                "available": True,
                "format": "png",
                "description": "Individual view images for multi-image API input.",
                "views": list(VIEWPOINTS.keys()),
            }
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)
            updated += 1

    print(f"Updated {updated} metadata files.")

    # Rebuild index
    print("Rebuilding dataset index...")
    all_meta = []
    for profile in ["visible_control", "union", "intersection", "difference"]:
        profile_subdir = dataset_dir / profile / profile
        if not profile_subdir.is_dir():
            continue
        for sample_dir in sorted(profile_subdir.iterdir()):
            meta_path = sample_dir / "meta.json"
            if not meta_path.exists():
                continue
            with open(meta_path) as f:
                all_meta.append(json.load(f))

    counts = {}
    for m in all_meta:
        pid = m["profile"]["id"]
        counts[pid] = counts.get(pid, 0) + 1

    index = {
        "dataset_name": "BoolGeom-4x1000",
        "schema_version": "boolgeom_meta_v1",
        "description": "SDF-based Boolean Geometry dataset for probing surface perception versus hidden generative cause inference.",
        "profiles": sorted(counts.keys()),
        "total_samples": len(all_meta),
        "samples": all_meta,
    }
    with open(dataset_dir / "dataset_index.json", "w") as f:
        json.dump(index, f, indent=2)
    for pid, cnt in sorted(counts.items()):
        print(f"  {pid}: {cnt} samples")
    print(f"Total: {len(all_meta)} samples")


if __name__ == "__main__":
    main()