"""Rebuild dataset_index.json from existing sample directories and add view images."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from multiview_renderer import load_ply_with_attributes, render_multiview, VIEWPOINTS

VIEW_NAMES_3 = ["front", "right", "top"]
VIEW_NAMES_6 = list(VIEWPOINTS.keys())


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--point-size", type=int, default=3)
    parser.add_argument("--skip-views", action="store_true", help="Skip rendering individual view images")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    all_meta = []

    for profile_dir in sorted(dataset_dir.iterdir()):
        if not profile_dir.is_dir() or profile_dir.name == "results":
            continue
        profile_subdir = profile_dir / profile_dir.name
        if not profile_subdir.is_dir():
            continue
        profile_id = profile_dir.name

        for sample_dir in sorted(profile_subdir.iterdir()):
            if not sample_dir.is_dir():
                continue
            meta_path = sample_dir / "meta.json"
            if not meta_path.exists():
                continue

            with open(meta_path) as f:
                meta = json.load(f)
            all_meta.append(meta)

            # Add individual view images
            if not args.skip_views:
                view_front = sample_dir / "view_front.png"
                if not view_front.exists():
                    ply_path = sample_dir / "point_cloud_perturbed.ply"
                    if not ply_path.exists():
                        ply_path = sample_dir / "point_cloud.ply"
                    if ply_path.exists():
                        points, normals, colors = load_ply_with_attributes(str(ply_path))
                        img_size = meta.get("generation", {}).get("img_size", args.img_size)
                        point_size = meta.get("generation", {}).get("point_size", args.point_size)

                        views = render_multiview(
                            points, img_size=img_size, point_size=point_size,
                            views=VIEW_NAMES_6, colors=colors,
                        )
                        for view_name, view_img in views.items():
                            view_img.save(sample_dir / f"view_{view_name}.png")

                        meta["inputs"]["view_images"] = {
                            "available": True,
                            "format": "png",
                            "description": "Individual view images for multi-image API input.",
                            "views": VIEW_NAMES_6,
                        }
                        with open(meta_path, "w") as f:
                            json.dump(meta, f, indent=2)

    counts = {}
    for m in all_meta:
        pid = m["profile"]["id"]
        counts[pid] = counts.get(pid, 0) + 1

    index = {
        "dataset_name": "BoolGeom-4x1000",
        "schema_version": "boolgeom_meta_v1",
        "description": "Rebuilt index from existing sample directories.",
        "profiles": sorted(counts.keys()),
        "total_samples": len(all_meta),
        "samples": all_meta,
    }
    for pid, cnt in sorted(counts.items()):
        print(f"  {pid}: {cnt} samples")

    with open(dataset_dir / "dataset_index.json", "w") as f:
        json.dump(index, f, indent=2)
    print(f"Total: {len(all_meta)} samples")


if __name__ == "__main__":
    main()