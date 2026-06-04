"""Split composite 3view/6view images into individual view images in subdirectories.

For each sample, creates:
  {sample_dir}/3view/view_front.png, view_right.png, view_top.png
  {sample_dir}/6view/view_front.png, view_back.png, view_left.png, view_right.png, view_top.png, view_bottom.png
"""
from __future__ import annotations

import json
from pathlib import Path
from PIL import Image

VIEW_NAMES_3 = ["front", "right", "top"]
VIEW_NAMES_6 = ["front", "back", "left", "right", "top", "bottom"]


def split_3view(img: Image.Image):
    w, h = img.size
    tile_w = w // 3
    return {name: img.crop((i * tile_w, 0, (i + 1) * tile_w, h)) for i, name in enumerate(VIEW_NAMES_3)}


def split_6view(img: Image.Image):
    w, h = img.size
    tile_w = w // 3
    tile_h = h // 2
    positions = [(0, 0), (tile_w, 0), (2 * tile_w, 0),
                 (0, tile_h), (tile_w, tile_h), (2 * tile_w, tile_h)]
    return {name: img.crop((x, y, x + tile_w, y + tile_h)) for name, (x, y) in zip(VIEW_NAMES_6, positions)}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    done = 0
    errors = 0

    for profile in ["visible_control", "union", "intersection", "difference"]:
        profile_subdir = dataset_dir / profile / profile
        if not profile_subdir.is_dir():
            continue
        for sample_dir in sorted(profile_subdir.iterdir()):
            if not sample_dir.is_dir():
                continue

            dir_3view = sample_dir / "3view"
            dir_6view = sample_dir / "6view"
            view_front_3 = dir_3view / "view_front.png"

            if view_front_3.exists():
                done += 1
                continue

            img_6view_path = sample_dir / "image_6view.png"
            img_3view_path = sample_dir / "image_3view.png"

            if img_6view_path.exists():
                img = Image.open(str(img_6view_path))
                views_6 = split_6view(img)
                views_3 = {k: views_6[k] for k in VIEW_NAMES_3 if k in views_6}
                if not views_3:
                    img_3 = Image.open(str(img_3view_path))
                    views_3 = split_3view(img_3)
            elif img_3view_path.exists():
                views_3 = split_3view(Image.open(str(img_3view_path)))
                views_6 = None
            else:
                errors += 1
                continue

            dir_3view.mkdir(exist_ok=True)
            for name, view_img in views_3.items():
                view_img.save(str(dir_3view / f"view_{name}.png"))

            dir_6view.mkdir(exist_ok=True)
            if views_6:
                for name, view_img in views_6.items():
                    view_img.save(str(dir_6view / f"view_{name}.png"))
            else:
                for name, view_img in views_3.items():
                    view_img.save(str(dir_6view / f"view_{name}.png"))

            done += 1
            if done % 500 == 0:
                print(f"  [{done}] processed")

    print(f"Done! {done} samples split, {errors} errors")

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
            meta_path = sample_dir / "meta.json"
            dir_3view = sample_dir / "3view"
            if not meta_path.exists() or not dir_3view.exists():
                continue
            with open(meta_path) as f:
                meta = json.load(f)
            meta["inputs"]["view_images"] = {
                "available": True,
                "format": "png",
                "description": "Individual view images for multi-image API input, organized in 3view/ and 6view/ subdirectories.",
                "views_3view": VIEW_NAMES_3,
                "views_6view": VIEW_NAMES_6,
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

    with open(dataset_dir / "dataset_index.json") as f:
        old_index = json.load(f)

    index = {
        "dataset_name": old_index.get("dataset_name", "BoolGeom-4x1000"),
        "schema_version": "boolgeom_meta_v1",
        "description": old_index.get("description", ""),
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