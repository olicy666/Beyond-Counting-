"""Evaluate counting baselines on BoolGeom dataset.

Baselines:
1. Random: uniform random guess 1-10
2. Mode: always predict most common count
3. Clustering (DBSCAN): count connected components in point cloud
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

try:
    from sklearn.cluster import DBSCAN
except ModuleNotFoundError:  # pragma: no cover - depends on local environment
    DBSCAN = None

from csg_sampling import estimate_surface_components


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


def load_ply_points(ply_path: str) -> np.ndarray:
    """Load points from ASCII PLY file."""
    verts = []
    with open(ply_path) as f:
        in_data = False
        for line in f:
            if in_data:
                parts = line.strip().split()
                if len(parts) >= 3:
                    verts.append([float(parts[0]), float(parts[1]), float(parts[2])])
            elif line.startswith("end_header"):
                in_data = True
    return np.array(verts, dtype=np.float32)


def baseline_random(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(1, 11, size=n)


def baseline_mode(n: int) -> np.ndarray:
    return np.full(n, 6, dtype=int)


def baseline_dbscan(points: np.ndarray, eps: float = 0.3, min_samples: int = 10) -> int:
    """Count clusters via DBSCAN."""
    if DBSCAN is None:
        return estimate_surface_components(points, eps=eps, min_samples=min_samples)

    if len(points) > 2000:
        idx = np.random.choice(len(points), 2000, replace=False)
        pts = points[idx]
    else:
        pts = points

    centroid = pts.mean(axis=0)
    pts_centered = pts - centroid
    scale = np.linalg.norm(pts_centered, axis=1).max()
    if scale > 0:
        pts_centered /= scale

    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(pts_centered)
    labels = clustering.labels_
    n_clusters = len(set(labels) - {-1})
    return max(1, n_clusters)


def baseline_dbscan_multi_eps(points: np.ndarray) -> int:
    """Try multiple eps values and take median."""
    counts = []
    for eps in [0.15, 0.2, 0.25, 0.3, 0.4]:
        counts.append(baseline_dbscan(points, eps=eps, min_samples=8))
    return int(np.median(counts))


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
        results[count] = {
            "n": int(mask.sum()),
            "ACC": float((p == g).mean()),
            "MAE": float(np.abs(p - g).mean()),
            "OBO": float((np.abs(p - g) <= 1).mean()),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate counting baselines")
    parser.add_argument("--dataset", default="data/boolgeom-v1",
                        help="Path to BoolGeom dataset directory")
    parser.add_argument("--output", default="results/baselines",
                        help="Output directory for results")
    parser.add_argument("--point-cloud-input", default="point_cloud",
                        choices=["point_cloud", "point_cloud_perturbed"],
                        help="Point-cloud artifact used by point-based baselines")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_index = load_dataset_index(str(dataset_dir))
    samples = dataset_index["samples"]
    n = len(samples)
    print(f"Loaded {n} samples")

    gts = np.array([sample_target_count(s) for s in samples])
    rng = np.random.default_rng(42)

    print("Loading point clouds...")
    all_points = []
    for s in samples:
        ply_path = sample_point_cloud_path(dataset_dir, dataset_index, s, args.point_cloud_input)
        pts = load_ply_points(str(ply_path))
        all_points.append(pts)
    print(f"Loaded {len(all_points)} point clouds")

    # Random baseline
    preds_random = baseline_random(rng, n)
    metrics_random = compute_metrics(preds_random, gts)
    per_count_random = compute_per_count_metrics(preds_random, gts)
    print(f"\n=== Random ===")
    print(f"  ACC={metrics_random['ACC']:.3f}  MAE={metrics_random['MAE']:.3f}  OBO={metrics_random['OBO']:.3f}")

    # Mode baseline
    preds_mode = baseline_mode(n)
    metrics_mode = compute_metrics(preds_mode, gts)
    print(f"\n=== Mode (always 6) ===")
    print(f"  ACC={metrics_mode['ACC']:.3f}  MAE={metrics_mode['MAE']:.3f}  OBO={metrics_mode['OBO']:.3f}")

    # DBSCAN baseline
    print("\nRunning DBSCAN baseline...")
    preds_dbscan = np.array([baseline_dbscan(pts) for pts in all_points])
    metrics_dbscan = compute_metrics(preds_dbscan, gts)
    per_count_dbscan = compute_per_count_metrics(preds_dbscan, gts)
    print(f"\n=== DBSCAN (eps=0.3) ===")
    print(f"  ACC={metrics_dbscan['ACC']:.3f}  MAE={metrics_dbscan['MAE']:.3f}  OBO={metrics_dbscan['OBO']:.3f}")

    # DBSCAN multi-eps baseline
    print("\nRunning DBSCAN multi-eps baseline...")
    preds_multi = np.array([baseline_dbscan_multi_eps(pts) for pts in all_points])
    metrics_multi = compute_metrics(preds_multi, gts)
    per_count_multi = compute_per_count_metrics(preds_multi, gts)
    print(f"\n=== DBSCAN multi-eps ===")
    print(f"  ACC={metrics_multi['ACC']:.3f}  MAE={metrics_multi['MAE']:.3f}  OBO={metrics_multi['OBO']:.3f}")

    # Save results
    results = {
        "dataset_size": n,
        "point_cloud_input": args.point_cloud_input,
        "baselines": {
            "random": {"overall": metrics_random, "per_count": per_count_random},
            "mode": {"overall": metrics_mode},
            "dbscan_eps03": {"overall": metrics_dbscan, "per_count": per_count_dbscan},
            "dbscan_multi_eps": {"overall": metrics_multi, "per_count": per_count_multi},
        }
    }
    with open(output_dir / "baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_dir / 'baseline_results.json'}")


if __name__ == "__main__":
    main()
