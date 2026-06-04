"""Render quick inspection images for generated Boolean Geometry point clouds."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MPL_CACHE = REPO_ROOT / ".matplotlib_cache"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))
os.environ.setdefault("XDG_CACHE_HOME", str(MPL_CACHE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from multiview_renderer import create_multiview_grid, load_ply_with_attributes, render_multiview  # noqa: E402


def read_ply_vertices(path: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Read ASCII PLY vertex properties used by this project."""
    with path.open("r", encoding="utf-8") as f:
        vertex_count = None
        properties: List[str] = []
        in_vertex = False
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"invalid PLY header: {path}")
            line = line.strip()
            if line.startswith("element vertex"):
                vertex_count = int(line.split()[-1])
                in_vertex = True
            elif line.startswith("element ") and not line.startswith("element vertex"):
                in_vertex = False
            elif in_vertex and line.startswith("property"):
                properties.append(line.split()[-1])
            elif line == "end_header":
                break

        if vertex_count is None:
            raise ValueError(f"missing vertex count: {path}")

        rows = []
        for _ in range(vertex_count):
            rows.append(f.readline().split())

    prop_arrays: Dict[str, np.ndarray] = {}
    raw = np.asarray(rows, dtype=object)
    for idx, name in enumerate(properties):
        prop_arrays[name] = raw[:, idx].astype(np.float32)

    xyz = np.stack([prop_arrays["x"], prop_arrays["y"], prop_arrays["z"]], axis=1)
    return xyz.astype(np.float32), prop_arrays


def scatter_colors(points: np.ndarray, props: Dict[str, np.ndarray]) -> np.ndarray | None:
    if {"red", "green", "blue"}.issubset(props):
        rgb = np.stack([props["red"], props["green"], props["blue"]], axis=1)
        return np.clip(rgb / 255.0, 0.0, 1.0)
    return None


def render_scatter(path: Path, output: Path, max_points: int, seed: int) -> None:
    points, props = read_ply_vertices(path)
    colors = scatter_colors(points, props)
    if len(points) > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(points), size=max_points, replace=False)
        points = points[idx]
        if colors is not None:
            colors = colors[idx]

    fig = plt.figure(figsize=(7.2, 7.2), dpi=160)
    ax = fig.add_subplot(111, projection="3d")
    if colors is None:
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=points[:, 2], cmap="viridis",
                   s=0.8, linewidths=0, alpha=0.9)
    else:
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors, s=0.8, linewidths=0, alpha=0.9)
    ax.view_init(elev=23, azim=38)
    ax.set_box_aspect((1, 1, 1))
    center = points.mean(axis=0)
    span = max(float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1])), float(np.ptp(points[:, 2])), 1e-6) * 0.55
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    ax.set_axis_off()
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def render_surface_grid(path: Path, output: Path, img_size: int, point_size: int) -> None:
    points, normals, colors = load_ply_with_attributes(str(path))
    views = render_multiview(
        points, img_size=img_size, point_size=point_size,
        colors=colors,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    create_multiview_grid(views).save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render point-cloud preview PNGs")
    parser.add_argument("--dataset", required=True, help="Dataset root directory")
    parser.add_argument("--samples", nargs="+", required=True,
                        help="Samples as profile/sample_id, e.g. latent/latent_000000")
    parser.add_argument("--out-dir", default=None, help="Preview output directory")
    parser.add_argument("--max-points", type=int, default=14000)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--point-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    dataset = Path(args.dataset)
    out_dir = Path(args.out_dir) if args.out_dir else dataset / "preview_images"
    for sample in args.samples:
        profile, sample_id = sample.split("/", 1)
        ply_path = dataset / profile / f"{sample_id}.ply"
        scatter_out = out_dir / f"{sample_id}_scatter.png"
        surface_out = out_dir / f"{sample_id}_point_surface.png"
        render_scatter(ply_path, scatter_out, args.max_points, args.seed)
        render_surface_grid(ply_path, surface_out, args.img_size, args.point_size)
        print(f"{ply_path} -> {scatter_out}, {surface_out}")


if __name__ == "__main__":
    main()
