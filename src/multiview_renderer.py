"""Multi-view renderer for 3D CSG point clouds.

Generates orthographic views from 6 standard viewpoints:
front, back, left, right, top, bottom.
"""
from __future__ import annotations

import argparse
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Dict, List, Optional, Tuple


def load_ply_points(ply_path: str) -> np.ndarray:
    """Load points from ASCII PLY file. Returns (N, 3) float array."""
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


def normalize_points(points: np.ndarray) -> np.ndarray:
    """Center and scale points to unit sphere."""
    points = np.asarray(points, dtype=np.float32)
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    if len(points) == 0:
        return np.zeros((1, 3), dtype=np.float32)
    centroid = points.mean(axis=0)
    pts = points - centroid
    scale = np.linalg.norm(pts, axis=1).max()
    if scale > 0:
        pts /= scale
    return pts


def project_orthographic(
    points: np.ndarray,
    view_dir: np.ndarray,
    up: np.ndarray,
    img_size: int = 224,
    point_size: int = 2,
    mode: str = "points",
) -> Image.Image:
    """Project points orthographically onto an image plane."""
    points = np.asarray(points, dtype=np.float32)
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    if len(points) == 0:
        return Image.fromarray(np.ones((img_size, img_size, 3), dtype=np.uint8) * 255)

    view_dir = view_dir / np.linalg.norm(view_dir)
    right = np.cross(view_dir, up)
    right = right / np.linalg.norm(right)
    up_corrected = np.cross(right, view_dir)
    up_corrected = up_corrected / np.linalg.norm(up_corrected)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x = points @ right
        y = points @ up_corrected
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        depth = points @ view_dir
    x = np.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6)
    y = np.nan_to_num(y, nan=0.0, posinf=1e6, neginf=-1e6)
    depth = np.nan_to_num(depth, nan=0.0, posinf=1e6, neginf=-1e6)

    margin = 0.1
    x_min, x_max = x.min() - margin, x.max() + margin
    y_min, y_max = y.min() - margin, y.max() + margin

    x_denom = max(float(x_max - x_min), 1e-8)
    y_denom = max(float(y_max - y_min), 1e-8)
    px = ((x - x_min) / x_denom * (img_size - 1)).astype(np.int32)
    py = ((y - y_min) / y_denom * (img_size - 1)).astype(np.int32)
    py = img_size - 1 - py

    valid = (px >= 0) & (px < img_size) & (py >= 0) & (py < img_size)
    px_v, py_v, depth_v = px[valid], py[valid], depth[valid]

    if mode == "points":
        img = np.ones((img_size, img_size, 3), dtype=np.uint8) * 255
        for dx in range(point_size):
            for dy in range(point_size):
                cx = np.clip(px_v + dx, 0, img_size - 1)
                cy = np.clip(py_v + dy, 0, img_size - 1)
                img[cy, cx] = [30, 30, 30]
        return Image.fromarray(img)

    zbuf = np.full((img_size, img_size), -np.inf, dtype=np.float32)
    # Larger depth means closer for the current view direction convention.
    order = np.argsort(depth_v)
    for idx in order:
        x0, y0, z0 = int(px_v[idx]), int(py_v[idx]), float(depth_v[idx])
        for dx in range(-point_size, point_size + 1):
            for dy in range(-point_size, point_size + 1):
                if dx * dx + dy * dy > point_size * point_size:
                    continue
                cx = x0 + dx
                cy = y0 + dy
                if 0 <= cx < img_size and 0 <= cy < img_size and z0 > zbuf[cy, cx]:
                    zbuf[cy, cx] = z0

    mask = np.isfinite(zbuf)
    if mode == "silhouette":
        img = np.ones((img_size, img_size, 3), dtype=np.uint8) * 255
        img[mask] = [35, 35, 35]
        return Image.fromarray(img)

    img = np.ones((img_size, img_size, 3), dtype=np.uint8) * 255
    if mask.any():
        z = zbuf[mask]
        z_min, z_max = float(z.min()), float(z.max())
        zn = (zbuf - z_min) / max(z_max - z_min, 1e-8)
        if mode == "depth":
            shade = (255 - 205 * zn).clip(35, 255).astype(np.uint8)
            img[mask] = np.stack([shade[mask], shade[mask], shade[mask]], axis=1)
        elif mode == "surface":
            # A restrained single-material look: near surfaces are darker and
            # slightly warmer; far surfaces stay pale.
            shade = (225 - 145 * zn).clip(55, 240)
            r = (shade + 8).clip(0, 255)
            g = (shade + 16).clip(0, 255)
            b = (shade + 22).clip(0, 255)
            img[mask] = np.stack([r[mask], g[mask], b[mask]], axis=1).astype(np.uint8)
        else:
            raise ValueError(f"unknown render mode: {mode}")

    return Image.fromarray(img)


# Standard 6 viewpoints
VIEWPOINTS = {
    "front":  {"view_dir": np.array([0, 0, 1]),  "up": np.array([0, 1, 0])},
    "back":   {"view_dir": np.array([0, 0, -1]), "up": np.array([0, 1, 0])},
    "left":   {"view_dir": np.array([-1, 0, 0]), "up": np.array([0, 1, 0])},
    "right":  {"view_dir": np.array([1, 0, 0]),  "up": np.array([0, 1, 0])},
    "top":    {"view_dir": np.array([0, -1, 0]), "up": np.array([0, 0, 1])},
    "bottom": {"view_dir": np.array([0, 1, 0]),  "up": np.array([0, 0, 1])},
}


def render_multiview(
    points: np.ndarray,
    img_size: int = 224,
    point_size: int = 2,
    views: Optional[List[str]] = None,
    mode: str = "points",
) -> Dict[str, Image.Image]:
    """Render point cloud from multiple viewpoints."""
    pts = normalize_points(points)
    if views is None:
        views = list(VIEWPOINTS.keys())

    result = {}
    for view_name in views:
        vp = VIEWPOINTS[view_name]
        img = project_orthographic(pts, vp["view_dir"], vp["up"], img_size, point_size, mode=mode)
        result[view_name] = img

    return result


def create_multiview_grid(
    views: Dict[str, Image.Image],
    cols: int = 3,
) -> Image.Image:
    """Combine multiple views into a single grid image."""
    imgs = list(views.values())
    names = list(views.keys())
    w, h = imgs[0].size

    rows = (len(imgs) + cols - 1) // cols
    grid = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))

    for i, (img, name) in enumerate(zip(imgs, names)):
        r, c = divmod(i, cols)
        grid.paste(img, (c * w, r * h))

    return grid


def render_sample_multiview(
    ply_path: str,
    output_path: str,
    img_size: int = 224,
    mode: str = "surface",
) -> str:
    """Render a single sample's multi-view grid and save."""
    points = load_ply_points(ply_path)
    views = render_multiview(points, img_size=img_size, mode=mode)
    grid = create_multiview_grid(views)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    grid.save(output_path)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render multi-view images of CSG point clouds")
    parser.add_argument("--ply", required=True, help="Path to PLY file")
    parser.add_argument("--output", default="multiview_test.png", help="Output image path")
    parser.add_argument("--size", type=int, default=224, help="Image size per view")
    parser.add_argument("--mode", default="surface", choices=["points", "surface", "depth", "silhouette"],
                        help="Render mode")
    args = parser.parse_args()

    out = render_sample_multiview(args.ply, args.output, args.size, args.mode)
    print(f"Saved multi-view grid to {out}")
