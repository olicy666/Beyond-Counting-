"""SDF ray-marching renderer for CSG trees.

This renderer is meant for clean benchmark images. It renders the implicit CSG
surface directly instead of projecting sparse point clouds, so boolean cuts and
intersections look like solid geometry rather than noisy point splats.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from csg_core import CSGNode


VIEWPOINTS = {
    "front": {"view_dir": np.array([0.0, 0.0, 1.0]), "up": np.array([0.0, 1.0, 0.0])},
    "back": {"view_dir": np.array([0.0, 0.0, -1.0]), "up": np.array([0.0, 1.0, 0.0])},
    "left": {"view_dir": np.array([-1.0, 0.0, 0.0]), "up": np.array([0.0, 1.0, 0.0])},
    "right": {"view_dir": np.array([1.0, 0.0, 0.0]), "up": np.array([0.0, 1.0, 0.0])},
    "top": {"view_dir": np.array([0.0, -1.0, 0.0]), "up": np.array([0.0, 0.0, 1.0])},
    "bottom": {"view_dir": np.array([0.0, 1.0, 0.0]), "up": np.array([0.0, 0.0, 1.0])},
}


def _camera_basis(view_dir: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    view = view_dir / np.linalg.norm(view_dir)
    right = np.cross(view, up)
    right = right / np.linalg.norm(right)
    up_corrected = np.cross(right, view)
    up_corrected = up_corrected / np.linalg.norm(up_corrected)
    return view, right, up_corrected


def estimate_normals(node: CSGNode, points: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    normals = np.zeros_like(points, dtype=np.float64)
    for axis in range(3):
        delta = np.zeros(3, dtype=np.float64)
        delta[axis] = eps
        normals[:, axis] = (node.sdf(points + delta) - node.sdf(points - delta)) / (2.0 * eps)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(norms, 1e-8)


def render_sdf_view(
    node: CSGNode,
    view_dir: np.ndarray,
    up: np.ndarray,
    img_size: int = 224,
    bounds: float = 1.45,
    max_steps: int = 96,
    hit_eps: float = 0.003,
    max_dist: float = 3.2,
    mode: str = "shaded",
) -> Image.Image:
    """Render one orthographic SDF view."""
    view, right, up_corrected = _camera_basis(view_dir, up)

    coords = np.linspace(-bounds, bounds, img_size, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords)
    yy = -yy
    origins = (
        xx[..., None] * right
        + yy[..., None] * up_corrected
        + view * max_dist / 2.0
    ).reshape(-1, 3)
    ray_dir = -view

    n_rays = len(origins)
    hit = np.zeros(n_rays, dtype=bool)
    pts = origins.copy()
    traveled = np.zeros(n_rays, dtype=np.float64)
    prev_sdf = node.sdf(origins)
    prev_sdf = np.nan_to_num(prev_sdf, nan=max_dist, posinf=max_dist, neginf=max_dist)
    prev_pts = origins.copy()
    step_size = max_dist / max_steps

    for step_idx in range(1, max_steps + 1):
        active = ~hit
        if not active.any():
            break
        idx = np.where(active)[0]
        curr_pts = origins[idx] + ray_dir * (step_idx * step_size)
        curr_sdf = node.sdf(curr_pts)
        curr_sdf = np.nan_to_num(curr_sdf, nan=max_dist, posinf=max_dist, neginf=max_dist)
        crossing = (prev_sdf[idx] > 0.0) & (curr_sdf <= 0.0)
        if crossing.any():
            cross_idx = idx[crossing]
            a = prev_pts[cross_idx]
            b = curr_pts[crossing]
            sa = prev_sdf[cross_idx]
            sb = curr_sdf[crossing]
            t = sa / np.maximum(sa - sb, 1e-8)
            hit_pts = a + (b - a) * t[:, None]
            pts[cross_idx] = hit_pts
            traveled[cross_idx] = (step_idx - 1 + t) * step_size
            hit[cross_idx] = True
        still = idx[~crossing]
        prev_pts[still] = curr_pts[~crossing]
        prev_sdf[still] = curr_sdf[~crossing]

    hit_img = hit.reshape(img_size, img_size)
    img = np.ones((img_size, img_size, 3), dtype=np.uint8) * 255

    if mode == "silhouette":
        img[hit_img] = [32, 32, 32]
        return Image.fromarray(img)

    if not hit.any():
        return Image.fromarray(img)

    hit_pts = pts[hit]
    normals = estimate_normals(node, hit_pts)
    normals = np.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0)
    light_dir = np.array([0.35, -0.45, 0.82], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lambert = np.clip(normals @ light_dir, 0.0, 1.0)
        fill = np.clip(normals @ (-view), 0.0, 1.0)
    lambert = np.nan_to_num(lambert, nan=0.0, posinf=1.0, neginf=0.0)
    fill = np.nan_to_num(fill, nan=0.0, posinf=1.0, neginf=0.0)
    depth = traveled[hit]
    depth_n = (depth - depth.min()) / max(float(depth.max() - depth.min()), 1e-8)

    if mode == "depth":
        value = (245 - 180 * (1.0 - depth_n)).clip(35, 245).astype(np.uint8)
        colors = np.stack([value, value, value], axis=1)
    elif mode == "normal":
        colors = ((normals * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
    elif mode == "shaded":
        shade = 0.28 + 0.58 * lambert + 0.18 * fill
        shade = np.clip(shade, 0.0, 1.0)
        base = np.array([92, 125, 132], dtype=np.float64)
        warm = np.array([226, 231, 218], dtype=np.float64)
        colors = (base[None, :] * (1.0 - shade[:, None]) + warm[None, :] * shade[:, None])
        colors = colors * (0.86 + 0.14 * (1.0 - depth_n[:, None]))
        colors = colors.clip(0, 255).astype(np.uint8)
    else:
        raise ValueError(f"unknown SDF render mode: {mode}")

    flat_img = img.reshape(-1, 3)
    flat_img[hit] = colors
    return Image.fromarray(flat_img.reshape(img_size, img_size, 3))


def render_sdf_multiview(
    node: CSGNode,
    img_size: int = 224,
    views: Optional[List[str]] = None,
    mode: str = "shaded",
) -> Dict[str, Image.Image]:
    if views is None:
        views = list(VIEWPOINTS.keys())
    result = {}
    for view_name in views:
        vp = VIEWPOINTS[view_name]
        result[view_name] = render_sdf_view(
            node,
            vp["view_dir"],
            vp["up"],
            img_size=img_size,
            mode=mode,
        )
    return result