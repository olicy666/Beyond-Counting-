"""Surface sampling and file utilities for SDF-based CSG trees."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

try:
    from sklearn.cluster import DBSCAN
except ModuleNotFoundError:  # pragma: no cover - depends on local environment
    DBSCAN = None

from csg_core import CSGNode


def estimate_gradient(node: CSGNode, points: np.ndarray, step: float = 1e-3) -> np.ndarray:
    """Numerically estimate SDF gradients at points."""
    pts = np.asarray(points, dtype=np.float64)
    grads = np.zeros_like(pts)
    for axis in range(3):
        delta = np.zeros(3, dtype=np.float64)
        delta[axis] = step
        grads[:, axis] = (node.sdf(pts + delta) - node.sdf(pts - delta)) / (2.0 * step)
    return grads


def project_to_surface(
    node: CSGNode,
    points: np.ndarray,
    steps: int = 2,
    max_step: float = 0.08,
) -> np.ndarray:
    """Project approximate samples toward the zero level set."""
    pts = np.asarray(points, dtype=np.float64).copy()
    for _ in range(steps):
        sdf = node.sdf(pts)
        grad = estimate_gradient(node, pts)
        denom = np.sum(grad * grad, axis=1) + 1e-8
        step_vec = (sdf / denom)[:, None] * grad
        step_norm = np.linalg.norm(step_vec, axis=1)
        scale = np.minimum(1.0, max_step / (step_norm + 1e-8))
        pts = pts - step_vec * scale[:, None]
        finite = np.isfinite(pts).all(axis=1)
        if not finite.all():
            pts[~finite] = points[~finite]
    return pts


def sample_surface_points(
    node: CSGNode,
    n_points: int = 8192,
    bounds: float = 1.6,
    epsilon: float = 0.025,
    batch_size: int = 200_000,
    max_batches: int = 30,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Sample points near an SDF zero level set using rejection sampling.

    The sampler keeps points with small absolute SDF values and falls back to
    the closest candidates if the zero set is small under the chosen bounds.
    """
    rng = rng or np.random.default_rng()
    accepted = []
    best_points = np.zeros((0, 3), dtype=np.float64)
    best_dist = np.zeros((0,), dtype=np.float64)
    keep_best = max(n_points * 4, 1024)

    for _ in range(max_batches):
        pts = rng.uniform(-bounds, bounds, size=(batch_size, 3))
        sdf = node.sdf(pts)
        dist = np.abs(sdf)

        mask = dist < epsilon
        if np.any(mask):
            accepted.append(pts[mask])
            if sum(len(chunk) for chunk in accepted) >= n_points:
                break

        candidate_pts = np.concatenate([best_points, pts], axis=0)
        candidate_dist = np.concatenate([best_dist, dist], axis=0)
        if len(candidate_dist) > keep_best:
            idx = np.argpartition(candidate_dist, keep_best - 1)[:keep_best]
            best_points = candidate_pts[idx]
            best_dist = candidate_dist[idx]
        else:
            best_points = candidate_pts
            best_dist = candidate_dist

    pool = np.concatenate(accepted, axis=0) if accepted else np.zeros((0, 3), dtype=np.float64)
    if len(pool) < n_points:
        need = n_points - len(pool)
        if len(best_points) == 0:
            raise RuntimeError("failed to find any surface candidates")
        best_idx = np.argsort(best_dist)[: max(need, min(len(best_points), n_points))]
        pool = np.concatenate([pool, best_points[best_idx]], axis=0)

    replace = len(pool) < n_points
    choice = rng.choice(len(pool), size=n_points, replace=replace)
    sampled = pool[choice]
    sampled = project_to_surface(node, sampled, steps=2)
    finite = np.isfinite(sampled).all(axis=1)
    if not finite.all():
        replacement_pool = pool[np.isfinite(pool).all(axis=1)]
        if len(replacement_pool) == 0:
            raise RuntimeError("surface projection produced no finite points")
        repl = rng.choice(len(replacement_pool), size=int((~finite).sum()), replace=True)
        sampled[~finite] = replacement_pool[repl]
    return sampled.astype(np.float32)


def normalize_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    scale = np.linalg.norm(centered, axis=1).max()
    if scale > 0:
        centered /= scale
    return centered


def estimate_surface_components(
    points: np.ndarray,
    eps: float = 0.28,
    min_samples: int = 6,
    max_points: int = 3000,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Estimate visible surface components with DBSCAN on normalized points."""
    rng = rng or np.random.default_rng(0)
    pts = normalize_points(points)
    if len(pts) > max_points:
        idx = rng.choice(len(pts), size=max_points, replace=False)
        pts = pts[idx]
    if DBSCAN is None:
        return estimate_surface_components_fallback(pts, eps=eps, min_samples=min_samples)

    labels = DBSCAN(eps=eps, min_samples=min_samples).fit(pts).labels_
    n_clusters = len(set(labels) - {-1})
    return max(1, int(n_clusters))


def estimate_surface_components_fallback(
    points: np.ndarray,
    eps: float = 0.28,
    min_samples: int = 6,
) -> int:
    """Small numpy fallback for connected components when scikit-learn is absent."""
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) == 0:
        return 1

    diff = pts[:, None, :] - pts[None, :, :]
    neighbors = np.sum(diff * diff, axis=2) <= eps * eps
    core = neighbors.sum(axis=1) >= min_samples
    visited = np.zeros(len(pts), dtype=bool)
    clusters = 0

    for start in np.flatnonzero(core):
        if visited[start]:
            continue
        clusters += 1
        stack = [int(start)]
        visited[start] = True
        while stack:
            cur = stack.pop()
            if not core[cur]:
                continue
            for nxt in np.flatnonzero(neighbors[cur] & ~visited):
                visited[nxt] = True
                stack.append(int(nxt))

    return max(1, int(clusters))


def estimate_surface_normals(node: CSGNode, points: np.ndarray, step: float = 1e-3) -> np.ndarray:
    """Estimate unit surface normals from the SDF gradient."""
    grads = estimate_gradient(node, points, step=step)
    grads = np.nan_to_num(grads, nan=0.0, posinf=0.0, neginf=0.0)
    grads = np.clip(grads, -1e6, 1e6)
    norm = np.linalg.norm(grads, axis=1, keepdims=True)
    normals = grads / np.maximum(norm, 1e-8)
    finite = np.isfinite(normals).all(axis=1) & (norm[:, 0] > 1e-8)
    if not finite.all():
        normals[~finite] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return normals.astype(np.float32)


def colorize_points(points: np.ndarray, normals: Optional[np.ndarray] = None) -> np.ndarray:
    """Create lightweight RGB colors for point-cloud inspection."""
    pts = np.asarray(points, dtype=np.float32)
    z = pts[:, 2]
    z_norm = (z - z.min()) / max(float(z.max() - z.min()), 1e-8)

    # Teal-to-gold height ramp with normal-based diffuse shading. The colors are
    # only for visualization; geometry labels remain in the JSON metadata.
    low = np.array([34.0, 124.0, 174.0], dtype=np.float32)
    high = np.array([246.0, 190.0, 67.0], dtype=np.float32)
    base = low[None, :] * (1.0 - z_norm[:, None]) + high[None, :] * z_norm[:, None]

    if normals is not None:
        n = np.asarray(normals, dtype=np.float32)
        n = np.nan_to_num(n, nan=0.0, posinf=0.0, neginf=0.0)
        n = np.clip(n, -1.0, 1.0)
        n_norm = np.linalg.norm(n, axis=1, keepdims=True)
        n = n / np.maximum(n_norm, 1e-8)
        light = np.array([0.35, -0.45, 0.82], dtype=np.float32)
        light /= np.linalg.norm(light)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            diffuse = n @ light
        diffuse = np.nan_to_num(diffuse, nan=0.0, posinf=1.0, neginf=0.0)
        diffuse = np.clip(diffuse, 0.0, 1.0)
        shade = 0.52 + 0.48 * diffuse
        base = base * shade[:, None]

    return np.clip(np.round(base), 0, 255).astype(np.uint8)


def write_ply(
    path: str | Path,
    points: np.ndarray,
    normals: Optional[np.ndarray] = None,
    colors: Optional[np.ndarray] = None,
) -> None:
    """Write an ASCII PLY point cloud with optional normals and RGB colors."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float32)
    nrm = None if normals is None else np.asarray(normals, dtype=np.float32)
    rgb = None if colors is None else np.asarray(colors, dtype=np.uint8)
    if nrm is not None and len(nrm) != len(pts):
        raise ValueError("normals must have the same length as points")
    if rgb is not None and len(rgb) != len(pts):
        raise ValueError("colors must have the same length as points")
    with path.open("w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        if nrm is not None:
            f.write("property float nx\n")
            f.write("property float ny\n")
            f.write("property float nz\n")
        if rgb is not None:
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
        f.write("end_header\n")
        for idx, (x, y, z) in enumerate(pts):
            parts = [f"{x:.6f}", f"{y:.6f}", f"{z:.6f}"]
            if nrm is not None:
                nx, ny, nz = nrm[idx]
                parts.extend([f"{nx:.6f}", f"{ny:.6f}", f"{nz:.6f}"])
            if rgb is not None:
                r, g, b = rgb[idx]
                parts.extend([str(int(r)), str(int(g)), str(int(b))])
            f.write(" ".join(parts) + "\n")


def point_cloud_stats(points: np.ndarray) -> Dict[str, float]:
    pts = np.asarray(points, dtype=np.float32)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    span = maxs - mins
    return {
        "bbox_min": mins.tolist(),
        "bbox_max": maxs.tolist(),
        "bbox_span": span.tolist(),
        "bbox_volume": float(np.prod(span)),
        "point_norm_mean": float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).mean()),
    }
