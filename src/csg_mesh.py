"""Grid isosurface sampling for SDF-based CSG trees.

This is a dependency-free alternative to marching-cubes mesh sampling. It
evaluates the SDF on a regular grid, extracts zero crossings along grid edges,
and samples those crossings as a cleaner point cloud than pure rejection
sampling. The result is not a triangle mesh, but it preserves boolean cut
boundaries much better than random near-surface samples.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from csg_core import CSGNode
from csg_sampling import project_to_surface


def evaluate_sdf_grid(
    node: CSGNode,
    resolution: int = 96,
    bounds: float = 1.45,
    chunk_size: int = 250_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate an SDF on a cubic grid.

    Returns:
        coords: 1D coordinate vector of length ``resolution``.
        values: SDF values with shape ``(resolution, resolution, resolution)``.
    """
    coords = np.linspace(-bounds, bounds, resolution, dtype=np.float64)
    xx, yy, zz = np.meshgrid(coords, coords, coords, indexing="ij")
    points = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    values = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), chunk_size):
        end = min(start + chunk_size, len(points))
        values[start:end] = node.sdf(points[start:end])
    values = np.nan_to_num(values, nan=bounds, posinf=bounds, neginf=-bounds)
    return coords, values.reshape(resolution, resolution, resolution)


def _axis_crossings(values: np.ndarray, coords: np.ndarray, axis: int) -> np.ndarray:
    """Extract interpolated zero crossings along one grid axis."""
    v0 = np.take(values, indices=range(values.shape[axis] - 1), axis=axis)
    v1 = np.take(values, indices=range(1, values.shape[axis]), axis=axis)
    crossing = ((v0 <= 0.0) & (v1 > 0.0)) | ((v0 > 0.0) & (v1 <= 0.0))
    if not crossing.any():
        return np.zeros((0, 3), dtype=np.float64)

    idx = np.argwhere(crossing)
    start_idx = idx.copy()
    end_idx = idx.copy()
    end_idx[:, axis] += 1

    v0_cross = v0[crossing]
    v1_cross = v1[crossing]
    t = v0_cross / np.maximum(v0_cross - v1_cross, 1e-12)
    t = np.clip(t, 0.0, 1.0)

    p0 = coords[start_idx]
    p1 = coords[end_idx]
    return p0 + (p1 - p0) * t[:, None]


def extract_grid_isosurface_points(
    node: CSGNode,
    resolution: int = 96,
    bounds: float = 1.45,
) -> np.ndarray:
    """Return all grid-edge zero crossings for an SDF tree."""
    coords, values = evaluate_sdf_grid(node, resolution=resolution, bounds=bounds)
    points = [
        _axis_crossings(values, coords, axis=0),
        _axis_crossings(values, coords, axis=1),
        _axis_crossings(values, coords, axis=2),
    ]
    points = [pts for pts in points if len(pts) > 0]
    if not points:
        return np.zeros((0, 3), dtype=np.float64)
    surface = np.concatenate(points, axis=0)
    finite = np.isfinite(surface).all(axis=1)
    return surface[finite]


def sample_grid_surface_points(
    node: CSGNode,
    n_points: int = 8192,
    resolution: int = 96,
    bounds: float = 1.45,
    rng: Optional[np.random.Generator] = None,
    project_steps: int = 2,
    jitter_scale: float = 0.35,
) -> np.ndarray:
    """Sample a cleaner point cloud from grid-edge isosurface crossings."""
    rng = rng or np.random.default_rng()
    candidates = extract_grid_isosurface_points(node, resolution=resolution, bounds=bounds)
    if len(candidates) == 0:
        raise RuntimeError("grid isosurface extraction found no crossings")

    replace = len(candidates) < n_points
    idx = rng.choice(len(candidates), size=n_points, replace=replace)
    points = candidates[idx]
    voxel = 2.0 * bounds / max(resolution - 1, 1)
    if jitter_scale > 0.0:
        # Break the regular grid-crossing lattice, then project back to the SDF
        # surface. This keeps geometry faithful while making point clouds more
        # natural for visualization and 3D-model input.
        points = points + rng.normal(0.0, voxel * jitter_scale, size=points.shape)
    if project_steps > 0:
        points = project_to_surface(node, points, steps=project_steps, max_step=voxel * 2.0)
    finite = np.isfinite(points).all(axis=1)
    if not finite.all():
        good = points[finite]
        if len(good) == 0:
            good = candidates
        repl = rng.choice(len(good), size=int((~finite).sum()), replace=True)
        points[~finite] = good[repl]
    return points.astype(np.float32)
