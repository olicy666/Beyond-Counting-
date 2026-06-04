"""Multi-view renderer for 3D CSG point clouds.

Generates views from 6 standard viewpoints:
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


def load_ply_with_attributes(
    ply_path: str,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Load points, normals, and colors from ASCII PLY file.

    Returns (points, normals_or_None, colors_or_None).
    """
    verts, norms, colors = [], [], []
    has_normals = False
    has_colors = False
    with open(ply_path) as f:
        in_header = True
        in_data = False
        for line in f:
            if in_header:
                if "property float nx" in line:
                    has_normals = True
                if "property uchar red" in line:
                    has_colors = True
                if line.startswith("end_header"):
                    in_header = False
                    in_data = True
            elif in_data:
                parts = line.strip().split()
                if len(parts) >= 3:
                    verts.append([float(parts[0]), float(parts[1]), float(parts[2])])
                    idx = 3
                    if has_normals and len(parts) >= idx + 3:
                        norms.append([float(parts[idx]), float(parts[idx+1]), float(parts[idx+2])])
                        idx += 3
                    if has_colors and len(parts) >= idx + 3:
                        colors.append([int(parts[idx]), int(parts[idx+1]), int(parts[idx+2])])
    pts = np.array(verts, dtype=np.float32)
    nrm = np.array(norms, dtype=np.float32) if norms else None
    clr = np.array(colors, dtype=np.uint8) if colors else None
    return pts, nrm, clr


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


def _render_points(
    img_size: int,
    px: np.ndarray,
    py: np.ndarray,
    depth: np.ndarray,
    point_sizes: np.ndarray,
    colors: Optional[np.ndarray],
    default_color: Tuple[int, int, int] = (128, 128, 128),
) -> Image.Image:
    """Render points back-to-front with per-point colors."""
    img = np.ones((img_size, img_size, 3), dtype=np.uint8) * 255

    order = np.argsort(-depth)
    if colors is None:
        fill = np.array(default_color, dtype=np.uint8)
        for i in order:
            x0, y0, ps = int(px[i]), int(py[i]), int(point_sizes[i])
            for dx in range(ps):
                for dy in range(ps):
                    cx = x0 + dx
                    cy = y0 + dy
                    if 0 <= cx < img_size and 0 <= cy < img_size:
                        img[cy, cx] = fill
    else:
        colors_arr = np.asarray(colors, dtype=np.uint8)
        for i in order:
            x0, y0, ps = int(px[i]), int(py[i]), int(point_sizes[i])
            fill = colors_arr[i]
            for dx in range(ps):
                for dy in range(ps):
                    cx = x0 + dx
                    cy = y0 + dy
                    if 0 <= cx < img_size and 0 <= cy < img_size:
                        img[cy, cx] = fill

    return Image.fromarray(img)


def project_perspective(
    points: np.ndarray,
    view_dir: np.ndarray,
    up: np.ndarray,
    img_size: int = 224,
    point_size: int = 2,
    colors: Optional[np.ndarray] = None,
    camera_dist: float = 2.5,
    fov: float = 60.0,
) -> Image.Image:
    """Project points with perspective projection (simulates a PLY viewer).

    camera_dist: distance from camera to object center (in normalized coords).
    fov: vertical field of view in degrees.
    """
    points = np.asarray(points, dtype=np.float32)
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    if colors is not None:
        colors = np.asarray(colors, dtype=np.uint8)[finite]
    if len(points) == 0:
        return Image.fromarray(np.ones((img_size, img_size, 3), dtype=np.uint8) * 255)

    view_dir = view_dir / np.linalg.norm(view_dir)
    right = np.cross(view_dir, up)
    right = right / np.linalg.norm(right)
    up_corrected = np.cross(right, view_dir)
    up_corrected = up_corrected / np.linalg.norm(up_corrected)

    camera_pos = view_dir * camera_dist
    rel = points - camera_pos

    x = rel @ right
    y = rel @ up_corrected
    depth = rel @ (-view_dir)

    focal = (img_size / 2.0) / np.tan(np.radians(fov / 2.0))

    valid_depth = depth > 0.01
    rel_depth = np.where(valid_depth, depth, 1.0)
    px = (x * focal / rel_depth + img_size / 2.0).astype(np.int32)
    py = (img_size / 2.0 - y * focal / rel_depth).astype(np.int32)

    point_scales = np.where(valid_depth, focal / rel_depth, 0.0)
    point_sizes = np.clip(point_size * camera_dist * point_scales / focal, 1.0, 20.0).astype(np.int32)
    point_sizes = np.clip(point_sizes, 1, 20)

    depth = np.where(valid_depth, depth, np.inf)
    valid = valid_depth & (px >= 0) & (px < img_size) & (py >= 0) & (py < img_size)
    px_v, py_v, depth_v = px[valid], py[valid], depth[valid]
    ps_v = point_sizes[valid]
    colors_v = colors[valid] if colors is not None else None

    return _render_points(img_size, px_v, py_v, depth_v, ps_v, colors_v)


def project_orthographic(
    points: np.ndarray,
    view_dir: np.ndarray,
    up: np.ndarray,
    img_size: int = 224,
    point_size: int = 2,
    colors: Optional[np.ndarray] = None,
) -> Image.Image:
    """Project points orthographically onto an image plane."""
    points = np.asarray(points, dtype=np.float32)
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    if colors is not None:
        colors = np.asarray(colors, dtype=np.uint8)[finite]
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
    ps_v = np.full(len(px_v), point_size, dtype=np.int32)
    colors_v = colors[valid] if colors is not None else None

    return _render_points(img_size, px_v, py_v, depth_v, ps_v, colors_v)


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
    colors: Optional[np.ndarray] = None,
    projection: str = "orthographic",
    camera_dist: float = 2.5,
    fov: float = 60.0,
) -> Dict[str, Image.Image]:
    """Render point cloud from multiple viewpoints.

    projection: 'orthographic' for parallel projection,
                'perspective' for perspective projection (matches PLY viewers).
    """
    pts = normalize_points(points)
    if colors is not None:
        colors = colors[:len(pts)] if len(colors) > len(pts) else colors

    if views is None:
        views = list(VIEWPOINTS.keys())

    result = {}
    for view_name in views:
        vp = VIEWPOINTS[view_name]
        if projection == "perspective":
            img = project_perspective(
                pts, vp["view_dir"], vp["up"], img_size, point_size,
                colors=colors, camera_dist=camera_dist, fov=fov,
            )
        else:
            img = project_orthographic(
                pts, vp["view_dir"], vp["up"], img_size, point_size,
                colors=colors,
            )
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
) -> str:
    """Render a single sample's multi-view grid and save."""
    points, normals, colors = load_ply_with_attributes(ply_path)
    views = render_multiview(
        points, img_size=img_size, colors=colors,
    )
    grid = create_multiview_grid(views)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    grid.save(output_path)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render multi-view images of CSG point clouds")
    parser.add_argument("--ply", required=True, help="Path to PLY file")
    parser.add_argument("--output", default="multiview_test.png", help="Output image path")
    parser.add_argument("--size", type=int, default=224, help="Image size per view")
    parser.add_argument("--point-size", type=int, default=2, help="Point size in pixels")
    parser.add_argument("--projection", default="orthographic", choices=["orthographic", "perspective"],
                        help="Projection type")
    parser.add_argument("--camera-dist", type=float, default=2.5,
                        help="Camera distance from object center (perspective only)")
    parser.add_argument("--fov", type=float, default=60.0,
                        help="Vertical FOV in degrees (perspective only)")
    args = parser.parse_args()

    points, normals, colors = load_ply_with_attributes(args.ply)
    views = render_multiview(
        points, img_size=args.size, point_size=args.point_size, colors=colors,
        projection=args.projection, camera_dist=args.camera_dist, fov=args.fov,
    )
    grid = create_multiview_grid(views)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    grid.save(args.output)
    print(f"Saved multi-view grid to {args.output}")