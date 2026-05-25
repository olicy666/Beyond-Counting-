"""Generate a self-contained Boolean Geometry dataset for visual abduction.

The generator uses SDF-based CSG rather than an external CAD dependency. The
scaling profiles include one visible control and three canonical Boolean
operation families:

* visible_control: separated primitives are directly visible.
* union: primitives are combined by set union.
* intersection: only shared volume remains visible.
* difference: base shapes are carved by subtractive causal primitives.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from csg_core import (
    CSGNode,
    GroupNode,
    OpNode,
    OpType,
    PrimitiveNode,
    PrimitiveType,
    make_balanced_tree,
    op_histogram,
    primitive_histogram,
)
from csg_sampling import (
    colorize_points,
    estimate_surface_components,
    estimate_surface_normals,
    point_cloud_stats,
    sample_surface_points,
    write_ply,
)
from csg_mesh import sample_grid_surface_points
from multiview_renderer import create_multiview_grid, render_multiview
from csg_render import VIEWPOINTS as SDF_VIEWPOINTS
from csg_render import render_sdf_multiview, render_sdf_view


VIEWS_3 = ["front", "right", "top"]
VIEWS_6 = ["front", "back", "left", "right", "top", "bottom"]
SINGLE_VIEW = "front"

CORE_PRIMS = [
    PrimitiveType.SPHERE,
    PrimitiveType.BOX,
    PrimitiveType.CYLINDER,
    PrimitiveType.CONE,
]

EULER_POOL = [0, 15, 30, 45, 60, 75, 90]

PERTURBATION_TYPES = [
    "voxel_quantization",
    "surface_jitter",
    "local_dropout",
    "outlier_injection",
]


def _point_cloud_scale(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) == 0:
        return 1.0
    span = pts.max(axis=0) - pts.min(axis=0)
    return max(float(np.linalg.norm(span)), 1e-6)


def apply_point_cloud_perturbation(
    points: np.ndarray,
    perturbation_type: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict]:
    """Apply one uniformly selected observation perturbation to a point cloud."""
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) == 0:
        raise ValueError("cannot perturb an empty point cloud")
    if perturbation_type not in PERTURBATION_TYPES:
        raise ValueError(f"unknown perturbation type: {perturbation_type}")

    if perturbation_type == "voxel_quantization":
        scale = _point_cloud_scale(pts)
        voxel_ratio = float(rng.uniform(0.012, 0.028))
        voxel_size = voxel_ratio * scale
        origin = pts.min(axis=0)
        perturbed = np.round((pts - origin) / voxel_size) * voxel_size + origin
        params = {"voxel_ratio": voxel_ratio, "voxel_size": float(voxel_size)}
    elif perturbation_type == "surface_jitter":
        scale = _point_cloud_scale(pts)
        sigma_ratio = float(rng.uniform(0.008, 0.020))
        sigma = sigma_ratio * scale
        noise = rng.normal(loc=0.0, scale=sigma, size=pts.shape).astype(np.float32)
        perturbed = pts + noise
        params = {"sigma_ratio": sigma_ratio, "sigma": float(sigma)}
    elif perturbation_type == "local_dropout":
        drop_ratio = float(rng.uniform(0.15, 0.30))
        max_drop = max(1, len(pts) - 64)
        drop_count = min(max_drop, max(1, int(round(len(pts) * drop_ratio))))
        center_idx = int(rng.integers(0, len(pts)))
        center = pts[center_idx]
        dist = np.linalg.norm(pts - center, axis=1)
        drop_idx = np.argpartition(dist, drop_count - 1)[:drop_count]
        keep_mask = np.ones(len(pts), dtype=bool)
        keep_mask[drop_idx] = False
        perturbed = pts[keep_mask]
        params = {
            "drop_ratio": drop_ratio,
            "dropped_points": int(drop_count),
            "drop_center": center.astype(float).tolist(),
        }
    else:
        outlier_ratio = float(rng.uniform(0.05, 0.12))
        outlier_count = max(1, int(round(len(pts) * outlier_ratio)))
        mins = pts.min(axis=0)
        maxs = pts.max(axis=0)
        span = np.maximum(maxs - mins, 1e-3)
        margin = 0.25 * span
        outliers = rng.uniform(
            low=mins - margin,
            high=maxs + margin,
            size=(outlier_count, 3),
        ).astype(np.float32)
        perturbed = np.concatenate([pts, outliers], axis=0)
        params = {"outlier_ratio": outlier_ratio, "outlier_points": int(outlier_count)}

    return perturbed.astype(np.float32), {
        "type": perturbation_type,
        "params": params,
        "clean_point_count": int(len(pts)),
        "perturbed_point_count": int(len(perturbed)),
    }





def _random_prim(rng: np.random.Generator) -> PrimitiveType:
    """Pick a primitive type uniformly at random."""
    return CORE_PRIMS[int(rng.integers(0, len(CORE_PRIMS)))]


def _random_euler(rng: np.random.Generator) -> Tuple[float, float, float]:
    """Pick a random rotation from common angles."""
    return tuple(float(v) for v in rng.choice(EULER_POOL, size=3))


def make_primitive(
    prim_type: PrimitiveType,
    center: Sequence[float],
    size: float,
    prim_id: int,
    rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
) -> PrimitiveNode:
    """Create one primitive with comparable overall scale."""
    if prim_type == PrimitiveType.SPHERE:
        params = {"radius": float(size)}
    elif prim_type == PrimitiveType.BOX:
        params = {"hx": float(size), "hy": float(size), "hz": float(size)}
    elif prim_type == PrimitiveType.CYLINDER:
        params = {"radius": float(size * 0.75), "half_height": float(size * 1.25)}
    elif prim_type == PrimitiveType.CONE:
        params = {"radius": float(size * 0.85), "half_height": float(size * 1.25)}
    else:
        raise ValueError(f"unsupported primitive type: {prim_type}")
    return PrimitiveNode(
        prim_type=prim_type,
        center=np.asarray(center, dtype=np.float64),
        params=params,
        rotation_deg=tuple(float(v) for v in rotation_deg),
        id=prim_id,
    )





def build_union_tree(rng: np.random.Generator, leaf_count: int) -> Tuple[CSGNode, Dict]:
    """Union profile with overlapping primitives, randomised types and placement."""
    leaves: List[PrimitiveNode] = []
    for i in range(leaf_count):
        angle = 2.0 * math.pi * i / max(leaf_count, 1)
        offset = float(rng.uniform(0.15, 0.35))
        z_jitter = float(rng.uniform(-0.15, 0.15))
        center = [offset * math.cos(angle), offset * math.sin(angle), z_jitter]
        prim_type = _random_prim(rng)
        size = float(rng.uniform(0.30, 0.58))
        rot = _random_euler(rng)
        leaves.append(make_primitive(prim_type, center, size, i, rot))
    tree = make_balanced_tree(leaves, OpType.UNION)
    return tree, {
        "boolean_profile": "union",
        "construction_type": "boolean",
        "is_boolean": True,
        "subtype": "overlapping_union",
        "cause_visibility": "merged",
        "visible_component_count": 1,
        "note": "Union program with overlapping primitives; multiple causes merge into one surface.",
    }


def build_difference_tree(rng: np.random.Generator, leaf_count: int) -> Tuple[CSGNode, Dict]:
    """Difference profile with randomised base and cutter types."""
    if leaf_count <= 1:
        raise ValueError("difference profile requires at least two primitives")

    base_type = _random_prim(rng)
    base_size = float(rng.uniform(0.55, 0.82))
    base_rot = _random_euler(rng)
    base = make_primitive(base_type, [0.0, 0.0, 0.0], base_size, 0, base_rot)

    cutters: List[PrimitiveNode] = []
    for i in range(1, leaf_count):
        cutter_type = _random_prim(rng)
        cutter_size = float(rng.uniform(0.20, 0.42))
        axis = (i - 1) % 3
        offset_scale = 0.26 if leaf_count <= 3 else 0.18
        center = np.zeros(3, dtype=np.float64)
        center[axis] = float(rng.uniform(-offset_scale, offset_scale))
        if i > 2:
            perp = (axis + 1) % 3
            center[perp] = float(rng.uniform(-0.15, 0.15))
        cutters.append(make_primitive(cutter_type, center, cutter_size, i, _random_euler(rng)))

    cutter_tree = make_balanced_tree(cutters, OpType.UNION)
    tree: CSGNode = OpNode(OpType.DIFFERENCE, base, cutter_tree)
    return tree, {
        "boolean_profile": "difference",
        "construction_type": "boolean",
        "is_boolean": True,
        "subtype": "diverse_difference",
        "cause_visibility": "subtractive",
        "visible_component_count": 1,
        "note": "Difference program; visible surface is one object but subtractive cutters are latent causal primitives.",
    }


def _intersect_clipper_params(
    prim_type: PrimitiveType, rng: np.random.Generator
) -> Dict[str, float]:
    if prim_type == PrimitiveType.SPHERE:
        return {"radius": float(rng.uniform(0.60, 0.92))}
    if prim_type == PrimitiveType.BOX:
        thin = float(rng.uniform(0.70, 0.95))
        fat = float(rng.uniform(1.5, 2.2))
        thin_axis = int(rng.integers(0, 3))
        dims = [fat, fat, fat]
        dims[thin_axis] = thin
        return {"hx": dims[0], "hy": dims[1], "hz": dims[2]}
    if prim_type == PrimitiveType.CYLINDER:
        return {
            "radius": float(rng.uniform(0.40, 0.65)),
            "half_height": float(rng.uniform(0.90, 1.40)),
        }
    return {
        "radius": float(rng.uniform(0.45, 0.70)),
        "half_height": float(rng.uniform(0.90, 1.40)),
    }


def build_intersection_tree(rng: np.random.Generator, leaf_count: int) -> Tuple[CSGNode, Dict]:
    """Recoverable intersection with diverse random primitives.

    A random base primitive is intersected with random clippers.  Box clippers
    retain the slab-like property (one thin dimension) so they leave visible
    planar traces; sphere/cylinder/cone clippers produce curved intersection
    traces, increasing geometric diversity.
    """
    if leaf_count <= 1:
        raise ValueError("intersection profile requires at least two primitives")

    base_type = _random_prim(rng)
    base_size = float(rng.uniform(0.50, 0.78))
    base_rot = _random_euler(rng)
    leaves: List[PrimitiveNode] = [
        make_primitive(base_type, [0.0, 0.0, 0.0], base_size, 0, base_rot)
    ]

    for i in range(1, leaf_count):
        clip_type = _random_prim(rng)
        max_offset = base_size * 0.35
        center = [
            float(rng.uniform(-max_offset, max_offset)),
            float(rng.uniform(-max_offset, max_offset)),
            float(rng.uniform(-max_offset, max_offset)),
        ]
        leaves.append(
            PrimitiveNode(
                prim_type=clip_type,
                center=np.asarray(center, dtype=np.float64),
                params=_intersect_clipper_params(clip_type, rng),
                rotation_deg=_random_euler(rng),
                id=i,
            )
        )

    tree = make_balanced_tree(leaves, OpType.INTERSECTION)
    return tree, {
        "boolean_profile": "intersection",
        "construction_type": "boolean",
        "is_boolean": True,
        "subtype": "diverse_intersection",
        "cause_visibility": "clipped_but_traceable",
        "visible_component_count": 1,
        "note": "Intersection of diverse primitives; each clipper leaves a visible geometric trace.",
    }


def build_visible_control_tree(rng: np.random.Generator, leaf_count: int) -> Tuple[CSGNode, Dict]:
    """Visible-control profile with separated, directly countable primitives."""
    leaves: List[PrimitiveNode] = []
    if leaf_count == 1:
        leaves.append(
            make_primitive(
                _random_prim(rng),
                center=[0.0, 0.0, 0.0],
                size=0.42,
                prim_id=0,
                rotation_deg=_random_euler(rng),
            )
        )
    else:
        radius = 0.9 + 0.03 * min(leaf_count, 6)
        for i in range(leaf_count):
            angle = 2.0 * math.pi * i / leaf_count
            center = [
                radius * math.cos(angle),
                radius * math.sin(angle),
                float(rng.uniform(-0.10, 0.10)),
            ]
            prim_type = _random_prim(rng)
            size = float(rng.uniform(0.14, 0.24))
            rot = _random_euler(rng)
            leaves.append(make_primitive(prim_type, center, size, i, rot))

    tree: CSGNode = leaves[0] if len(leaves) == 1 else GroupNode(leaves)
    return tree, {
        "boolean_profile": "none",
        "construction_type": "non_boolean_control",
        "is_boolean": False,
        "subtype": "separated_visible_primitives",
        "cause_visibility": "visible",
        "visible_component_count": int(leaf_count),
        "note": "Visible control scene; all primitive causes are directly visible as separated components.",
    }


PROFILE_NAMES = {
    "visible_control": "Visible",
    "union": "Union",
    "intersection": "Intersection",
    "difference": "Difference",
}


PROFILE_BUILDERS = {
    "visible_control": build_visible_control_tree,
    "union": build_union_tree,
    "intersection": build_intersection_tree,
    "difference": build_difference_tree,
}


def sample_metadata(
    tree: CSGNode,
    profile_meta: Dict,
    points: np.ndarray,
    sample_id: str,
    profile_id: str,
    split: str,
) -> Dict:
    leaves = tree.leaves()
    surface_components = estimate_surface_components(points)
    latent_count = len(leaves)
    visible_count = int(profile_meta["visible_component_count"])
    surface_cause_gap = int(latent_count - visible_count)
    operation_hist = op_histogram(tree)
    primitive_hist = primitive_histogram(tree)
    cutter_count = latent_count - 1 if profile_id == "difference" else None
    return {
        "sample_id": sample_id,
        "split": split,
        "schema_version": "boolgeom_meta_v1",
        "profile": {
            "id": profile_id,
            "name": PROFILE_NAMES[profile_id],
            "construction_type": profile_meta["construction_type"],
            "is_boolean": bool(profile_meta["is_boolean"]),
            "boolean_profile": profile_meta["boolean_profile"],
            "subtype": profile_meta["subtype"],
            "cause_visibility": profile_meta["cause_visibility"],
            "note": profile_meta["note"],
        },
        "targets": {
            "latent_primitive_count": latent_count,
            "visible_component_count": visible_count,
            "surface_cause_gap": surface_cause_gap,
        },
        "structure": {
            "tree_depth": tree.depth(),
            "primitive_types": [leaf.prim_type.value for leaf in leaves],
            "primitive_histogram": primitive_hist,
            "operation_histogram": operation_hist,
            "program": {
                "expr": tree.expr(),
                "tree": tree.to_dict(),
            },
        },
        "profile_metrics": {
            "cutter_count": cutter_count,
        },
        "inputs": {
            "point_cloud": {
                "available": False,
                "format": "ply",
            },
            "point_cloud_perturbed": {
                "available": False,
                "format": "ply",
            },
            "image_3view": {
                "available": False,
                "format": "png",
                "layout": "three_view_grid",
                "views": VIEWS_3,
            },
            "image_3view_pc": {
                "available": False,
                "format": "png",
                "layout": "three_view_grid",
                "views": VIEWS_3,
            },
            "image_3view_perturbed": {
                "available": False,
                "format": "png",
                "layout": "three_view_grid",
                "views": VIEWS_3,
            },
            "image_6view": {
                "available": False,
                "format": "png",
                "layout": "six_view_grid",
                "views": VIEWS_6,
            },
            "image_6view_pc": {
                "available": False,
                "format": "png",
                "layout": "six_view_grid",
                "views": VIEWS_6,
            },
            "image_6view_perturbed": {
                "available": False,
                "format": "png",
                "layout": "six_view_grid",
                "views": VIEWS_6,
            },
            "single_view": {
                "available": False,
                "format": "png",
                "view": SINGLE_VIEW,
            },
            "single_view_pc": {
                "available": False,
                "format": "png",
                "view": SINGLE_VIEW,
            },
            "single_view_perturbed": {
                "available": False,
                "format": "png",
                "view": SINGLE_VIEW,
            },
        },
        "quality": {
            "surface_cluster_count_estimate": int(surface_components),
            "point_cloud_stats": point_cloud_stats(points),
        },
    }


def generate_dataset(
    output_dir: str,
    samples_per_profile: int,
    count_range: Tuple[int, int],
    profiles: Sequence[str],
    n_points: int,
    seed: int,
    render_images: bool,
    img_size: int,
    render_mode: str,
    sample_method: str,
    mesh_resolution: int,
    point_attributes: bool,
    surface_jitter: float,
    perturbations_enabled: bool,
    perturbation_types: Sequence[str],
    perturbed_render_mode: str,
    split: str,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    BATCH_SIZE = 20
    all_meta: List[Dict] = []
    sample_idx = 0
    perturbation_types = [item for item in perturbation_types if item]
    if perturbations_enabled:
        if not perturbation_types:
            raise ValueError("at least one perturbation type is required when perturbations are enabled")
        unknown = sorted(set(perturbation_types) - set(PERTURBATION_TYPES))
        if unknown:
            raise ValueError(f"unknown perturbation types: {unknown}")

    for profile in profiles:
        if profile not in PROFILE_BUILDERS:
            raise ValueError(f"unknown profile '{profile}'. Available: {sorted(PROFILE_BUILDERS)}")
        builder = PROFILE_BUILDERS[profile]
        profile_dir = output_path / profile
        profile_dir.mkdir(parents=True, exist_ok=True)

        for i in range(samples_per_profile):
            batch_index = i // BATCH_SIZE
            batch_seed = seed + batch_index
            rng = np.random.default_rng(batch_seed)
            leaf_count = int(rng.integers(count_range[0], count_range[1] + 1))
            if profile in {"union", "intersection", "difference"}:
                leaf_count = max(2, leaf_count)
            tree, profile_meta = builder(rng, leaf_count)
            if sample_method == "sdf":
                points = sample_surface_points(tree, n_points=n_points, rng=rng)
            elif sample_method == "grid":
                points = sample_grid_surface_points(
                    tree,
                    n_points=n_points,
                    resolution=mesh_resolution,
                    rng=rng,
                    jitter_scale=surface_jitter,
                )
            else:
                raise ValueError(f"unknown sample method: {sample_method}")

            sample_id = f"sample_{i + 1:06d}"
            sample_dir = profile_dir / sample_id
            sample_dir.mkdir(parents=True, exist_ok=True)
            ply_path = sample_dir / "point_cloud.ply"
            meta_path = sample_dir / "meta.json"
            normals = estimate_surface_normals(tree, points) if point_attributes else None
            colors = colorize_points(points, normals) if point_attributes else None
            write_ply(ply_path, points, normals=normals, colors=colors)

            perturbed_points = None
            perturbation_meta = {
                "enabled": False,
                "selection": "disabled",
                "candidate_types": list(perturbation_types),
            }
            if perturbations_enabled:
                perturbation_type = perturbation_types[int(rng.integers(0, len(perturbation_types)))]
                perturbed_points, perturbation_meta = apply_point_cloud_perturbation(
                    points,
                    perturbation_type,
                    rng,
                )
                perturbation_meta = {
                    "enabled": True,
                    "selection": "uniform_random_per_sample",
                    "candidate_types": list(perturbation_types),
                    **perturbation_meta,
                }
                perturbed_normals = (
                    estimate_surface_normals(tree, perturbed_points) if point_attributes else None
                )
                perturbed_colors = (
                    colorize_points(perturbed_points, perturbed_normals) if point_attributes else None
                )
                write_ply(
                    sample_dir / "point_cloud_perturbed.ply",
                    perturbed_points,
                    normals=perturbed_normals,
                    colors=perturbed_colors,
                )

            if profile_meta["is_boolean"]:
                comp_n = max(n_points // len(tree.leaves()), 512)
                comp_all_pts = []
                comp_all_colors = []
                PRIM_COLORS = [
                    np.array([230, 75, 75], dtype=np.uint8),
                    np.array([75, 180, 230], dtype=np.uint8),
                    np.array([75, 200, 100], dtype=np.uint8),
                    np.array([230, 190, 55], dtype=np.uint8),
                    np.array([180, 100, 220], dtype=np.uint8),
                    np.array([240, 150, 60], dtype=np.uint8),
                    np.array([60, 210, 190], dtype=np.uint8),
                    np.array([210, 130, 160], dtype=np.uint8),
                    np.array([130, 130, 220], dtype=np.uint8),
                    np.array([200, 200, 100], dtype=np.uint8),
                ]
                for li, leaf in enumerate(tree.leaves()):
                    if sample_method == "sdf":
                        lpts = sample_surface_points(leaf, n_points=comp_n, rng=rng)
                    else:
                        lpts = sample_grid_surface_points(
                            leaf, n_points=comp_n, resolution=mesh_resolution,
                            rng=rng, jitter_scale=surface_jitter,
                        )
                    if len(lpts) > 0:
                        comp_all_pts.append(lpts)
                        comp_all_colors.append(
                            np.tile(PRIM_COLORS[li % len(PRIM_COLORS)], (len(lpts), 1))
                        )
                if comp_all_pts:
                    comp_pts = np.concatenate(comp_all_pts, axis=0)
                    comp_rgb = np.concatenate(comp_all_colors, axis=0)
                    comp_ply_path = sample_dir / "point_cloud_components.ply"
                    write_ply(comp_ply_path, comp_pts, colors=comp_rgb)

            meta = sample_metadata(tree, profile_meta, points, sample_id, profile, split)
            meta["inputs"]["point_cloud"]["available"] = True
            meta["perturbation"] = perturbation_meta
            if perturbed_points is not None:
                meta["inputs"]["point_cloud_perturbed"]["available"] = True
                meta["quality"]["perturbed_point_cloud_stats"] = point_cloud_stats(perturbed_points)
            if profile_meta["is_boolean"]:
                meta["inputs"]["point_cloud_components"] = {
                    "available": True,
                    "format": "ply",
                    "description": "All leaf primitives sampled independently, color-coded by primitive index.",
                }
            else:
                meta["inputs"]["point_cloud_components"] = {"available": False}
            meta["generation"] = {
                "generator": "generate_boolgeom_dataset.py",
                "generator_version": "v1",
                "seed": int(batch_seed),
                "sample_method": sample_method,
                "n_points": int(n_points),
                "mesh_resolution": int(mesh_resolution),
                "surface_jitter": float(surface_jitter),
                "perturbations": {
                    "enabled": bool(perturbations_enabled),
                    "selection": "uniform_random_per_sample" if perturbations_enabled else "disabled",
                    "candidate_types": list(perturbation_types),
                    "perturbed_render_mode": perturbed_render_mode,
                },
                "render_images": bool(render_images),
                "img_size": int(img_size),
                "render_mode": render_mode,
                "point_attributes": {
                    "normals": bool(normals is not None),
                    "rgb": bool(colors is not None),
                },
            }
            meta["quality"]["point_attributes"] = {
                "normals": bool(normals is not None),
                "rgb": bool(colors is not None),
            }

            if render_images:
                if profile == "visible_control":
                    single_view_path = sample_dir / "single_view.png"
                    if render_mode.startswith("sdf_"):
                        sdf_mode = render_mode.replace("sdf_", "", 1)
                        vp = SDF_VIEWPOINTS[SINGLE_VIEW]
                        single_img = render_sdf_view(
                            tree,
                            vp["view_dir"],
                            vp["up"],
                            img_size=img_size,
                            mode=sdf_mode,
                        )
                    else:
                        point_size = 2 if render_mode == "points" else 3
                        single_img = render_multiview(
                            points,
                            img_size=img_size,
                            point_size=point_size,
                            views=[SINGLE_VIEW],
                            mode=render_mode,
                        )[SINGLE_VIEW]
                    single_img.save(single_view_path)
                    meta["inputs"]["single_view"]["available"] = True
                elif render_mode.startswith("sdf_"):
                    sdf_mode = render_mode.replace("sdf_", "", 1)
                    views_3 = render_sdf_multiview(tree, img_size=img_size, views=VIEWS_3, mode=sdf_mode)
                    views_6 = render_sdf_multiview(tree, img_size=img_size, views=VIEWS_6, mode=sdf_mode)
                else:
                    point_size = 2 if render_mode == "points" else 3
                    views_3 = render_multiview(
                        points,
                        img_size=img_size,
                        point_size=point_size,
                        views=VIEWS_3,
                        mode=render_mode,
                    )
                    views_6 = render_multiview(
                        points,
                        img_size=img_size,
                        point_size=point_size,
                        views=VIEWS_6,
                        mode=render_mode,
                    )
                if profile != "visible_control":
                    grid_3 = create_multiview_grid(views_3, cols=3)
                    render_3view_path = sample_dir / "image_3view.png"
                    grid_3.save(render_3view_path)
                    meta["inputs"]["image_3view"]["available"] = True

                    grid_6 = create_multiview_grid(views_6, cols=3)
                    render_6view_path = sample_dir / "image_6view.png"
                    grid_6.save(render_6view_path)
                    meta["inputs"]["image_6view"]["available"] = True

                if perturbed_points is not None:
                    point_size = 2 if perturbed_render_mode == "points" else 3
                    if profile == "visible_control":
                        single_view_pc = render_multiview(
                            points,
                            img_size=img_size,
                            point_size=point_size,
                            views=[SINGLE_VIEW],
                            mode=perturbed_render_mode,
                        )[SINGLE_VIEW]
                        single_view_pc.save(sample_dir / "single_view_pc.png")
                        meta["inputs"]["single_view_pc"]["available"] = True
                        single_view_perturbed = render_multiview(
                            perturbed_points,
                            img_size=img_size,
                            point_size=point_size,
                            views=[SINGLE_VIEW],
                            mode=perturbed_render_mode,
                        )[SINGLE_VIEW]
                        single_view_perturbed.save(sample_dir / "single_view_perturbed.png")
                        meta["inputs"]["single_view_perturbed"]["available"] = True
                    else:
                        views_3_pc = render_multiview(
                            points,
                            img_size=img_size,
                            point_size=point_size,
                            views=VIEWS_3,
                            mode=perturbed_render_mode,
                        )
                        views_6_pc = render_multiview(
                            points,
                            img_size=img_size,
                            point_size=point_size,
                            views=VIEWS_6,
                            mode=perturbed_render_mode,
                        )
                        views_3_perturbed = render_multiview(
                            perturbed_points,
                            img_size=img_size,
                            point_size=point_size,
                            views=VIEWS_3,
                            mode=perturbed_render_mode,
                        )
                        views_6_perturbed = render_multiview(
                            perturbed_points,
                            img_size=img_size,
                            point_size=point_size,
                            views=VIEWS_6,
                            mode=perturbed_render_mode,
                        )
                        create_multiview_grid(views_3_pc, cols=3).save(
                            sample_dir / "image_3view_pc.png"
                        )
                        create_multiview_grid(views_6_pc, cols=3).save(
                            sample_dir / "image_6view_pc.png"
                        )
                        create_multiview_grid(views_3_perturbed, cols=3).save(
                            sample_dir / "image_3view_perturbed.png"
                        )
                        create_multiview_grid(views_6_perturbed, cols=3).save(
                            sample_dir / "image_6view_perturbed.png"
                        )
                        meta["inputs"]["image_3view_pc"]["available"] = True
                        meta["inputs"]["image_6view_pc"]["available"] = True
                        meta["inputs"]["image_3view_perturbed"]["available"] = True
                        meta["inputs"]["image_6view_perturbed"]["available"] = True

            with meta_path.open("w") as f:
                json.dump(meta, f, indent=2)
            all_meta.append(meta)
            sample_idx += 1

            print(
                f"[{sample_idx}] profile={profile} leaves={meta['targets']['latent_primitive_count']} "
                f"depth={meta['structure']['tree_depth']} ops={meta['structure']['operation_histogram']} "
                f"surface_clusters={meta['quality']['surface_cluster_count_estimate']}"
            )

    index = {
        "dataset_name": "BoolGeom-Visual-Abduction",
        "schema_version": "boolgeom_meta_v1",
        "description": (
            "SDF-based Boolean Geometry dataset for probing surface perception "
            "versus hidden generative cause inference."
        ),
        "seed_base": int(seed),
        "seed_strategy": f"batch_{BATCH_SIZE}_sequential",
        "split": split,
        "profiles": list(profiles),
        "storage_layout": {
            "sample_dir": "{profile_id}/{sample_id}",
            "sample_metadata": "{profile_id}/{sample_id}/meta.json",
            "point_cloud": "{profile_id}/{sample_id}/point_cloud.ply",
            "point_cloud_perturbed": "{profile_id}/{sample_id}/point_cloud_perturbed.ply",
            "point_cloud_components": "{profile_id}/{sample_id}/point_cloud_components.ply",
            "image_3view": "{profile_id}/{sample_id}/image_3view.png",
            "image_3view_pc": "{profile_id}/{sample_id}/image_3view_pc.png",
            "image_3view_perturbed": "{profile_id}/{sample_id}/image_3view_perturbed.png",
            "image_6view": "{profile_id}/{sample_id}/image_6view.png",
            "image_6view_pc": "{profile_id}/{sample_id}/image_6view_pc.png",
            "image_6view_perturbed": "{profile_id}/{sample_id}/image_6view_perturbed.png",
            "single_view": "{profile_id}/{sample_id}/single_view.png",
            "single_view_pc": "{profile_id}/{sample_id}/single_view_pc.png",
            "single_view_perturbed": "{profile_id}/{sample_id}/single_view_perturbed.png",
        },
        "perturbations": {
            "enabled": bool(perturbations_enabled),
            "selection": "uniform_random_per_sample" if perturbations_enabled else "disabled",
            "candidate_types": list(perturbation_types),
            "perturbed_render_mode": perturbed_render_mode,
        },
        "count_range": list(count_range),
        "samples_per_profile": int(samples_per_profile),
        "n_points": int(n_points),
        "render_images": bool(render_images),
        "img_size": int(img_size),
        "render_mode": render_mode,
        "sample_method": sample_method,
        "mesh_resolution": int(mesh_resolution),
        "surface_jitter": float(surface_jitter),
        "point_attributes": {
            "normals": bool(point_attributes),
            "rgb": bool(point_attributes),
        },
        "total_samples": len(all_meta),
        "samples": all_meta,
    }
    with (output_path / "dataset_index.json").open("w") as f:
        json.dump(index, f, indent=2)
    print(f"Saved dataset index: {output_path / 'dataset_index.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SDF-based Boolean Geometry dataset")
    parser.add_argument("--output", default="data/boolgeom-visual-abduction")
    parser.add_argument("--samples-per-profile", type=int, default=25)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--max-count", type=int, default=4)
    parser.add_argument("--profiles", default="visible_control,union,intersection,difference",
                        help="Comma-separated profiles. Recommended: visible_control,union,intersection,difference.")
    parser.add_argument("--n-points", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--render-mode", default="sdf_shaded",
                        choices=[
                            "points",
                            "surface",
                            "depth",
                            "silhouette",
                            "sdf_shaded",
                            "sdf_depth",
                            "sdf_normal",
                            "sdf_silhouette",
                        ])
    parser.add_argument("--sample-method", default="grid", choices=["grid", "sdf"],
                        help="Point-cloud sampling method. 'grid' uses SDF grid zero crossings.")
    parser.add_argument("--mesh-resolution", type=int, default=96,
                        help="Grid resolution for --sample-method grid")
    parser.add_argument("--surface-jitter", type=float, default=0.35,
                        help="Small jitter before SDF reprojection for grid point clouds")
    parser.add_argument("--split", default="test",
                        help="Dataset split name written into each sample metadata")
    parser.add_argument("--perturbations",
                        default="voxel_quantization,surface_jitter,local_dropout,outlier_injection",
                        help="Comma-separated point-cloud perturbations sampled uniformly per sample")
    parser.add_argument("--perturbed-render-mode", default="surface",
                        choices=["points", "surface", "depth", "silhouette"],
                        help="Point-cloud renderer mode for perturbed image artifacts")
    parser.add_argument("--no-point-attributes", action="store_true",
                        help="Skip PLY normals/RGB colors for faster generation")
    parser.add_argument("--no-perturb", action="store_true",
                        help="Disable random perturbed point-cloud artifacts")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Generate a tiny fast dataset")
    args = parser.parse_args()

    if args.smoke:
        args.samples_per_profile = 2
        args.n_points = min(args.n_points, 1024)
        args.img_size = min(args.img_size, 160)
        args.max_count = min(args.max_count, 4)
        args.mesh_resolution = min(args.mesh_resolution, 56)

    profiles = [item.strip() for item in args.profiles.split(",") if item.strip()]
    perturbation_types = [item.strip() for item in args.perturbations.split(",") if item.strip()]
    generate_dataset(
        output_dir=args.output,
        samples_per_profile=args.samples_per_profile,
        count_range=(args.min_count, args.max_count),
        profiles=profiles,
        n_points=args.n_points,
        seed=args.seed,
        render_images=not args.no_render,
        img_size=args.img_size,
        render_mode=args.render_mode,
        sample_method=args.sample_method,
        mesh_resolution=args.mesh_resolution,
        point_attributes=not args.no_point_attributes,
        surface_jitter=args.surface_jitter,
        perturbations_enabled=not args.no_perturb,
        perturbation_types=perturbation_types,
        perturbed_render_mode=args.perturbed_render_mode,
        split=args.split,
    )


if __name__ == "__main__":
    main()
