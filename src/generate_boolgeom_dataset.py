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
        voxel_ratio = float(rng.uniform(0.002, 0.006))
        voxel_size = voxel_ratio * scale
        origin = pts.min(axis=0)
        perturbed = np.round((pts - origin) / voxel_size) * voxel_size + origin
        params = {"voxel_ratio": voxel_ratio, "voxel_size": float(voxel_size)}
    elif perturbation_type == "surface_jitter":
        scale = _point_cloud_scale(pts)
        sigma_ratio = float(rng.uniform(0.004, 0.012))
        sigma = sigma_ratio * scale
        noise = rng.normal(loc=0.0, scale=sigma, size=pts.shape).astype(np.float32)
        perturbed = pts + noise
        params = {"sigma_ratio": sigma_ratio, "sigma": float(sigma)}
    elif perturbation_type == "local_dropout":
        drop_ratio = float(rng.uniform(0.05, 0.12))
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
        outlier_ratio = float(rng.uniform(0.02, 0.06))
        outlier_count = max(1, int(round(len(pts) * outlier_ratio)))
        mins = pts.min(axis=0)
        maxs = pts.max(axis=0)
        span = np.maximum(maxs - mins, 1e-3)
        margin = 0.15 * span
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
        offset = float(rng.uniform(0.06, 0.20))
        z_jitter = float(rng.uniform(-0.10, 0.10))
        center = [offset * math.cos(angle), offset * math.sin(angle), z_jitter]
        prim_type = _random_prim(rng)
        size = float(rng.uniform(0.38, 0.62))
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
        cutter_size = float(rng.uniform(0.35, 0.55))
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
    """Size parameters for an intersection clipper.

    Clippers are deliberately made large but anisotropic so they
    partially extend outside the base primitive, guaranteeing that
    each clipper leaves a visible geometric trace on the result.
    """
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
    """Recoverable intersection where each clipper protrudes from the base.

    The base primitive is centered at the origin. Clippers are placed with
    an offset that guarantees they partially stick out of the base in at
    least one direction, so every primitive leaves a visible cross-section
    trace. This makes the intersection count inferable from visual inspection.

    Key constraint: offset_magnitude >= clipper_radius - base_radius,
    so the clipper always extends beyond the base surface.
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
        clip_params = _intersect_clipper_params(clip_type, rng)

        clip_radius = clip_params.get("radius", clip_params.get("hx", 0.5))
        if clip_type == PrimitiveType.BOX:
            dims = sorted([clip_params["hx"], clip_params["hy"], clip_params["hz"]])
            clip_radius = dims[0]
        min_offset = max(clip_radius - base_size, 0.05)
        max_offset = min_offset + 0.20

        axis = (i - 1) % 3
        offset = float(rng.uniform(min_offset, max_offset))
        direction = float(rng.choice([-1, 1]))
        center = np.zeros(3, dtype=np.float64)
        center[axis] = direction * offset

        leaves.append(
            PrimitiveNode(
                prim_type=clip_type,
                center=center,
                params=clip_params,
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
                "description": "Rendered from perturbed point cloud with back-face culling.",
            },
            "image_6view": {
                "available": False,
                "format": "png",
                "layout": "six_view_grid",
                "views": VIEWS_6,
                "description": "Rendered from perturbed point cloud with back-face culling.",
            },
            "image_components": {
                "available": False,
                "format": "png",
                "layout": "three_view_grid",
                "views": VIEWS_3,
                "description": "Component-wise rendering with each primitive in a distinct color, showing the boolean structure.",
            },
        },
        "quality": {
            "surface_cluster_count_estimate": int(surface_components),
            "point_cloud_stats": point_cloud_stats(points),
        },
    }


def _compact_input_info(info: Dict) -> Dict:
    keep = ("available", "format", "layout", "views", "description")
    return {k: info[k] for k in keep if k in info}


def metadata_for_mode(meta: Dict, mode: str) -> Dict:
    """Return the metadata schema that should be written for a dataset mode."""
    if mode == "test":
        full_meta = dict(meta)
        full_meta["metadata_schema"] = "boolgeom_full_meta_v1"
        return full_meta
    if meta.get("metadata_schema") == "boolgeom_train_meta_v1":
        return meta

    profile = meta["profile"]
    inputs = meta.get("inputs", {})
    train_inputs = {
        "image_6view": _compact_input_info(inputs.get("image_6view", {})),
        "image_components": _compact_input_info(inputs.get("image_components", {})),
    }
    if "view_images" in inputs:
        train_inputs["view_images"] = _compact_input_info(inputs["view_images"])

    return {
        "sample_id": meta["sample_id"],
        "split": meta["split"],
        "schema_version": meta["schema_version"],
        "metadata_schema": "boolgeom_train_meta_v1",
        "profile": {
            "id": profile["id"],
            "name": profile["name"],
            "construction_type": profile["construction_type"],
            "is_boolean": bool(profile["is_boolean"]),
            "boolean_profile": profile["boolean_profile"],
            "subtype": profile["subtype"],
            "cause_visibility": profile["cause_visibility"],
        },
        "targets": {
            "latent_primitive_count": meta["targets"]["latent_primitive_count"],
            "visible_component_count": meta["targets"]["visible_component_count"],
            "surface_cause_gap": meta["targets"]["surface_cause_gap"],
        },
        "inputs": train_inputs,
        "training": {
            "primary_input": "image_6view",
            "oracle_feedback_input": "image_components",
            "primary_target": "targets.latent_primitive_count",
            "auxiliary_target": "profile.id",
            "reward_fields": [
                "targets.latent_primitive_count",
                "targets.visible_component_count",
                "targets.surface_cause_gap",
                "profile.id",
            ],
            "removed_oracle_fields": [
                "structure.program",
                "structure.primitive_types",
                "structure.primitive_histogram",
                "structure.operation_histogram",
                "quality.point_cloud_stats",
            ],
        },
        "audit": {
            "surface_cluster_count_estimate": meta.get("quality", meta.get("audit", {})).get(
                "surface_cluster_count_estimate"
            ),
        },
        "generation": {
            "generator": meta["generation"]["generator"],
            "generator_version": meta["generation"]["generator_version"],
            "mode": meta["generation"]["mode"],
            "seed": meta["generation"]["seed"],
            "sample_method": meta["generation"]["sample_method"],
            "n_points": meta["generation"]["n_points"],
            "mesh_resolution": meta["generation"]["mesh_resolution"],
            "surface_jitter": meta["generation"]["surface_jitter"],
            "render_images": meta["generation"]["render_images"],
            "img_size": meta["generation"]["img_size"],
            "render_mode": meta["generation"]["render_mode"],
            "point_size": meta["generation"].get("point_size"),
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
    point_size: int,
    sample_method: str,
    mesh_resolution: int,
    point_attributes: bool,
    surface_jitter: float,
    perturbations_enabled: bool,
    perturbation_types: Sequence[str],
    split: str,
    mode: str,
    resume: bool = False,
) -> None:
    if mode not in {"train", "test"}:
        raise ValueError(f"unknown generation mode: {mode}")
    train_mode = mode == "train"
    test_mode = mode == "test"
    write_perturbations = perturbations_enabled and test_mode
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    BATCH_SIZE = 20
    all_meta: List[Dict] = []
    sample_idx = 0
    skipped_count = 0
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
            batch_seed = seed + i
            sample_id = f"sample_{i + 1:06d}"
            sample_dir = profile_dir / sample_id
            meta_path = sample_dir / "meta.json"

            if resume and meta_path.is_file():
                with meta_path.open() as f:
                    meta = json.load(f)
                incomplete = False
                dir_6view = sample_dir / "6view"
                if not dir_6view.is_dir() or not all(
                    (dir_6view / f"view_{v}.png").is_file() for v in VIEWS_6
                ):
                    incomplete = True
                if train_mode and meta.get("profile", {}).get("is_boolean", False):
                    dir_comp = sample_dir / "components"
                    if not dir_comp.is_dir() or not all(
                        (dir_comp / f"view_{v}.png").is_file() for v in VIEWS_3
                    ):
                        incomplete = True
                if test_mode and meta.get("inputs", {}).get("image_3view", {}).get("available", False):
                    dir_3view = sample_dir / "3view"
                    if not dir_3view.is_dir() or not all(
                        (dir_3view / f"view_{v}.png").is_file() for v in VIEWS_3
                    ):
                        incomplete = True
                if not incomplete and test_mode:
                    if meta.get("inputs", {}).get("point_cloud", {}).get("available", False):
                        if not (sample_dir / "point_cloud.ply").is_file():
                            incomplete = True
                if incomplete:
                    print(f"[{sample_idx}] REGEN profile={profile} {sample_id} (incomplete, missing artifacts)")
                else:
                    all_meta.append(metadata_for_mode(meta, mode))
                    sample_idx += 1
                    skipped_count += 1
                    print(f"[{sample_idx}] SKIP profile={profile} {sample_id} (already exists)")
                    continue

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

            sample_dir.mkdir(parents=True, exist_ok=True)
            if test_mode:
                ply_path = sample_dir / "point_cloud.ply"
                normals = estimate_surface_normals(tree, points) if point_attributes else None
                colors = colorize_points(points, normals) if point_attributes else None
                write_ply(ply_path, points, normals=normals, colors=colors)
            else:
                normals = estimate_surface_normals(tree, points) if point_attributes else None
                colors = colorize_points(points, normals) if point_attributes else None

            perturbed_points = None
            perturbation_meta = {
                "enabled": False,
                "selection": "disabled",
                "candidate_types": list(perturbation_types),
            }
            if write_perturbations:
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

            comp_pts = None
            comp_rgb = None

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
                    if test_mode:
                        comp_ply_path = sample_dir / "point_cloud_components.ply"
                        write_ply(comp_ply_path, comp_pts, colors=comp_rgb)

            meta = sample_metadata(tree, profile_meta, points, sample_id, profile, split)
            meta["inputs"]["point_cloud"]["available"] = test_mode
            meta["perturbation"] = perturbation_meta
            if perturbed_points is not None:
                meta["inputs"]["point_cloud_perturbed"]["available"] = True
                meta["quality"]["perturbed_point_cloud_stats"] = point_cloud_stats(perturbed_points)
            if profile_meta["is_boolean"] and test_mode:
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
                "mode": mode,
                "seed": int(batch_seed),
                "sample_method": sample_method,
                "n_points": int(n_points),
                "mesh_resolution": int(mesh_resolution),
                "surface_jitter": float(surface_jitter),
                "perturbations": {
                    "enabled": bool(write_perturbations),
                    "selection": "uniform_random_per_sample" if write_perturbations else "disabled",
                    "candidate_types": list(perturbation_types),
                },
                "render_images": bool(render_images),
                "img_size": int(img_size),
                "render_mode": "points",
                "point_size": int(point_size),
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
                views_clean_6 = render_multiview(
                    points, img_size=img_size, point_size=point_size,
                    views=VIEWS_6, colors=colors if colors is not None else None,
                )
                dir_6view = sample_dir / "6view"
                dir_6view.mkdir(exist_ok=True)
                for view_name, view_img in views_clean_6.items():
                    view_img.save(dir_6view / f"view_{view_name}.png")
                meta["inputs"]["image_6view"]["available"] = True

                if train_mode:
                    meta["inputs"]["view_images"] = {
                        "available": True,
                        "format": "png",
                        "description": "Training images: final 6-view render plus optional oracle component views.",
                        "views_6view": list(views_clean_6.keys()),
                    }
                if test_mode:
                    views_clean_3 = render_multiview(
                        points, img_size=img_size, point_size=point_size,
                        views=VIEWS_3, colors=colors if colors is not None else None,
                    )
                    if perturbed_points is not None:
                        views_perturbed_3 = render_multiview(
                            perturbed_points, img_size=img_size, point_size=point_size,
                            views=VIEWS_3, colors=perturbed_colors if perturbed_colors is not None else None,
                        )
                        views_perturbed_6 = render_multiview(
                            perturbed_points, img_size=img_size, point_size=point_size,
                            views=VIEWS_6, colors=perturbed_colors if perturbed_colors is not None else None,
                        )
                    else:
                        views_perturbed_3 = None
                        views_perturbed_6 = None

                    dir_3view = sample_dir / "3view"
                    dir_3view.mkdir(exist_ok=True)
                    for view_name, view_img in views_clean_3.items():
                        view_img.save(dir_3view / f"view_{view_name}.png")
                    meta["inputs"]["image_3view"]["available"] = True
                    meta["inputs"]["view_images"] = {
                        "available": True,
                        "format": "png",
                        "description": "Individual view images for multi-image API input, organized in 3view/ and 6view/ subdirectories.",
                        "views_3view": list(views_clean_3.keys()),
                        "views_6view": list(views_clean_6.keys()),
                    }

                    if views_perturbed_3 is not None:
                        dir_3view_perturbed = sample_dir / "3view_perturbed"
                        dir_6view_perturbed = sample_dir / "6view_perturbed"
                        dir_3view_perturbed.mkdir(exist_ok=True)
                        dir_6view_perturbed.mkdir(exist_ok=True)
                        for view_name, view_img in views_perturbed_3.items():
                            view_img.save(dir_3view_perturbed / f"view_{view_name}.png")
                        for view_name, view_img in views_perturbed_6.items():
                            view_img.save(dir_6view_perturbed / f"view_{view_name}.png")
                        meta["inputs"]["image_3view_perturbed"] = {
                            "available": True,
                            "format": "png",
                            "layout": "three_view_grid",
                            "views": VIEWS_3,
                            "description": "Perturbed point cloud rendered from 3 views.",
                        }
                        meta["inputs"]["image_6view_perturbed"] = {
                            "available": True,
                            "format": "png",
                            "layout": "six_view_grid",
                            "views": VIEWS_6,
                            "description": "Perturbed point cloud rendered from 6 views.",
                        }

                if comp_pts is not None and comp_rgb is not None:
                    views_comp = render_multiview(
                        comp_pts, img_size=img_size, point_size=point_size,
                        views=VIEWS_3, colors=comp_rgb,
                    )
                    dir_comp = sample_dir / "components"
                    dir_comp.mkdir(exist_ok=True)
                    for view_name, view_img in views_comp.items():
                        view_img.save(dir_comp / f"view_{view_name}.png")
                    meta["inputs"]["image_components"] = {
                        "available": True,
                        "format": "png",
                        "layout": "three_view_grid",
                        "views": VIEWS_3,
                        "description": "Oracle component-wise render for training feedback and upper-bound diagnostics.",
                    }

            saved_meta = metadata_for_mode(meta, mode)
            with meta_path.open("w") as f:
                json.dump(saved_meta, f, indent=2)
            all_meta.append(saved_meta)
            sample_idx += 1

            print(
                f"[{sample_idx}] profile={profile} leaves={meta['targets']['latent_primitive_count']} "
                f"depth={meta['structure']['tree_depth']} ops={meta['structure']['operation_histogram']} "
                f"surface_clusters={meta['quality']['surface_cluster_count_estimate']}"
            )

    index = {
        "dataset_name": "BoolGeom-Visual-Abduction",
        "schema_version": "boolgeom_meta_v1",
        "metadata_schema": "boolgeom_train_meta_v1" if train_mode else "boolgeom_full_meta_v1",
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
            "image_3view": "{profile_id}/{sample_id}/3view/",
            "image_6view": "{profile_id}/{sample_id}/6view/",
            "image_3view_perturbed": "{profile_id}/{sample_id}/3view_perturbed/",
            "image_6view_perturbed": "{profile_id}/{sample_id}/6view_perturbed/",
            "image_components": "{profile_id}/{sample_id}/components/",
        },
        "mode": mode,
        "artifact_policy": {
            "train": "training/validation format: compact meta + final 6view + oracle component images",
            "test": "private-test/full-analysis format: point clouds, 3view/6view, perturbations, components, and full metadata",
        },
        "perturbations": {
            "enabled": bool(write_perturbations),
            "selection": "uniform_random_per_sample" if write_perturbations else "disabled",
            "candidate_types": list(perturbation_types),
        },
        "count_range": list(count_range),
        "samples_per_profile": int(samples_per_profile),
        "n_points": int(n_points),
        "render_images": bool(render_images),
        "img_size": int(img_size),
        "render_mode": "points",
        "point_size": int(point_size),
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
    resume_msg = f" (skipped {skipped_count} existing)" if resume and skipped_count > 0 else ""
    print(f"Saved dataset index: {output_path / 'dataset_index.json'} ({len(all_meta)} samples){resume_msg}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SDF-based Boolean Geometry dataset")
    parser.add_argument("--output", default="data/boolgeom-visual-abduction")
    parser.add_argument("--samples-per-profile", type=int, default=25)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--max-count", type=int, default=4)
    parser.add_argument("--profiles", default="visible_control,union,intersection,difference",
                        help="Comma-separated profiles. Recommended: visible_control,union,intersection,difference.")
    parser.add_argument("--n-points", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--point-size", type=int, default=3,
                        help="Point size in pixels for rendering")
    parser.add_argument("--sample-method", default="grid", choices=["grid", "sdf"],
                        help="Point-cloud sampling method. 'grid' uses SDF grid zero crossings.")
    parser.add_argument("--mesh-resolution", type=int, default=96,
                        help="Grid resolution for --sample-method grid")
    parser.add_argument("--surface-jitter", type=float, default=0.35,
                        help="Small jitter before SDF reprojection for grid point clouds")
    parser.add_argument("--split", default="train",
                        help="Dataset split name written into each sample metadata")
    parser.add_argument("--mode", default="train", choices=["train", "test"],
                        help=(
                            "Artifact policy: train writes the compact format used by both train and validation; "
                            "test writes full private-test/analysis artifacts."
                        ))
    parser.add_argument("--perturbations",
                        default="voxel_quantization,surface_jitter,local_dropout,outlier_injection",
                        help="Comma-separated point-cloud perturbations sampled uniformly per sample")
    parser.add_argument("--no-point-attributes", action="store_true",
                        help="Skip PLY normals/RGB colors for faster generation")
    parser.add_argument("--no-perturb", action="store_true",
                        help="Disable random perturbed point-cloud artifacts")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Generate a tiny fast dataset")
    parser.add_argument("--resume", action="store_true",
                        help="Skip samples that already have meta.json (resume interrupted generation)")
    parser.add_argument("--train-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.train_only:
        args.mode = "train"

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
        point_size=args.point_size,
        sample_method=args.sample_method,
        mesh_resolution=args.mesh_resolution,
        point_attributes=not args.no_point_attributes,
        surface_jitter=args.surface_jitter,
        perturbations_enabled=not args.no_perturb,
        perturbation_types=perturbation_types,
        split=args.split,
        mode=args.mode,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
