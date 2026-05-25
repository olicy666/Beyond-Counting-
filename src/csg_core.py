"""Self-contained SDF-based CSG primitives and boolean trees.

This module intentionally keeps the geometry small and explicit. The goal is
not to be a production CAD kernel, but to provide a controllable testbed where
the hidden constructive program and the visible surface can be studied
separately.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


class PrimitiveType(str, Enum):
    SPHERE = "sphere"
    BOX = "box"
    CYLINDER = "cylinder"
    CONE = "cone"


class OpType(str, Enum):
    UNION = "union"
    INTERSECTION = "intersection"
    DIFFERENCE = "difference"


def rotation_matrix_xyz(euler_deg: Sequence[float]) -> np.ndarray:
    """Return an XYZ Euler rotation matrix."""
    x, y, z = np.deg2rad(np.asarray(euler_deg, dtype=np.float64))
    cx, cy, cz = np.cos([x, y, z])
    sx, sy, sz = np.sin([x, y, z])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def _as_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    if pts.shape[-1] != 3:
        raise ValueError("points must have shape (..., 3)")
    return pts


class CSGNode:
    """Base class for CSG tree nodes."""

    def sdf(self, points: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def expr(self) -> str:
        raise NotImplementedError

    def to_dict(self) -> Dict:
        raise NotImplementedError

    def leaves(self) -> List["PrimitiveNode"]:
        raise NotImplementedError

    def ops(self) -> List[OpType]:
        raise NotImplementedError

    def depth(self) -> int:
        raise NotImplementedError


@dataclass
class PrimitiveNode(CSGNode):
    prim_type: PrimitiveType
    center: np.ndarray
    params: Dict[str, float]
    rotation_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    id: int = 0
    _rot: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, dtype=np.float64)
        self._rot = rotation_matrix_xyz(self.rotation_deg)

    def _to_local(self, points: np.ndarray) -> np.ndarray:
        pts = _as_points(points)
        # If world = local @ R.T + center, then local = (world - center) @ R.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            local = (pts - self.center) @ self._rot
        return np.nan_to_num(local, nan=0.0, posinf=1e6, neginf=-1e6)

    def sdf(self, points: np.ndarray) -> np.ndarray:
        local = self._to_local(points)
        if self.prim_type == PrimitiveType.SPHERE:
            return _sdf_sphere(local, self.params["radius"])
        if self.prim_type == PrimitiveType.BOX:
            half_extents = np.array(
                [self.params["hx"], self.params["hy"], self.params["hz"]],
                dtype=np.float64,
            )
            return _sdf_box(local, half_extents)
        if self.prim_type == PrimitiveType.CYLINDER:
            return _sdf_cylinder(
                local,
                radius=self.params["radius"],
                half_height=self.params["half_height"],
            )
        if self.prim_type == PrimitiveType.CONE:
            return _sdf_cone_approx(
                local,
                radius=self.params["radius"],
                half_height=self.params["half_height"],
            )
        raise ValueError(f"unsupported primitive type: {self.prim_type}")

    def expr(self) -> str:
        return self.prim_type.value.title()

    def to_dict(self) -> Dict:
        return {
            "type": "primitive",
            "id": int(self.id),
            "prim_type": self.prim_type.value,
            "center": self.center.tolist(),
            "params": {k: float(v) for k, v in self.params.items()},
            "rotation_deg": [float(v) for v in self.rotation_deg],
        }

    def leaves(self) -> List["PrimitiveNode"]:
        return [self]

    def ops(self) -> List[OpType]:
        return []

    def depth(self) -> int:
        return 0


@dataclass
class OpNode(CSGNode):
    op: OpType
    left: CSGNode
    right: CSGNode

    def sdf(self, points: np.ndarray) -> np.ndarray:
        left = self.left.sdf(points)
        right = self.right.sdf(points)
        if self.op == OpType.UNION:
            return np.minimum(left, right)
        if self.op == OpType.INTERSECTION:
            return np.maximum(left, right)
        if self.op == OpType.DIFFERENCE:
            return np.maximum(left, -right)
        raise ValueError(f"unsupported op: {self.op}")

    def expr(self) -> str:
        name = {
            OpType.UNION: "Union",
            OpType.INTERSECTION: "Intersection",
            OpType.DIFFERENCE: "Difference",
        }[self.op]
        return f"{name}({self.left.expr()}, {self.right.expr()})"

    def to_dict(self) -> Dict:
        return {
            "type": "op",
            "op": self.op.value,
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
        }

    def leaves(self) -> List[PrimitiveNode]:
        return self.left.leaves() + self.right.leaves()

    def ops(self) -> List[OpType]:
        return [self.op] + self.left.ops() + self.right.ops()

    def depth(self) -> int:
        return 1 + max(self.left.depth(), self.right.depth())


@dataclass
class GroupNode(CSGNode):
    """A non-Boolean scene grouping for separated visible primitives."""

    children: Sequence[CSGNode]

    def __post_init__(self) -> None:
        if not self.children:
            raise ValueError("group node requires at least one child")

    def sdf(self, points: np.ndarray) -> np.ndarray:
        values = [child.sdf(points) for child in self.children]
        return np.minimum.reduce(values)

    def expr(self) -> str:
        return "Group(" + ", ".join(child.expr() for child in self.children) + ")"

    def to_dict(self) -> Dict:
        return {
            "type": "group",
            "children": [child.to_dict() for child in self.children],
        }

    def leaves(self) -> List[PrimitiveNode]:
        leaves: List[PrimitiveNode] = []
        for child in self.children:
            leaves.extend(child.leaves())
        return leaves

    def ops(self) -> List[OpType]:
        return []

    def depth(self) -> int:
        return 1 + max(child.depth() for child in self.children)


def _sdf_sphere(points: np.ndarray, radius: float) -> np.ndarray:
    return np.linalg.norm(points, axis=1) - radius


def _sdf_box(points: np.ndarray, half_extents: np.ndarray) -> np.ndarray:
    q = np.abs(points) - half_extents
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.maximum.reduce(q, axis=1), 0.0)
    return outside + inside


def _sdf_cylinder(points: np.ndarray, radius: float, half_height: float) -> np.ndarray:
    radial = np.linalg.norm(points[:, :2], axis=1)
    d = np.stack([radial - radius, np.abs(points[:, 2]) - half_height], axis=1)
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    inside = np.minimum(np.maximum(d[:, 0], d[:, 1]), 0.0)
    return outside + inside


def _sdf_cone_approx(points: np.ndarray, radius: float, half_height: float) -> np.ndarray:
    """A signed field for a capped cone aligned to +Z.

    This is an approximation rather than an exact Euclidean SDF, but its zero
    set is the finite cone surface, which is sufficient for controlled surface
    sampling and rendering.
    """
    radial = np.linalg.norm(points[:, :2], axis=1)
    z = points[:, 2]
    height = 2.0 * half_height
    # Base at -half_height has radius ``radius``; apex at +half_height has 0.
    radius_at_z = radius * (half_height - z) / max(height, 1e-8)
    side = radial - radius_at_z
    top = z - half_height
    bottom = -half_height - z
    return np.maximum.reduce([side, top, bottom])


def make_balanced_tree(nodes: Sequence[CSGNode], op: OpType) -> CSGNode:
    """Combine nodes with one repeated op using a balanced binary tree."""
    if not nodes:
        raise ValueError("at least one node is required")
    if len(nodes) == 1:
        return nodes[0]
    mid = len(nodes) // 2
    return OpNode(
        op=op,
        left=make_balanced_tree(nodes[:mid], op),
        right=make_balanced_tree(nodes[mid:], op),
    )


def op_histogram(node: CSGNode) -> Dict[str, int]:
    hist = {op.value: 0 for op in OpType}
    for op in node.ops():
        hist[op.value] += 1
    return hist


def primitive_histogram(node: CSGNode) -> Dict[str, int]:
    hist = {prim.value: 0 for prim in PrimitiveType}
    for leaf in node.leaves():
        hist[leaf.prim_type.value] += 1
    return hist


def iter_nodes(node: CSGNode) -> Iterable[CSGNode]:
    yield node
    if isinstance(node, OpNode):
        yield from iter_nodes(node.left)
        yield from iter_nodes(node.right)
    elif isinstance(node, GroupNode):
        for child in node.children:
            yield from iter_nodes(child)
