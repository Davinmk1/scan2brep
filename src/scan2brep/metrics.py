"""Evaluation against a reference B-Rep: volume IoU, surface distance and parameter error."""

from __future__ import annotations

from dataclasses import dataclass

import build123d as bd
import numpy as np
import trimesh
from nanocct.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from nanocct.BRepBuilderAPI import BRepBuilderAPI_Transform
from nanocct.BRepGProp import BRepGProp
from nanocct.gp import gp_Trsf, gp_Vec
from nanocct.GProp import GProp_GProps
from nanocct.NCollection import NCollection_List__TopoDS_Shape

from .primitives import ConePrimitive, CylinderPrimitive, Primitive, SpherePrimitive
from .synthetic import brep_to_mesh, sample_surface


def shape_volume(shape) -> float:
    """Exact B-Rep volume of an OpenCASCADE or build123d shape."""
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(getattr(shape, "wrapped", shape), props)
    return float(props.Mass())


def _translated(shape, offset: float, direction: tuple[float, float, float] = (0.577, 0.578, 0.577)):
    move = gp_Trsf()
    dx, dy, dz = direction
    move.SetTranslation(gp_Vec(dx * offset, dy * offset, dz * offset))
    return BRepBuilderAPI_Transform(shape, move, True).Shape()


def _solids_clearly_overlap(reference: bd.Shape, candidate: bd.Shape) -> bool:
    """Fast sanity check detecting false-zero OCCT intersections on nearly identical solids."""
    ra, rb = reference.bounding_box(), candidate.bounding_box()
    if (
        ra.max.X < rb.min.X
        or rb.max.X < ra.min.X
        or ra.max.Y < rb.min.Y
        or rb.max.Y < ra.min.Y
        or ra.max.Z < rb.min.Z
        or rb.max.Z < ra.min.Z
    ):
        return False
    mesh_a = brep_to_mesh(reference)
    mesh_b = brep_to_mesh(candidate)
    # Sample interior points of A slightly inward along negative face normals
    centers = mesh_a.triangles_center
    normals = mesh_a.face_normals
    step = max(1, len(centers) // 48)
    probes = centers[::step] - 0.1 * normals[::step]
    in_a = mesh_a.contains(probes)
    if not np.any(in_a):
        return False
    return bool(np.any(mesh_b.contains(probes[in_a])))


def _boolean_volume(op_cls, a, b, fuzzy: float = 0.0) -> tuple[bool, float]:
    op = op_cls()
    args = NCollection_List__TopoDS_Shape()
    args.Append(a)
    tools = NCollection_List__TopoDS_Shape()
    tools.Append(b)
    op.SetArguments(args)
    op.SetTools(tools)
    if fuzzy > 0.0:
        op.SetFuzzyValue(fuzzy)
    op.Build()
    if not op.IsDone() or op.HasErrors():
        return False, 0.0
    return True, shape_volume(op.Shape())


def brep_iou(reference: bd.Shape, candidate: bd.Shape) -> float:
    """``vol(ref & rec) / vol(ref + rec)`` from exact boolean operations.

    OpenCASCADE booleans between nearly coincident solids occasionally fail silently (either
    returning inconsistent volumes or degenerate disjoint results with ``common == 0``), so
    the intersection is checked against union, difference, and a fast mesh overlap guard.
    """
    a = reference.wrapped
    volume_a = shape_volume(a)
    overlap_checked: bool | None = None
    attempts = (
        (0.0, (0.577, 0.578, 0.577), 0.0),
        (2e-4, (0.577, 0.578, 0.577), 0.0),
        (1e-3, (0.577, 0.578, 0.577), 0.0),
        (5e-3, (0.577, 0.578, 0.577), 0.0),
        (1.5e-2, (0.61, -0.53, 0.59), 1e-4),
        (2.5e-2, (-0.49, 0.67, -0.56), 2e-4),
    )
    for offset, direction, fuzzy in attempts:
        b = _translated(candidate.wrapped, offset, direction) if offset else candidate.wrapped
        volume_b = shape_volume(b)
        if fuzzy == 0.0:
            common = shape_volume(BRepAlgoAPI_Common(a, b).Shape())
            union = shape_volume(BRepAlgoAPI_Fuse(a, b).Shape())
            difference = shape_volume(BRepAlgoAPI_Cut(a, b).Shape())
            ok = True
        else:
            ok1, common = _boolean_volume(BRepAlgoAPI_Common, a, b, fuzzy)
            ok2, union = _boolean_volume(BRepAlgoAPI_Fuse, a, b, fuzzy)
            ok3, difference = _boolean_volume(BRepAlgoAPI_Cut, a, b, fuzzy)
            ok = ok1 and ok2 and ok3
        if not ok or union <= 0.0:
            continue
        tol = 1e-3 * volume_a
        consistent = (
            abs(union - (volume_a + volume_b - common)) < tol
            and abs(difference - (volume_a - common)) < tol
        )
        if not consistent:
            continue
        if common <= 1e-6 * volume_a:
            if overlap_checked is None:
                overlap_checked = _solids_clearly_overlap(reference, candidate)
            if overlap_checked:
                continue
        return common / union
    raise RuntimeError("OpenCASCADE booleans are inconsistent for this pair of solids")


def surface_distance(reference: bd.Shape, candidate: bd.Shape, samples: int = 10000, seed: int = 0):
    """Symmetric Chamfer and Hausdorff distance using exact point-to-triangle queries.

    Chamfer is the mean of the two directed mean distances; Hausdorff the sampled maximum.
    """
    rng = np.random.default_rng(seed)
    meshes = [brep_to_mesh(reference), brep_to_mesh(candidate)]
    directed = []
    for source, target in (meshes, meshes[::-1]):
        pts, _ = sample_surface(source, samples, rng)
        _, dist, _ = trimesh.proximity.closest_point(target, pts)
        directed.append(dist)
    chamfer = 0.5 * (directed[0].mean() + directed[1].mean())
    return float(chamfer), float(max(directed[0].max(), directed[1].max()))


@dataclass
class Feature:
    """Analytic curved surface read from a reference B-Rep."""

    kind: str
    point: np.ndarray
    axis: np.ndarray | None
    size: float  # radius (cylinder, sphere) or half angle in radians (cone)
    is_hole: bool


def _vec(v) -> np.ndarray:
    return np.array([v.X(), v.Y(), v.Z()])


def reference_features(shape: bd.Shape) -> list[Feature]:
    """Distinct cylinders, cones and spheres of a B-Rep with their material side."""
    features: list[Feature] = []
    for face in shape.faces():
        kind = face.geom_type
        if kind not in (bd.GeomType.CYLINDER, bd.GeomType.CONE, bd.GeomType.SPHERE):
            continue
        adaptor = face.geom_adaptor()
        sample = face.position_at(0.5, 0.5)
        normal = face.normal_at(sample)
        p = np.array([sample.X, sample.Y, sample.Z])
        n = np.array([normal.X, normal.Y, normal.Z])
        if kind == bd.GeomType.SPHERE:
            centre = _vec(adaptor.Sphere().Location())
            feature = Feature("sphere", centre, None, adaptor.Sphere().Radius(), n @ (p - centre) < 0)
        else:
            surface = adaptor.Cylinder() if kind == bd.GeomType.CYLINDER else adaptor.Cone()
            origin = _vec(surface.Axis().Location())
            axis = _vec(surface.Axis().Direction())
            radial = (p - origin) - ((p - origin) @ axis) * axis
            hole = bool(n @ radial < 0)
            if kind == bd.GeomType.CYLINDER:
                feature = Feature("cylinder", origin, axis, surface.Radius(), hole)
            else:
                apex = _vec(surface.Apex())
                feature = Feature("cone", apex, axis, abs(surface.SemiAngle()), hole)
        if not any(_same_feature(feature, f) for f in features):
            features.append(feature)
    return features


def _line_distance(point, origin, axis) -> float:
    q = point - origin
    return float(np.linalg.norm(q - (q @ axis) * axis))


def _same_feature(a: Feature, b: Feature) -> bool:
    if a.kind != b.kind or a.is_hole != b.is_hole or abs(a.size - b.size) > 1e-6:
        return False
    if a.axis is None:
        return bool(np.linalg.norm(a.point - b.point) < 1e-6)
    return abs(a.axis @ b.axis) > 1 - 1e-9 and _line_distance(a.point, b.point, b.axis) < 1e-6


def parameter_errors(primitives: list[Primitive], features: list[Feature]) -> dict:
    """Match detected curved primitives to reference features and report their errors.

    A detection matches a feature of the same type and material side whose axis (or centre)
    and size are close.  ``recall`` is the fraction of reference features matched.
    """
    curved = (CylinderPrimitive, ConePrimitive, SpherePrimitive)
    detections = [p for p in primitives if isinstance(p, curved)]
    rows, matched, spurious = [], set(), 0
    for prim in detections:
        best = None
        for index, f in enumerate(features):
            if f.kind != prim.kind or f.is_hole != prim.is_hole:
                continue
            angle = 0.0
            if isinstance(prim, SpherePrimitive):
                position = float(np.linalg.norm(prim.center - f.point))
                size_error = abs(prim.radius - f.size)
            else:
                angle = float(np.degrees(np.arccos(min(1.0, abs(prim.axis @ f.axis)))))
                if isinstance(prim, CylinderPrimitive):
                    position = _line_distance(prim.center, f.point, f.axis)
                    size_error = abs(prim.radius - f.size)
                else:
                    position = float(np.linalg.norm(prim.apex - f.point))
                    size_error = float(np.degrees(abs(prim.half_angle - f.size)))
            limit = 15.0 if isinstance(prim, ConePrimitive) else 2.0
            if angle < 10 and position < 3 and size_error < limit:
                score = position + size_error + angle
                if best is None or score < best[0]:
                    best = (score, index, angle, position, size_error)
        if best is None:
            spurious += 1
            continue
        _, index, angle, position, size_error = best
        matched.add(index)
        rows.append(
            {
                "kind": prim.kind,
                "is_hole": bool(prim.is_hole),
                "size_error": size_error,
                "position_error_mm": position,
                "axis_error_deg": None if isinstance(prim, SpherePrimitive) else angle,
            }
        )
    return {
        "matches": rows,
        "recall": len(matched) / len(features) if features else 1.0,
        "spurious": spurious,
        "num_reference": len(features),
    }
