"""Turn analytic primitives into a single OpenCASCADE B-Rep solid.

1. **Base solid** - planes and exterior (boss) surfaces split an enlarged bounding box into
   cells.  A cell is material if the generalised winding number (Barill et al. 2018) of the
   oriented primitive inliers exceeds 1/2 at its interior.  The union of material cells is
   the half-space / stepped-prism / boss union of the part, with no per-part template.
2. **Features** - every full-circle interior cylinder or cone (bore, counterbore,
   countersink) is subtracted to its measured depth, or through the part when its end is open.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import build123d as bd
import numpy as np
from nanocct import TopoDS
from nanocct.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Splitter
from nanocct.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from nanocct.BRepCheck import BRepCheck_Analyzer
from nanocct.BRepClass3d import BRepClass3d_SolidClassifier
from nanocct.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from nanocct.gp import gp_Ax2, gp_Ax3, gp_Cylinder, gp_Dir, gp_Pln, gp_Pnt
from nanocct.NCollection import NCollection_List
from nanocct.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from nanocct.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_SOLID
from nanocct.TopExp import TopExp_Explorer
from scipy.spatial import cKDTree

from .metrics import shape_volume
from .normals import point_spacing
from .parity import material_side
from .primitives import (
    ConePrimitive,
    CylinderPrimitive,
    PlanePrimitive,
    Primitive,
    SpherePrimitive,
    orthonormal_basis,
)

FULL_CIRCLE_DEG = 270.0


@dataclass
class ReconstructionResult:
    part: bd.Part
    is_valid: bool
    num_solids: int
    volume: float
    num_faces: int
    num_cells: int
    num_features: int
    primitives: list[Primitive]
    step_path: str | None = None
    step_is_valid: bool | None = None
    step_volume_error: float | None = None


# --------------------------------------------------------------------------------------
# Oriented surface samples and winding numbers
# --------------------------------------------------------------------------------------


def _patch_samples(prim: Primitive, points: np.ndarray):
    """Inliers projected onto the primitive, outward normals and per-point area."""
    proj = prim.project(points[prim.inliers])
    k = min(8, len(proj) - 1)
    dist, _ = cKDTree(proj).query(proj, k=k + 1)
    area = np.pi * dist[:, -1] ** 2 / k
    area = np.minimum(area, 3.0 * np.median(area))
    return proj, prim.oriented_normals(proj), area


def winding_number(queries, points, normals, areas, min_dist, chunk: int = 256) -> np.ndarray:
    """Generalised winding number of an oriented, area-weighted point set."""
    out = np.empty(len(queries))
    flux = normals * areas[:, None]
    pf = np.einsum("ij,ij->i", points, flux)
    pp = np.einsum("ij,ij->i", points, points)
    for start in range(0, len(queries), chunk):
        q = queries[start : start + chunk]
        r2 = pp[None, :] - 2.0 * q @ points.T + np.einsum("ij,ij->i", q, q)[:, None]
        num = pf[None, :] - q @ flux.T
        r2 = np.maximum(r2, min_dist**2)
        out[start : start + chunk] = (num / (r2 * np.sqrt(r2))).sum(axis=1) / (4.0 * np.pi)
    return out


def _flip(prim: Primitive) -> Primitive:
    if isinstance(prim, PlanePrimitive):
        return replace(prim, normal=-prim.normal, offset=-prim.offset)
    return replace(prim, is_hole=not prim.is_hole)


def orient_patches(prims, patches, lo, hi, spacing, rng) -> tuple[list[Primitive], list]:
    """Flip whole patches until the winding field is as close to an indicator as possible.

    A correctly oriented closed surface has winding number 0 or 1 almost everywhere, so the
    energy ``sum min(|w|, |w - 1|)`` is minimised greedily over one sign per patch.
    """
    queries = rng.uniform(lo, hi, size=(1500, 3))
    fields = np.column_stack([winding_number(queries, *p, spacing) for p in patches])

    def energy(w):
        return float(np.minimum(np.abs(w), np.abs(w - 1.0)).sum())

    signs = np.ones(len(prims))
    total = fields.sum(axis=1)
    best = energy(total)
    for _ in range(2):
        for i in np.argsort([len(p.inliers) for p in prims]):
            trial = total - 2.0 * signs[i] * fields[:, i]
            value = energy(trial)
            if value < 0.98 * best:
                signs[i] *= -1
                total, best = trial, value
    prims = [p if s > 0 else _flip(p) for p, s in zip(prims, signs, strict=True)]
    patches = [(pt, n * s, a) for (pt, n, a), s in zip(patches, signs, strict=True)]
    return prims, patches


# --------------------------------------------------------------------------------------
# OpenCASCADE helpers
# --------------------------------------------------------------------------------------


def _pnt(v) -> gp_Pnt:
    return gp_Pnt(float(v[0]), float(v[1]), float(v[2]))


def _dir(v) -> gp_Dir:
    return gp_Dir(float(v[0]), float(v[1]), float(v[2]))


def _explore(shape, kind):
    explorer = TopExp_Explorer(shape, kind)
    found = []
    while explorer.More():
        found.append(explorer.Current())
        explorer.Next()
    return found


def _solids(shape):
    return [TopoDS.Solid(s) for s in _explore(shape, TopAbs_SOLID)]


def _shape_list(shapes) -> NCollection_List:
    out = NCollection_List[TopoDS.TopoDS_Shape]()
    for shape in shapes:
        out.Append(shape)
    return out


def _boolean(operation, arguments, tools):
    op = operation()
    op.SetArguments(_shape_list(arguments))
    op.SetTools(_shape_list(tools))
    op.Build()
    if not op.IsDone():
        raise RuntimeError(f"OpenCASCADE {operation.__name__} failed")
    return op.Shape()


def _unify(shape):
    unifier = ShapeUpgrade_UnifySameDomain(shape, True, True, True)
    unifier.Build()
    return unifier.Shape()


def _splitting_faces(prim: Primitive, centre: np.ndarray, reach: float):
    """Faces of the (suitably extended) primitive surface, used to cut the bounding box."""
    if isinstance(prim, PlanePrimitive):
        origin = centre - (centre @ prim.normal - prim.offset) * prim.normal
        plane = gp_Pln(_pnt(origin), _dir(prim.normal))
        return [BRepBuilderAPI_MakeFace(plane, -reach, reach, -reach, reach).Face()]
    if isinstance(prim, CylinderPrimitive):
        base = prim.center + ((centre - prim.center) @ prim.axis - reach) * prim.axis
        surface = gp_Cylinder(gp_Ax3(_pnt(base), _dir(prim.axis)), float(prim.radius))
        return [BRepBuilderAPI_MakeFace(surface, 0.0, 2 * np.pi, 0.0, 2 * reach).Face()]
    if isinstance(prim, SpherePrimitive):
        shape = BRepPrimAPI_MakeSphere(_pnt(prim.center), float(prim.radius)).Shape()
        return _explore(shape, TopAbs_FACE)
    axis = gp_Ax2(_pnt(prim.apex), _dir(prim.axis))
    shape = BRepPrimAPI_MakeCone(axis, 0.0, float(reach * np.tan(prim.half_angle)), float(reach)).Shape()
    return _explore(shape, TopAbs_FACE)[:1]


# --------------------------------------------------------------------------------------
# Base solid
# --------------------------------------------------------------------------------------


def _interior_samples(cell, rng, count: int = 48) -> np.ndarray:
    box = bd.Solid(cell).bounding_box()
    lo = np.array([box.min.X, box.min.Y, box.min.Z])
    hi = np.array([box.max.X, box.max.Y, box.max.Z])
    classifier = BRepClass3d_SolidClassifier(cell)
    found: list[np.ndarray] = []
    for _ in range(12):
        for p in rng.uniform(lo, hi, size=(count, 3)):
            classifier.Perform(_pnt(p), 1e-7)
            if classifier.State() == TopAbs_IN:
                found.append(p)
        if len(found) >= count:
            break
    return np.array(found[: 2 * count]).reshape(-1, 3)


def _inside_feature(prim, points: np.ndarray, pad: float) -> np.ndarray:
    """Points inside the void volume of a bore or countersink."""
    if isinstance(prim, CylinderPrimitive):
        q = points - prim.center
        t = q @ prim.axis
        rho = np.linalg.norm(q - np.outer(t, prim.axis), axis=1)
        return (rho < prim.radius + pad) & (t > prim.z_min - pad) & (t < prim.z_max + pad)
    q = points - prim.apex
    t = q @ prim.axis
    rho = np.linalg.norm(q - np.outer(t, prim.axis), axis=1)
    radius = np.maximum(t, 0.0) * np.tan(prim.half_angle)
    return (rho < radius + pad) & (t > prim.z_min - pad) & (t < prim.z_max + pad)


def _build_base(surfaces, features, oriented, lo, hi, spacing, rng):
    centre = 0.5 * (lo + hi)
    reach = float(np.linalg.norm(hi - lo))
    box = BRepPrimAPI_MakeBox(_pnt(lo), _pnt(hi)).Shape()
    tools = [f for prim in surfaces for f in _splitting_faces(prim, centre, reach)]
    cells = _solids(_boolean(BRepAlgoAPI_Splitter, [box], tools)) if tools else _solids(box)

    material = []
    for cell in cells:
        samples = _interior_samples(cell, rng)
        if not len(samples):
            continue
        outside_features = np.ones(len(samples), dtype=bool)
        for feature in features:
            outside_features &= ~_inside_feature(feature, samples, 0.25)
        if outside_features.any():
            samples = samples[outside_features]
        w = winding_number(samples, *oriented, spacing)
        if np.mean(w > 0.5) > 0.5:
            material.append(cell)
    if not material:
        raise RuntimeError("no material cells found; are the primitives consistently oriented?")

    fused = material[0]
    if len(material) > 1:
        fused = _unify(_boolean(BRepAlgoAPI_Fuse, material[:1], material[1:]))
    return max(_solids(fused), key=shape_volume), len(cells)


# --------------------------------------------------------------------------------------
# Bores, counterbores and countersinks
# --------------------------------------------------------------------------------------


def _snap_to_plane(origin, axis, t, planes, tol) -> float:
    """Replace a measured axial end by the intersection with a nearby perpendicular plane."""
    best, best_gap = t, tol
    for plane in planes:
        cos = float(plane.normal @ axis)
        if abs(cos) < np.cos(np.radians(5)):
            continue
        hit = (plane.offset - plane.normal @ origin) / cos
        if abs(hit - t) < best_gap:
            best, best_gap = float(hit), abs(hit - t)
    return best


def _cap_position(cylinder, cap_points, t_end, spacing) -> float | None:
    """Axial position of an end face, from the points lying within the cylinder radius.

    Returns None unless the points near the end are concentrated in one axial layer.
    """
    q = cap_points - cylinder.center
    t = q @ cylinder.axis
    rho = np.linalg.norm(q - np.outer(t, cylinder.axis), axis=1)
    near = t[(rho < cylinder.radius - 0.6) & (np.abs(t - t_end) < 3.0 * spacing)]
    if len(near) < 8:
        return None
    layer = near[np.abs(near - np.median(near)) < 0.6]
    if len(layer) < max(8, 0.5 * len(near)):
        return None
    return float(np.median(layer))


def _inferred_caps(prims, points, spacing) -> list[PlanePrimitive]:
    """Planes at cylinder ends where no planar face was segmented.

    A narrow step annulus or a shallow counterbore floor can consist of edge points only,
    yet every finite cylinder ends somewhere.  These planes subdivide the cells, and the
    points found on them join the winding-number evidence.
    """
    curved = [p.inliers for p in prims if not isinstance(p, PlanePrimitive)]
    free = np.ones(len(points), dtype=bool)
    if curved:
        free[np.concatenate(curved)] = False
    free_ids = np.flatnonzero(free)
    planes = [p for p in prims if isinstance(p, PlanePrimitive)]

    ends = []
    for cyl in prims:
        if isinstance(cyl, CylinderPrimitive) and cyl.coverage >= 90.0:
            for t in (cyl.z_min, cyl.z_max):
                ends.append((cyl, t, _cap_position(cyl, points[free_ids], t, spacing)))
    caps: list[PlanePrimitive] = []
    # Ends with direct evidence first, so that bare extents cannot displace them.
    for cyl, t, measured in sorted(ends, key=lambda e: e[2] is None):
        t_cap = t if measured is None else measured
        tol = 2.0 if measured is None else 1.0
        if _snap_to_plane(cyl.center, cyl.axis, t_cap, planes + caps, tol) != t_cap:
            continue
        offset = float(cyl.axis @ (cyl.center + t_cap * cyl.axis))
        q = points[free_ids] - cyl.center
        rho = np.linalg.norm(q - np.outer(q @ cyl.axis, cyl.axis), axis=1)
        on = (np.abs(points[free_ids] @ cyl.axis - offset) < 0.4) & (rho < cyl.radius)
        inliers = free_ids[on] if measured is not None else np.empty(0, dtype=int)
        caps.append(PlanePrimitive(cyl.axis, offset, inliers))
    return caps


def _oriented_caps(prims, caps, points, spacing) -> list[PlanePrimitive]:
    """Caps with enough support, their normals turned out of the material by ray parity."""
    supported = [c for c in caps if len(c.inliers) >= 12]
    if not supported:
        return []
    side = material_side(prims + supported, points, spacing)[len(prims) :]
    return [c if value > 0 else _flip(c) for c, value in zip(supported, side, strict=True)]


def _is_open(base_classifier, origin, axis, t_end, direction, radius, clearance) -> bool:
    """True if the space just beyond a bore end lies outside the base solid."""
    e1, e2 = orthonormal_basis(axis)
    centre = origin + (t_end + direction * clearance) * axis
    ring = [centre] + [centre + 0.6 * radius * d for d in (e1, -e1, e2, -e2)]
    outside = 0
    for p in ring:
        base_classifier.Perform(_pnt(p), 1e-7)
        outside += base_classifier.State() != TopAbs_IN
    return outside > len(ring) // 2


def _is_covered(feature, others, t_end, direction, radius, depth) -> bool:
    """True if the space just beyond a bore end is already void because of other features."""
    origin = feature.apex if isinstance(feature, ConePrimitive) else feature.center
    e1, e2 = orthonormal_basis(feature.axis)
    centre = origin + (t_end + direction * depth) * feature.axis
    ring = np.array([centre] + [centre + 0.95 * radius * d for d in (e1, -e1, e2, -e2)])
    covered = np.zeros(len(ring), dtype=bool)
    for other in others:
        covered |= _inside_feature(other, ring, 0.3)
    return bool(covered.all())


def _feature_tool(feature, others, base_classifier, planes, cap_points, spacing, reach):
    """Solid to subtract for one bore or countersink."""
    is_cone = isinstance(feature, ConePrimitive)
    origin = feature.apex if is_cone else feature.center
    ends = []
    for t, direction in ((feature.z_min, -1.0), (feature.z_max, 1.0)):
        # Direct evidence of a blind floor beats the sampled wall extent.
        floor = None if is_cone else _cap_position(feature, cap_points, t, spacing)
        if floor is None:
            snapped = _snap_to_plane(origin, feature.axis, t, planes, max(2.0 * spacing, 1.5))
        else:
            snapped, t = _snap_to_plane(origin, feature.axis, floor, planes, 0.6), floor
        radius = snapped * np.tan(feature.half_angle) if is_cone else feature.radius
        clearance = 0.3 if floor is not None or snapped != t else 2.0 * spacing
        if _is_open(base_classifier, origin, feature.axis, snapped, direction, radius, clearance):
            # Overshoot the face so that no sliver remains; cones only need a little.
            snapped += direction * (2.0 * spacing if is_cone else reach)
        elif _is_covered(feature, others, snapped, direction, radius, 2.0 * spacing):
            # Junction with a countersink or crossing bore: sampled extents stop just short.
            snapped += direction * 2.0 * spacing
        ends.append(snapped)
    t0, t1 = ends
    axis = gp_Ax2(_pnt(origin + t0 * feature.axis), _dir(feature.axis))
    if is_cone:
        slope = np.tan(feature.half_angle)
        return BRepPrimAPI_MakeCone(
            axis, float(max(t0, 0.0) * slope), float(t1 * slope), float(t1 - t0)
        ).Shape()
    return BRepPrimAPI_MakeCylinder(axis, float(feature.radius), float(t1 - t0)).Shape()


def _is_feature(prim: Primitive) -> bool:
    return (
        isinstance(prim, (CylinderPrimitive, ConePrimitive))
        and prim.is_hole
        and prim.coverage >= FULL_CIRCLE_DEG
    )


def _assemble(prims, caps, points, oriented, lo, hi, spacing, rng):
    """Base solid minus features.  Returns ``(shape, number of cells, number of features)``."""
    features = [p for p in prims if _is_feature(p)]
    surfaces = [p for p in prims if not _is_feature(p)]
    surfaces += [c for c in caps if len(c.inliers) < 12]
    # Points not explained by any curved surface: evidence for blind floors.
    curved = [p.inliers for p in prims if not isinstance(p, PlanePrimitive)]
    cap_points = np.delete(points, np.concatenate(curved), axis=0) if curved else points
    base, num_cells = _build_base(surfaces, features, oriented, lo, hi, spacing, rng)

    solid = base
    if features:
        planes = [p for p in prims if isinstance(p, PlanePrimitive)]
        classifier = BRepClass3d_SolidClassifier(base)
        reach = float(np.linalg.norm(hi - lo))
        tools = [
            _feature_tool(
                f, [g for g in features if g is not f], classifier, planes, cap_points, spacing, reach
            )
            for f in features
        ]
        solid = _unify(_boolean(BRepAlgoAPI_Cut, [base], tools))
    return solid, num_cells, len(features)


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def reconstruct_brep(
    primitives: list[Primitive],
    points: np.ndarray,
    step_path: str | Path | None = None,
    seed: int = 0,
) -> ReconstructionResult:
    """Build a solid from ``primitives`` whose ``inliers`` index into ``points``."""
    points = np.asarray(points, dtype=float)
    prims = [p for p in primitives if len(p.inliers) >= 9]
    if not prims:
        raise ValueError("no primitives with enough inliers")
    rng = np.random.default_rng(seed)
    spacing = point_spacing(points)

    caps = _inferred_caps(prims, points, spacing)
    evidence = _oriented_caps(prims, caps, points, spacing)
    num_segmented = len(prims)
    prims = prims + evidence

    patches = [_patch_samples(p, points) for p in prims]
    cloud = np.vstack([p[0] for p in patches])
    pad = 0.06 * np.ptp(cloud, axis=0) + 3.0 * spacing
    lo, hi = cloud.min(axis=0) - pad, cloud.max(axis=0) + pad
    prims, patches = orient_patches(prims, patches, lo, hi, spacing, rng)
    oriented = tuple(np.concatenate([p[i] for p in patches]) for i in range(3))

    # OpenCASCADE can return an invalid solid when a spurious curved surface grazes others.
    # Retry without the weakest curved surface until the result checks out.
    weak = sorted(
        (i for i, p in enumerate(prims) if not isinstance(p, PlanePrimitive) and not _is_feature(p)),
        key=lambda i: len(prims[i].inliers),
    )
    for skipped in range(len(weak) + 1):
        dropped = set(weak[:skipped])
        active = [p for i, p in enumerate(prims) if i not in dropped]
        solid, num_cells, num_features = _assemble(
            active, caps, points, oriented, lo, hi, spacing, np.random.default_rng(seed)
        )
        if all(BRepCheck_Analyzer(s).IsValid() for s in _solids(solid)):
            break

    solids = _solids(solid)
    if not solids:
        raise RuntimeError("reconstruction produced no solid")
    main = max(solids, key=shape_volume)
    part = bd.Part(children=[bd.Solid(main)])
    result = ReconstructionResult(
        part=part,
        is_valid=bool(BRepCheck_Analyzer(main).IsValid()),
        num_solids=len(solids),
        volume=shape_volume(main),
        num_faces=len(_explore(main, TopAbs_FACE)),
        num_cells=num_cells,
        num_features=num_features,
        primitives=prims[:num_segmented],
    )
    if step_path is not None:
        _write_step(result, main, Path(step_path))
    return result


def _write_step(result: ReconstructionResult, solid, path: Path) -> None:
    """Export to STEP, reload and record validity and volume drift of the round trip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not bd.export_step(bd.Solid(solid), str(path)):
        raise OSError(f"could not write STEP file: {path}")
    reloaded = bd.import_step(str(path))
    solids = _solids(reloaded.wrapped)
    result.step_path = str(path)
    result.step_is_valid = len(solids) == 1 and bool(BRepCheck_Analyzer(solids[0]).IsValid())
    total = sum(shape_volume(s) for s in solids)
    result.step_volume_error = abs(total - result.volume) / result.volume
