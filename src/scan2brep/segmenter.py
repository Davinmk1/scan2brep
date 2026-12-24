"""Sequential multi-primitive RANSAC with refitting, merging and geometric regularisation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .normals import estimate_noise, point_spacing
from .parity import material_side
from .primitives import (
    SAMPLE_SIZE,
    ConePrimitive,
    CylinderPrimitive,
    PlanePrimitive,
    Primitive,
    SpherePrimitive,
    build_primitive,
    finalize,
    hypotheses,
    local_samples,
    neighbor_table,
    orthonormal_basis,
    refine_primitive,
    score_hypotheses,
)

KINDS = ("plane", "cylinder", "sphere", "cone")
ITERATIONS = {"plane": 400, "cylinder": 900, "sphere": 300, "cone": 600}
# Occam weighting: a model with more degrees of freedom must explain more points to win.
PREFERENCE = {"plane": 1.0, "cylinder": 0.97, "sphere": 0.92, "cone": 0.90}


class _Context:
    """Per-cloud quantities shared by all extraction steps."""

    def __init__(self, points, normals, dist_tol, cos_tol):
        self.points = points
        self.normals = normals
        self.cos_tol = cos_tol
        self.spacing = point_spacing(points)
        self.noise = estimate_noise(points)
        self.dist_tol = dist_tol or float(np.clip(2.6 * self.noise + 0.05, 0.15, 0.9))
        self.diag = float(np.linalg.norm(np.ptp(points, axis=0)))
        dist, idx = cKDTree(points).query(points, k=min(13, len(points)))
        rows = np.repeat(np.arange(len(points)), idx.shape[1] - 1)
        cols, lengths = idx[:, 1:].ravel(), dist[:, 1:].ravel()
        keep = lengths <= 3.0 * self.spacing
        self.graph = csr_matrix(
            (np.ones(keep.sum()), (rows[keep], cols[keep])), shape=(len(points), len(points))
        )

    def largest_component(self, indices: np.ndarray) -> np.ndarray:
        if len(indices) == 0:
            return indices
        sub = self.graph[indices][:, indices]
        _, labels = connected_components(sub, directed=False)
        return indices[labels == np.bincount(labels).argmax()]

    def inliers(self, prim: Primitive, pool: np.ndarray) -> np.ndarray:
        mask = prim.consistent(self.points[pool], self.normals[pool], self.dist_tol, self.cos_tol)
        return self.largest_component(pool[mask])


def _two_plane_share(indices: np.ndarray, ctx: _Context, n_iter: int = 150) -> float:
    """Fraction of a point set that the best two planes (greedy RANSAC) account for."""
    rng = np.random.default_rng(0)
    if len(indices) > 800:
        indices = rng.choice(indices, size=800, replace=False)
    pts, nrm = ctx.points[indices], ctx.normals[indices]
    total, explained = len(pts), 0
    for _ in range(2):
        if len(pts) < 3:
            break
        local = local_samples(neighbor_table(pts, 64), 3, n_iter, rng)
        params, valid = hypotheses("plane", pts[local], nrm[local], ctx.diag)
        if not valid.any():
            break
        params = tuple(a[valid] for a in params)
        scores = score_hypotheses("plane", params, pts, nrm, ctx.dist_tol, ctx.cos_tol)
        plane = build_primitive("plane", params, int(np.argmax(scores)))
        mask = plane.consistent(pts, nrm, ctx.dist_tol, ctx.cos_tol)
        if mask.sum() >= 3:
            plane = refine_primitive(plane, pts[mask], max_nfev=20)
            mask = plane.consistent(pts, nrm, ctx.dist_tol, ctx.cos_tol)
        explained += int(mask.sum())
        pts, nrm = pts[~mask], nrm[~mask]
    return explained / total


def _quality(prim: Primitive, indices: np.ndarray, ctx: _Context) -> float:
    """MSAC-style support: each point counts ``1 - (d / tol)^2`` if it is compatible."""
    pts = ctx.points[indices]
    mask = prim.consistent(pts, ctx.normals[indices], ctx.dist_tol, ctx.cos_tol)
    return float(np.sum(1.0 - (prim.signed_distance(pts[mask]) / ctx.dist_tol) ** 2))


def _cylinder_explains(sphere: SpherePrimitive, ctx: _Context) -> bool:
    """A short boss or counterbore is nearly spherical; prefer the cylinder if it fits.

    On a genuine spherical cap a cylinder only explains a narrow band (about a quarter of a
    hemisphere), far below the threshold.
    """
    idx = sphere.inliers
    normals = ctx.normals[idx]
    axis = np.linalg.eigh(normals.T @ normals)[1][:, 0]
    cylinder = CylinderPrimitive(sphere.center, axis, sphere.radius)
    cylinder = refine_primitive(cylinder, ctx.points[idx], max_nfev=60)
    return _quality(cylinder, idx, ctx) >= 0.65 * _quality(sphere, idx, ctx)


def _plausible(prim: Primitive, ctx: _Context) -> bool:
    """Reject fits that are degenerate or typical of smoothed normals along sharp edges."""
    # Occam: e.g. a 45 degree cone can swallow two adjacent box faces.  A genuine curved
    # surface only yields narrow tangent strips to any pair of planes.
    if prim.kind != "plane" and _two_plane_share(prim.inliers, ctx) > 0.85:
        return False
    if isinstance(prim, CylinderPrimitive):
        if not 1.5 <= prim.radius <= 0.75 * ctx.diag or prim.coverage < 55.0:
            return False
        # A sharp edge under PCA smoothing looks like a small-radius partial fillet.
        if prim.radius < 4.0 * ctx.spacing and prim.coverage < 200.0:
            return False
    if isinstance(prim, SpherePrimitive):
        if not 2.0 <= prim.radius <= 0.6 * ctx.diag:
            return False
        spread = np.linalg.eigvalsh(np.cov((ctx.points[prim.inliers] - prim.center).T / prim.radius))
        if spread[0] < 0.015 or _cylinder_explains(prim, ctx):
            return False
    if isinstance(prim, ConePrimitive):
        if not np.radians(12) <= prim.half_angle <= np.radians(70) or prim.coverage < 200.0:
            return False
        # A nearly flat cone can mimic a small planar annulus; prefer the simpler model.
        pts = ctx.points[prim.inliers]
        singular = np.linalg.svd(pts - pts.mean(axis=0), compute_uv=False)
        if singular[-1] / np.sqrt(len(pts)) < 1.6 * max(prim.rms_error, ctx.noise):
            return False
    return True


def _best_of_kind(kind: str, pool: np.ndarray, ctx: _Context, table, rng, min_inliers):
    """Best plausible primitive of one type among the unexplained points."""
    pts, nrm = ctx.points[pool], ctx.normals[pool]
    local = local_samples(table, SAMPLE_SIZE[kind], ITERATIONS[kind], rng)
    params, valid = hypotheses(kind, pts[local], nrm[local], 0.75 * ctx.diag)
    if not valid.any():
        return None
    params = tuple(a[valid] for a in params)
    sub = rng.choice(len(pool), size=min(2500, len(pool)), replace=False)
    scores = score_hypotheses(kind, params, pts[sub], nrm[sub], ctx.dist_tol, ctx.cos_tol)

    best, best_count = None, 0
    for i in np.argsort(scores)[::-1][:6]:
        if scores[i] * len(pool) / len(sub) < 0.5 * min_inliers:
            break
        prim = build_primitive(kind, params, int(i))
        inl = ctx.inliers(prim, pool)
        for _ in range(3):
            if len(inl) < 8:
                break
            candidate = refine_primitive(prim, ctx.points[inl], max_nfev=40)
            grown = ctx.inliers(candidate, pool)
            if len(grown) < 0.9 * len(inl):
                break
            prim, inl = candidate, grown
        if len(inl) <= best_count or len(inl) < min_inliers:
            continue
        prim = finalize(prim, inl, ctx.points, ctx.normals)
        if _plausible(prim, ctx):
            best, best_count = prim, len(inl)
    return best


def _plane_through(indices: np.ndarray, ctx: _Context) -> PlanePrimitive | None:
    """Total-least-squares plane through ``indices`` if it explains them to noise level."""
    pts = ctx.points[indices]
    centre = pts.mean(axis=0)
    _, singular, vt = np.linalg.svd(pts - centre, full_matrices=False)
    if singular[-1] / np.sqrt(len(pts)) > max(1.5 * ctx.noise, 0.5 * ctx.dist_tol):
        return None
    plane = PlanePrimitive(vt[-1], float(vt[-1] @ centre))
    return finalize(plane, indices, ctx.points, ctx.normals)


def _extract(
    ctx: _Context,
    min_inliers: int,
    max_primitives: int,
    rng,
    remaining: np.ndarray | None = None,
    kinds: tuple[str, ...] = KINDS,
) -> list[Primitive]:
    remaining = np.ones(len(ctx.points), dtype=bool) if remaining is None else remaining.copy()
    found: list[Primitive] = []
    while len(found) < max_primitives:
        pool = np.flatnonzero(remaining)
        if len(pool) < min_inliers:
            break
        table = neighbor_table(ctx.points[pool])
        candidates = [_best_of_kind(k, pool, ctx, table, rng, min_inliers) for k in kinds]
        candidates = [c for c in candidates if c is not None]
        if not candidates:
            break
        best = max(candidates, key=lambda c: _quality(c, c.inliers, ctx) * PREFERENCE[c.kind])
        found.append(best)
        remaining[best.inliers] = False
        # Also retire points on the surface next to the support (edge points with mixed
        # normals) so that they cannot seed spurious primitives later.
        near = np.abs(best.signed_distance(ctx.points[pool])) <= ctx.dist_tol
        support = cKDTree(ctx.points[best.inliers])
        gap, _ = support.query(ctx.points[pool[near]], k=1)
        remaining[pool[near][gap <= 2.0 * ctx.spacing]] = False
    return found


def _narrow_bands(prims: list[Primitive], ctx: _Context, min_inliers: int, rng) -> list[Primitive]:
    """Recover short bores and bosses whose points almost all border a sharp edge.

    Their PCA normals are tilted, so the normal test is relaxed; in exchange only cylinders
    that close (almost) a full circle are accepted.  Points of planes and of already closed
    curved surfaces are off limits; fragments that did not close may be reclaimed.
    """
    remaining = np.ones(len(ctx.points), dtype=bool)
    for prim in prims:
        if prim.kind == "plane" or prim.coverage_deg >= 300.0:
            remaining[prim.inliers] = False
    strict, ctx.cos_tol = ctx.cos_tol, min(ctx.cos_tol, 0.7)
    try:
        found = _extract(ctx, min_inliers, 8, rng, remaining, kinds=("cylinder",))
    finally:
        ctx.cos_tol = strict
    return [p for p in found if p.coverage >= 300.0 and p.z_max - p.z_min >= 1.5 * ctx.spacing]


def _orient_by_parity(prims: list[Primitive], ctx: _Context) -> list[Primitive]:
    """Replace propagated normal signs by the material side found from ray parity.

    The normals of every confidently classified primitive's inliers are overwritten with its
    oriented analytic normals, so that all later refits inherit the correct side.
    """
    if not prims:
        return prims
    side = material_side(prims, ctx.points, ctx.spacing)
    out = []
    for prim, value in zip(prims, side, strict=True):
        pts = ctx.points[prim.inliers]
        g = prim.surface_normals(pts)
        if abs(value) >= 0.15:
            sign = 1.0 if value > 0 else -1.0
        else:
            sign = np.sign(np.einsum("ij,ij->i", ctx.normals[prim.inliers], g).sum()) or 1.0
        ctx.normals[prim.inliers] = sign * g
        out.append(finalize(prim, prim.inliers, ctx.points, ctx.normals))
    return out


def _same_surface(a: Primitive, b: Primitive, ctx: _Context) -> bool:
    if a.kind != b.kind:
        return False
    pa, pb = ctx.points[a.inliers], ctx.points[b.inliers]
    limit = 1.3 * ctx.dist_tol
    if isinstance(a, PlanePrimitive):
        if a.normal @ b.normal < np.cos(np.radians(6)):
            return False
    elif a.is_hole != b.is_hole:
        return False
    if isinstance(a, CylinderPrimitive):
        if abs(a.axis @ b.axis) < np.cos(np.radians(8)) or abs(a.radius - b.radius) > max(0.8, limit):
            return False
        ta = (pa - a.center) @ a.axis
        tb = (pb - a.center) @ a.axis
        if max(tb.min() - ta.max(), ta.min() - tb.max()) > 3.0 * ctx.spacing:
            return False
    small, large, pts = (a, b, pa) if len(pa) <= len(pb) else (b, a, pb)
    return float(np.median(np.abs(large.signed_distance(pts)))) <= limit


def _merge(prims: list[Primitive], ctx: _Context) -> list[Primitive]:
    merged: list[Primitive] = []
    for prim in sorted(prims, key=lambda p: -len(p.inliers)):
        for i, other in enumerate(merged):
            if _same_surface(other, prim, ctx):
                union = np.union1d(other.inliers, prim.inliers)
                refit = refine_primitive(other, ctx.points[union])
                merged[i] = finalize(refit, union, ctx.points, ctx.normals)
                break
        else:
            merged.append(prim)
    return merged


def _reassign(prims: list[Primitive], ctx: _Context) -> list[Primitive]:
    """Give every point to the closest compatible primitive and refit (undoes greedy theft)."""
    n = len(ctx.points)
    cost = np.full((len(prims), n), np.inf)
    for i, prim in enumerate(prims):
        ok = prim.consistent(ctx.points, ctx.normals, ctx.dist_tol, ctx.cos_tol)
        idx = np.flatnonzero(ok)
        gap, _ = cKDTree(ctx.points[prim.inliers]).query(ctx.points[idx], k=1)
        idx = idx[gap <= 3.0 * ctx.spacing]
        dots = np.abs(np.einsum("ij,ij->i", ctx.normals[idx], prim.surface_normals(ctx.points[idx])))
        cost[i, idx] = np.abs(prim.signed_distance(ctx.points[idx])) / ctx.dist_tol + (1.0 - dots)
    owner = np.where(np.isfinite(cost.min(axis=0)), cost.argmin(axis=0), -1)
    out = []
    for i, prim in enumerate(prims):
        inl = np.flatnonzero(owner == i)
        if len(inl) < 12:
            continue
        refit = refine_primitive(prim, ctx.points[inl])
        # One trimming round removes residual edge points before the final fit.
        res = np.abs(refit.signed_distance(ctx.points[inl]))
        keep = inl[res <= max(2.5 * np.median(res) * 1.4826, 0.5 * ctx.dist_tol)]
        refit = finalize(refine_primitive(refit, ctx.points[keep]), keep, ctx.points, ctx.normals)
        # A curved model can drift into a degenerate one once its support changes.
        if refit.kind != "plane" and not _plausible(refit, ctx):
            refit = _plane_through(keep, ctx)
        if refit is not None:
            out.append(refit)
    return out


# --------------------------------------------------------------------------------------
# Regularisation: parallel / orthogonal / coaxial relations (cf. GlobFit, Li et al. 2011)
# --------------------------------------------------------------------------------------


def _direction(prim: Primitive) -> np.ndarray | None:
    if isinstance(prim, PlanePrimitive):
        return prim.normal
    if isinstance(prim, (CylinderPrimitive, ConePrimitive)):
        return prim.axis
    return None


def _cluster_directions(prims, angle_tol_deg):
    order = sorted(
        (i for i, p in enumerate(prims) if _direction(p) is not None),
        key=lambda i: -len(prims[i].inliers),
    )
    reps: list[np.ndarray] = []
    sums: list[np.ndarray] = []
    member: dict[int, int] = {}
    cos_tol = np.cos(np.radians(angle_tol_deg))
    for i in order:
        d = _direction(prims[i])
        weight = len(prims[i].inliers)
        for j, rep in enumerate(reps):
            if abs(d @ rep) >= cos_tol:
                sums[j] = sums[j] + weight * d * np.sign(d @ rep)
                reps[j] = sums[j] / np.linalg.norm(sums[j])
                member[i] = j
                break
        else:
            member[i] = len(reps)
            reps.append(d / np.linalg.norm(d))
            sums.append(weight * d)
    # Make nearly orthogonal direction clusters exactly orthogonal, heaviest first.
    heavy = sorted(range(len(reps)), key=lambda j: -np.linalg.norm(sums[j]))
    fixed: list[int] = []
    for j in heavy:
        v = reps[j].copy()
        for i in fixed:
            if abs(v @ reps[i]) <= np.sin(np.radians(angle_tol_deg)):
                v -= (v @ reps[i]) * reps[i]
                v /= np.linalg.norm(v)
        reps[j] = v
        fixed.append(j)
    return reps, member


def _fit_coaxial(group: list[CylinderPrimitive], axis: np.ndarray, ctx: _Context):
    """Jointly fit one axis line and individual radii to cylinders sharing ``axis``."""
    e1, e2 = orthonormal_basis(axis)
    data = [ctx.points[g.inliers] for g in group]
    planar = [np.column_stack([d @ e1, d @ e2]) for d in data]
    weights = np.array([len(d) for d in data])
    centre0 = np.average([[g.center @ e1, g.center @ e2] for g in group], axis=0, weights=weights)

    def residuals(x):
        return np.concatenate([np.linalg.norm(q - x[:2], axis=1) - x[2 + i] for i, q in enumerate(planar)])

    x0 = np.concatenate([centre0, [g.radius for g in group]])
    x = least_squares(residuals, x0, method="lm").x
    out = []
    for i, g in enumerate(group):
        centre = x[0] * e1 + x[1] * e2 + (g.center @ axis) * axis
        fitted = replace(g, center=centre, axis=axis, radius=float(x[2 + i]))
        out.append(finalize(fitted, g.inliers, ctx.points, ctx.normals))
    return out


def regularize_primitives(prims, ctx: _Context, angle_tol_deg: float = 2.0) -> list[Primitive]:
    """Snap near-parallel, near-orthogonal and near-coaxial relations, then refit positions."""
    reps, member = _cluster_directions(prims, angle_tol_deg)
    out = list(prims)
    cylinders: dict[int, list[int]] = {}
    for i, j in member.items():
        prim = prims[i]
        d = reps[j] * (1.0 if _direction(prim) @ reps[j] >= 0 else -1.0)
        if isinstance(prim, PlanePrimitive):
            offset = float(np.mean(ctx.points[prim.inliers] @ d))
            snapped = replace(prim, normal=d, offset=offset)
            out[i] = finalize(snapped, prim.inliers, ctx.points, ctx.normals)
        elif isinstance(prim, CylinderPrimitive):
            cylinders.setdefault(j, []).append(i)
    for j, ids in cylinders.items():
        e1, e2 = orthonormal_basis(reps[j])
        groups: list[list[int]] = []
        for i in ids:
            pos = np.array([prims[i].center @ e1, prims[i].center @ e2])
            for g in groups:
                ref = np.array([prims[g[0]].center @ e1, prims[g[0]].center @ e2])
                if np.linalg.norm(pos - ref) <= max(0.6, ctx.dist_tol):
                    g.append(i)
                    break
            else:
                groups.append([i])
        for g in groups:
            fitted = _fit_coaxial([prims[i] for i in g], reps[j], ctx)
            for i, prim in zip(g, fitted, strict=True):
                out[i] = prim
    return out


def segment_primitives(
    points: np.ndarray,
    normals: np.ndarray,
    dist_tol: float | None = None,
    cos_tol: float = 0.9,
    min_inliers: int | None = None,
    max_primitives: int = 60,
    regularize: bool = True,
    seed: int = 0,
) -> list[Primitive]:
    """Decompose an oriented point cloud into planes, cylinders, spheres and cones.

    ``dist_tol`` defaults to a multiple of the noise level estimated from the data.  The
    returned primitives are sorted by support; ``inliers`` index into ``points``.
    """
    points = np.asarray(points, dtype=float)
    normals = np.array(normals, dtype=float)
    if points.shape != normals.shape:
        raise ValueError("points and normals must have the same shape")
    rng = np.random.default_rng(seed)
    ctx = _Context(points, normals, dist_tol, cos_tol)
    min_inliers = min_inliers or max(28, int(0.0035 * len(points)))

    prims = _extract(ctx, min_inliers, max_primitives, rng)
    prims = _merge(_orient_by_parity(prims, ctx), ctx)
    if prims:
        prims = _merge(_reassign(prims, ctx), ctx)
        prims = _merge(prims + _narrow_bands(prims, ctx, min_inliers, rng), ctx)
    prims = _orient_by_parity(prims, ctx)
    if regularize and prims:
        prims = regularize_primitives(prims, ctx)
    # A genuine surface leaves residuals at the noise level; edge-straddling fits do not.
    limit = 1.8 * ctx.noise + 0.03
    prims = [p for p in prims if p.kind == "plane" or p.rms_error <= limit]
    return sorted(prims, key=lambda p: -len(p.inliers))


__all__ = ["segment_primitives", "regularize_primitives"]
