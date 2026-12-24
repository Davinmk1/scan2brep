"""Analytic primitives: exact distances, minimal solvers, RANSAC and Levenberg-Marquardt fits.

All minimal solvers are batched: they take arrays of shape ``(H, m, 3)`` holding H samples
of m points (and normals) and return H parameter sets together with a validity mask, so that
thousands of hypotheses are generated and scored without a Python loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import ClassVar

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

EPS = 1e-12


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + EPS)


def orthonormal_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors completing ``axis`` to a right-handed orthonormal frame."""
    a = _unit(np.asarray(axis, dtype=float))
    helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = _unit(np.cross(a, helper))
    return e1, np.cross(a, e1)


def angular_coverage(points: np.ndarray, origin: np.ndarray, axis: np.ndarray) -> float:
    """Degrees of arc around ``axis`` spanned by ``points`` (360 minus the largest gap)."""
    if len(points) < 2:
        return 0.0
    e1, e2 = orthonormal_basis(axis)
    q = points - origin
    ang = np.sort(np.arctan2(q @ e2, q @ e1))
    gaps = np.diff(np.append(ang, ang[0] + 2 * np.pi))
    return float(np.degrees(2 * np.pi - gaps.max()))


# --------------------------------------------------------------------------------------
# Primitive types
# --------------------------------------------------------------------------------------


@dataclass
class Primitive:
    """Behaviour shared by all primitive types."""

    kind: ClassVar[str] = "primitive"

    @property
    def coverage_deg(self) -> float:
        """Arc spanned around the axis; surfaces without an axis count as closed."""
        return getattr(self, "coverage", 360.0)

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def surface_normals(self, points: np.ndarray) -> np.ndarray:
        """Gradient of the signed distance at ``points``."""
        raise NotImplementedError

    def oriented_normals(self, points: np.ndarray) -> np.ndarray:
        """Normals pointing out of the material."""
        sign = -1.0 if getattr(self, "is_hole", False) else 1.0
        return sign * self.surface_normals(points)

    def project(self, points: np.ndarray) -> np.ndarray:
        """Orthogonal projection onto the surface."""
        return points - self.signed_distance(points)[:, None] * self.surface_normals(points)

    def consistent(
        self, points: np.ndarray, normals: np.ndarray | None, dist_tol: float, cos_tol: float
    ) -> np.ndarray:
        """Mask of points within ``dist_tol`` whose normal agrees with the surface normal."""
        mask = np.abs(self.signed_distance(points)) <= dist_tol
        if normals is not None:
            dots = np.einsum("ij,ij->i", normals, self.surface_normals(points))
            mask &= np.abs(dots) >= cos_tol
        return mask


@dataclass
class PlanePrimitive(Primitive):
    """Plane ``normal . x = offset``; ``normal`` points out of the material."""

    normal: np.ndarray
    offset: float
    inliers: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    rms_error: float = 0.0
    kind: ClassVar[str] = "plane"

    def signed_distance(self, points):
        return points @ self.normal - self.offset

    def surface_normals(self, points):
        return np.broadcast_to(self.normal, points.shape)


@dataclass
class CylinderPrimitive(Primitive):
    """Cylinder around the line ``center + t * axis`` with ``t`` in ``[z_min, z_max]``."""

    center: np.ndarray
    axis: np.ndarray
    radius: float
    z_min: float = 0.0
    z_max: float = 0.0
    is_hole: bool = False
    inliers: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    rms_error: float = 0.0
    coverage: float = 360.0
    kind: ClassVar[str] = "cylinder"

    def _radial(self, points):
        q = points - self.center
        return q - np.outer(q @ self.axis, self.axis)

    def signed_distance(self, points):
        return np.linalg.norm(self._radial(points), axis=1) - self.radius

    def surface_normals(self, points):
        return _unit(self._radial(points))


@dataclass
class SpherePrimitive(Primitive):
    center: np.ndarray
    radius: float
    inliers: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    rms_error: float = 0.0
    is_hole: bool = False
    kind: ClassVar[str] = "sphere"

    def signed_distance(self, points):
        return np.linalg.norm(points - self.center, axis=1) - self.radius

    def surface_normals(self, points):
        return _unit(points - self.center)


@dataclass
class ConePrimitive(Primitive):
    """Single-nappe cone opening along ``axis`` from ``apex``.

    ``z_min`` and ``z_max`` are axial distances from the apex.
    """

    apex: np.ndarray
    axis: np.ndarray
    half_angle: float
    z_min: float = 0.0
    z_max: float = 0.0
    inliers: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    rms_error: float = 0.0
    is_hole: bool = False
    coverage: float = 360.0
    kind: ClassVar[str] = "cone"

    def _cylindrical(self, points):
        q = points - self.apex
        h = q @ self.axis
        radial = q - np.outer(h, self.axis)
        rho = np.linalg.norm(radial, axis=1)
        return q, h, radial, rho

    def signed_distance(self, points):
        q, h, _, rho = self._cylindrical(points)
        s, c = np.sin(self.half_angle), np.cos(self.half_angle)
        # Distance to the generator line; points "behind" the apex are closest to the apex.
        return np.where(h * c + rho * s >= 0, rho * c - h * s, np.linalg.norm(q, axis=1))

    def surface_normals(self, points):
        q, h, radial, rho = self._cylindrical(points)
        s, c = np.sin(self.half_angle), np.cos(self.half_angle)
        lateral = c * _unit(radial) - s * self.axis
        return np.where((h * c + rho * s >= 0)[:, None], lateral, _unit(q))


# --------------------------------------------------------------------------------------
# Minimal solvers (batched)
# --------------------------------------------------------------------------------------


def solve_plane(p: np.ndarray):
    """Plane through three points.  Returns ``(normal, offset, valid)``."""
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    normal = cross / (norm[:, None] + EPS)
    return normal, np.einsum("ij,ij->i", normal, p[:, 0]), norm > 1e-9


def solve_cylinder(p: np.ndarray, n: np.ndarray):
    """Cylinder from two oriented points (Schnabel et al. 2007).

    The axis is ``n1 x n2``.  In the plane orthogonal to it, both normal lines pass through
    the centre.  Returns ``(center, axis, radius, valid)``.
    """
    cross = np.cross(n[:, 0], n[:, 1])
    sin_angle = np.linalg.norm(cross, axis=1)
    axis = cross / (sin_angle[:, None] + EPS)

    def flat(v):
        return v - np.einsum("ij,ij->i", v, axis)[:, None] * axis

    p1, p2 = p[:, 0], p[:, 0] + flat(p[:, 1] - p[:, 0])
    d1, d2 = _unit(flat(n[:, 0])), _unit(flat(n[:, 1]))
    w = p2 - p1
    b = np.einsum("ij,ij->i", d1, d2)
    denom = 1.0 - b * b
    t = (np.einsum("ij,ij->i", w, d1) - b * np.einsum("ij,ij->i", w, d2)) / np.where(denom > EPS, denom, 1.0)
    center = p1 + t[:, None] * d1
    r1 = np.linalg.norm(p1 - center, axis=1)
    r2 = np.linalg.norm(p2 - center, axis=1)
    radius = 0.5 * (r1 + r2)
    valid = (sin_angle > 0.25) & (denom > EPS) & (np.abs(r1 - r2) < 0.1 * radius + 0.5)
    return center, axis, radius, valid


def solve_sphere(p: np.ndarray, n: np.ndarray):
    """Sphere from two oriented points: the normal lines intersect at the centre.

    Returns ``(center, radius, valid)``.
    """
    d1, d2 = _unit(n[:, 0]), _unit(n[:, 1])
    w = p[:, 0] - p[:, 1]
    b = np.einsum("ij,ij->i", d1, d2)
    d = np.einsum("ij,ij->i", d1, w)
    e = np.einsum("ij,ij->i", d2, w)
    denom = 1.0 - b * b
    safe = np.where(denom > EPS, denom, 1.0)
    t = (b * e - d) / safe
    s = (e - b * d) / safe
    q1 = p[:, 0] + t[:, None] * d1
    q2 = p[:, 1] + s[:, None] * d2
    center = 0.5 * (q1 + q2)
    r1 = np.linalg.norm(p[:, 0] - center, axis=1)
    r2 = np.linalg.norm(p[:, 1] - center, axis=1)
    radius = 0.5 * (r1 + r2)
    gap = np.linalg.norm(q1 - q2, axis=1)
    valid = (denom > 0.05) & (gap < 0.1 * radius + 0.5) & (np.abs(r1 - r2) < 0.1 * radius + 0.5)
    return center, radius, valid


def solve_sphere_4pt(p: np.ndarray):
    """Sphere through four points (linear system).  Returns ``(center, radius, valid)``."""
    a = 2.0 * (p[:, 1:] - p[:, :1])
    rhs = np.sum(p[:, 1:] ** 2, axis=2) - np.sum(p[:, :1] ** 2, axis=2)
    det = np.linalg.det(a)
    valid = np.abs(det) > 1e-6
    a = np.where(valid[:, None, None], a, np.eye(3))
    center = np.linalg.solve(a, rhs[..., None])[..., 0]
    radius = np.linalg.norm(p[:, 0] - center, axis=1)
    return center, radius, valid


def solve_cone(p: np.ndarray, n: np.ndarray):
    """Cone from three oriented points.

    The apex is the intersection of the three tangent planes.  The unit directions from the
    apex to the points lie on a circle whose plane normal is the axis.
    Returns ``(apex, axis, half_angle, valid)``.
    """
    rhs = np.einsum("hij,hij->hi", n, p)
    det = np.linalg.det(n)
    valid = np.abs(det) > 0.05
    mat = np.where(valid[:, None, None], n, np.eye(3))
    apex = np.linalg.solve(mat, rhs[..., None])[..., 0]
    u = _unit(p - apex[:, None, :])
    axis = np.cross(u[:, 1] - u[:, 0], u[:, 2] - u[:, 0])
    norm = np.linalg.norm(axis, axis=1)
    axis = axis / (norm[:, None] + EPS)
    flip = np.sign(np.einsum("hi,hi->h", axis, u[:, 0]))
    axis = axis * np.where(flip == 0, 1.0, flip)[:, None]
    cosines = np.clip(np.einsum("hi,hmi->hm", axis, u), -1.0, 1.0)
    half_angle = np.arccos(cosines).mean(axis=1)
    valid &= (norm > 1e-6) & (half_angle > np.radians(10)) & (half_angle < np.radians(75))
    return apex, axis, half_angle, valid


SAMPLE_SIZE = {"plane": 3, "cylinder": 2, "sphere": 2, "cone": 3}


def hypotheses(kind: str, p: np.ndarray, n: np.ndarray, max_radius: float):
    """Solve a batch of minimal samples; returns ``(params, valid)`` with stacked arrays."""
    if kind == "plane":
        normal, offset, valid = solve_plane(p)
        agree = np.abs(np.einsum("hi,hmi->hm", normal, n)).min(axis=1)
        return (normal, offset), valid & (agree > 0.85)
    if kind == "cylinder":
        center, axis, radius, valid = solve_cylinder(p, n)
        return (center, axis, radius), valid & (radius > 1.0) & (radius < max_radius)
    if kind == "sphere":
        center, radius, valid = solve_sphere(p, n)
        return (center, radius), valid & (radius > 1.5) & (radius < max_radius)
    if kind == "cone":
        apex, axis, half_angle, valid = solve_cone(p, n)
        valid &= np.linalg.norm(apex - p[:, 0], axis=1) < 2 * max_radius
        return (apex, axis, half_angle), valid
    raise ValueError(f"unknown primitive kind: {kind}")


def score_hypotheses(kind, params, points, normals, dist_tol, cos_tol, chunk=128) -> np.ndarray:
    """Number of distance- and normal-consistent points for each hypothesis."""
    n_hyp = len(params[0])
    scores = np.zeros(n_hyp, dtype=int)
    pp = np.einsum("ij,ij->i", points, points)
    pn = np.einsum("ij,ij->i", points, normals)
    for start in range(0, n_hyp, chunk):
        sl = slice(start, start + chunk)
        if kind == "plane":
            normal, offset = params[0][sl], params[1][sl]
            dist = points @ normal.T - offset
            dots = normals @ normal.T
        elif kind == "sphere":
            center, radius = params[0][sl], params[1][sl]
            r = np.sqrt(np.maximum(pp[:, None] - 2 * points @ center.T + np.sum(center**2, axis=1), EPS))
            dist = r - radius
            dots = (pn[:, None] - normals @ center.T) / r
        elif kind == "cylinder":
            center, axis, radius = params[0][sl], params[1][sl], params[2][sl]
            h = points @ axis.T - np.sum(center * axis, axis=1)
            q2 = pp[:, None] - 2 * points @ center.T + np.sum(center**2, axis=1)
            rho = np.sqrt(np.maximum(q2 - h * h, EPS))
            dist = rho - radius
            dots = (pn[:, None] - normals @ center.T - h * (normals @ axis.T)) / rho
        else:
            apex, axis, half_angle = params[0][sl], params[1][sl], params[2][sl]
            h = points @ axis.T - np.sum(apex * axis, axis=1)
            q2 = pp[:, None] - 2 * points @ apex.T + np.sum(apex**2, axis=1)
            rho = np.sqrt(np.maximum(q2 - h * h, EPS))
            s, c = np.sin(half_angle), np.cos(half_angle)
            dist = rho * c - h * s
            na = normals @ axis.T
            dots = (pn[:, None] - normals @ apex.T - h * na) / rho * c - na * s
            dist = np.where(h > 0, dist, np.inf)
        scores[sl] = ((np.abs(dist) <= dist_tol) & (np.abs(dots) >= cos_tol)).sum(axis=0)
    return scores


def build_primitive(kind: str, params, i: int) -> Primitive:
    """Instantiate hypothesis ``i`` of a batch."""
    if kind == "plane":
        return PlanePrimitive(params[0][i].copy(), float(params[1][i]))
    if kind == "cylinder":
        return CylinderPrimitive(params[0][i].copy(), params[1][i].copy(), float(params[2][i]))
    if kind == "sphere":
        return SpherePrimitive(params[0][i].copy(), float(params[1][i]))
    return ConePrimitive(params[0][i].copy(), params[1][i].copy(), float(params[2][i]))


def local_samples(neighbors: np.ndarray, size: int, n_iter: int, rng: np.random.Generator) -> np.ndarray:
    """Spatially local minimal samples at random scales (the role of Schnabel's octree)."""
    n, k = neighbors.shape
    seeds = rng.integers(n, size=n_iter)
    levels = np.array([min(12, k), min(32, k), min(96, k), k])
    scale = levels[rng.integers(len(levels), size=n_iter)]
    out = np.empty((n_iter, size), dtype=int)
    out[:, 0] = seeds
    for col in range(1, size):
        pick = 1 + (rng.random(n_iter) * (scale - 1)).astype(int)
        out[:, col] = neighbors[seeds, np.minimum(pick, k - 1)]
    return out


def neighbor_table(points: np.ndarray, k: int = 192) -> np.ndarray:
    k = min(k, len(points))
    return cKDTree(points).query(points, k=k)[1].reshape(len(points), k)


def ransac_fit(
    kind: str,
    points: np.ndarray,
    normals: np.ndarray,
    dist_tol: float = 0.3,
    cos_tol: float = 0.9,
    n_iter: int = 1000,
    rng: np.random.Generator | None = None,
    refine: bool = True,
) -> Primitive | None:
    """Single-primitive RANSAC followed by Levenberg-Marquardt refinement."""
    rng = rng or np.random.default_rng(0)
    idx = local_samples(neighbor_table(points), SAMPLE_SIZE[kind], n_iter, rng)
    max_radius = 2.0 * float(np.linalg.norm(np.ptp(points, axis=0)))
    params, valid = hypotheses(kind, points[idx], normals[idx], max_radius)
    if not valid.any():
        return None
    params = tuple(a[valid] for a in params)
    scores = score_hypotheses(kind, params, points, normals, dist_tol, cos_tol)
    prim = build_primitive(kind, params, int(np.argmax(scores)))
    for _ in range(3 if refine else 0):
        mask = prim.consistent(points, normals, dist_tol, cos_tol)
        if mask.sum() < 8:
            return None
        prim = refine_primitive(prim, points[mask])
    mask = prim.consistent(points, normals, dist_tol, cos_tol)
    return finalize(prim, np.flatnonzero(mask), points, normals)


# --------------------------------------------------------------------------------------
# Levenberg-Marquardt refinement of orthogonal distances
# --------------------------------------------------------------------------------------


def _tilted(a0, e1, e2, u, v):
    a = a0 + u * e1 + v * e2
    return a / np.linalg.norm(a)


def refine_primitive(prim: Primitive, points: np.ndarray, max_nfev: int = 100) -> Primitive:
    """Minimise the sum of squared orthogonal distances of ``points`` to the surface.

    Directions use a two-parameter tangent-plane chart around the initial estimate, so every
    problem is solved with its minimal number of parameters.
    """
    if isinstance(prim, PlanePrimitive):
        a0 = _unit(prim.normal)
        e1, e2 = orthonormal_basis(a0)
        c = points.mean(axis=0)

        def make(x):
            a = _tilted(a0, e1, e2, x[0], x[1])
            return replace(prim, normal=a, offset=float(a @ c + x[2]))

        x0 = np.array([0.0, 0.0, prim.offset - a0 @ c])
    elif isinstance(prim, CylinderPrimitive):
        a0 = _unit(prim.axis)
        e1, e2 = orthonormal_basis(a0)
        # Anchor the axis point next to the data to decouple position from direction.
        c0 = prim.center + ((points.mean(axis=0) - prim.center) @ a0) * a0

        def make(x):
            return replace(
                prim,
                axis=_tilted(a0, e1, e2, x[0], x[1]),
                center=c0 + x[2] * e1 + x[3] * e2,
                radius=float(x[4]),
            )

        x0 = np.array([0.0, 0.0, 0.0, 0.0, prim.radius])
    elif isinstance(prim, SpherePrimitive):

        def make(x):
            return replace(prim, center=x[:3].copy(), radius=float(x[3]))

        x0 = np.array([*prim.center, prim.radius])
    elif isinstance(prim, ConePrimitive):
        a0 = _unit(prim.axis)
        e1, e2 = orthonormal_basis(a0)

        def make(x):
            return replace(
                prim,
                apex=x[:3].copy(),
                axis=_tilted(a0, e1, e2, x[3], x[4]),
                half_angle=float(x[5]),
            )

        x0 = np.array([*prim.apex, 0.0, 0.0, prim.half_angle])
    else:
        raise TypeError(f"unsupported primitive: {type(prim).__name__}")

    if len(points) < len(x0):
        return prim
    sol = least_squares(lambda x: make(x).signed_distance(points), x0, method="lm", max_nfev=max_nfev)
    return make(sol.x)


def finalize(
    prim: Primitive, inliers: np.ndarray, points: np.ndarray, normals: np.ndarray | None
) -> Primitive:
    """Attach inliers, residual, extent, coverage and material orientation."""
    sel = points[inliers]
    rms = float(np.sqrt(np.mean(prim.signed_distance(sel) ** 2))) if len(sel) else 0.0
    agreement = 1.0
    if normals is not None and len(sel):
        agreement = float(np.sign(np.einsum("ij,ij->i", normals[inliers], prim.surface_normals(sel))).mean())
    changes: dict = {"inliers": inliers, "rms_error": rms}
    if isinstance(prim, PlanePrimitive):
        if agreement < 0:
            changes.update(normal=-prim.normal, offset=-prim.offset)
    else:
        changes["is_hole"] = agreement < 0
    if isinstance(prim, CylinderPrimitive) and len(sel):
        # Canonical form: positive dominant axis component, centre at the middle of the extent.
        axis = prim.axis * (1.0 if prim.axis[np.argmax(np.abs(prim.axis))] >= 0 else -1.0)
        t = (sel - prim.center) @ axis
        lo, hi = np.quantile(t, [0.002, 0.998])
        mid = 0.5 * (lo + hi)
        center = prim.center + mid * axis
        changes.update(
            axis=axis,
            center=center,
            z_min=float(lo - mid),
            z_max=float(hi - mid),
            coverage=angular_coverage(sel, center, axis),
        )
    if isinstance(prim, ConePrimitive) and len(sel):
        t = (sel - prim.apex) @ prim.axis
        lo, hi = np.quantile(t, [0.002, 0.998])
        changes.update(z_min=float(lo), z_max=float(hi), coverage=angular_coverage(sel, prim.apex, prim.axis))
    return replace(prim, **changes)
