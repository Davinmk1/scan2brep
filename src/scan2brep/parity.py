"""Orientation-free inside/outside test by ray parity against supported primitive surfaces.

A ray from a point inside a closed surface crosses it an odd number of times.  Each primitive
is unbounded, so an intersection only counts where the scan actually supports the surface.
No point normals are involved, which makes the result independent of how (un)successful
normal-orientation propagation was.  Errors of single rays near edges are removed by voting.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .primitives import ConePrimitive, CylinderPrimitive, PlanePrimitive, Primitive, SpherePrimitive


def _quadratic_roots(a, b, c) -> np.ndarray:
    """Both real roots of ``a t^2 + b t + c`` (NaN where there are none), shape (N, 2)."""
    disc = b * b - 4 * a * c
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.sqrt(np.where(disc > 0, disc, np.nan))
        return np.column_stack([(-b - root) / (2 * a), (-b + root) / (2 * a)])


def ray_intersections(prim: Primitive, origins: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Ray parameters of the intersections with the unbounded surface, shape (N, m)."""
    if isinstance(prim, PlanePrimitive):
        with np.errstate(divide="ignore", invalid="ignore"):
            return ((prim.offset - origins @ prim.normal) / (dirs @ prim.normal))[:, None]
    if isinstance(prim, SpherePrimitive):
        q = origins - prim.center
        return _quadratic_roots(
            np.ones(len(q)), 2 * np.sum(q * dirs, axis=1), np.sum(q * q, axis=1) - prim.radius**2
        )
    if isinstance(prim, CylinderPrimitive):
        q = origins - prim.center
        q = q - np.outer(q @ prim.axis, prim.axis)
        d = dirs - np.outer(dirs @ prim.axis, prim.axis)
        return _quadratic_roots(
            np.sum(d * d, axis=1), 2 * np.sum(q * d, axis=1), np.sum(q * q, axis=1) - prim.radius**2
        )
    if isinstance(prim, ConePrimitive):
        q = origins - prim.apex
        k = np.cos(prim.half_angle) ** 2
        qa, da = q @ prim.axis, dirs @ prim.axis
        t = _quadratic_roots(
            da * da - k, 2 * (qa * da - k * np.sum(q * dirs, axis=1)), qa * qa - k * np.sum(q * q, axis=1)
        )
        # Keep only the nappe that opens along the axis.
        return np.where(qa[:, None] + t * da[:, None] > 0, t, np.nan)
    raise TypeError(f"unsupported primitive: {type(prim).__name__}")


class ParityClassifier:
    """Fraction of rays with an odd number of supported surface crossings."""

    def __init__(self, primitives, points, spacing: float, n_rays: int = 40, seed: int = 0):
        self.primitives = list(primitives)
        self.supports = [cKDTree(p.project(points[p.inliers])) for p in self.primitives]
        self.radius = 1.7 * spacing
        rng = np.random.default_rng(seed)
        dirs = rng.normal(size=(n_rays, 3))
        self.dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)

    def inside_fraction(self, queries: np.ndarray) -> np.ndarray:
        n_rays = len(self.dirs)
        origins = np.repeat(queries, n_rays, axis=0)
        dirs = np.tile(self.dirs, (len(queries), 1))
        crossings = np.zeros(len(origins), dtype=int)
        for prim, support in zip(self.primitives, self.supports, strict=True):
            for t in ray_intersections(prim, origins, dirs).T:
                rows = np.flatnonzero(np.isfinite(t) & (t > 1e-6) & (t < 1e6))
                if not len(rows):
                    continue
                hits = origins[rows] + t[rows, None] * dirs[rows]
                gap, _ = support.query(hits, k=1, distance_upper_bound=self.radius)
                crossings[rows[np.isfinite(gap)]] += 1
        return (crossings % 2).reshape(len(queries), n_rays).mean(axis=1)


def material_side(
    primitives, points: np.ndarray, spacing: float, samples: int = 40, seed: int = 0
) -> np.ndarray:
    """Signed confidence that each primitive's positive normal points out of the material.

    Probes are placed on both sides of the supported surface; the value is the mean inside
    fraction behind (``-g``) minus that in front (``+g``), where ``g`` is the gradient of the
    signed distance.  Positive means boss or outward plane, negative means hole.
    """
    classifier = ParityClassifier(primitives, points, spacing, seed=seed)
    rng = np.random.default_rng(seed)
    step = max(1.2 * spacing, 1.0)
    out = np.zeros(len(classifier.primitives))
    for i, prim in enumerate(classifier.primitives):
        idx = prim.inliers
        if len(idx) > samples:
            idx = rng.choice(idx, size=samples, replace=False)
        on = prim.project(points[idx])
        g = prim.surface_normals(on)
        behind = classifier.inside_fraction(on - step * g)
        front = classifier.inside_fraction(on + step * g)
        out[i] = float(np.mean(behind - front))
    return out
