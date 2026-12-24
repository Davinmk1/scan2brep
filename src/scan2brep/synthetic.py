"""Synthetic scans of B-Rep solids: area-uniform samples, normal noise and spatial outliers."""

from __future__ import annotations

from dataclasses import dataclass

import build123d as bd
import numpy as np
import trimesh


def brep_to_mesh(shape: bd.Shape, tolerance: float = 0.01, angular_tolerance: float = 0.1) -> trimesh.Trimesh:
    """Tessellate a B-Rep shape into a triangle mesh with outward-facing triangles."""
    vertices, triangles = shape.tessellate(tolerance, angular_tolerance)
    mesh = trimesh.Trimesh(
        vertices=np.array([(v.X, v.Y, v.Z) for v in vertices]),
        faces=np.array(triangles),
        process=False,
    )
    mesh.merge_vertices()
    return mesh


def sample_surface(mesh: trimesh.Trimesh, count: int, rng: np.random.Generator):
    """Area-uniform surface samples and the normal of the triangle each one lies on."""
    areas = mesh.area_faces
    face = rng.choice(len(areas), size=count, p=areas / areas.sum())
    r1 = np.sqrt(rng.random(count))[:, None]
    r2 = rng.random(count)[:, None]
    tri = mesh.triangles[face]
    points = (1 - r1) * tri[:, 0] + r1 * (1 - r2) * tri[:, 1] + r1 * r2 * tri[:, 2]
    return points, mesh.face_normals[face]


@dataclass
class Scan:
    points: np.ndarray
    is_outlier: np.ndarray
    sigma: float


def scan_solid(
    shape: bd.Shape,
    n_points: int = 8000,
    sigma: float = 0.1,
    outlier_fraction: float = 0.03,
    seed: int = 0,
) -> Scan:
    """Simulate a registered full-coverage scan of ``shape``.

    Surface samples are displaced along the surface normal by ``N(0, sigma^2)``; a fraction
    of the points is replaced by uniform outliers in the 10 % enlarged bounding box.  Point
    order is shuffled.  Occlusion and registration error are not modelled.
    """
    rng = np.random.default_rng(seed)
    mesh = brep_to_mesh(shape, tolerance=0.002, angular_tolerance=0.05)
    n_out = int(round(n_points * outlier_fraction))
    surface, normals = sample_surface(mesh, n_points - n_out, rng)
    surface = surface + rng.normal(0.0, sigma, size=(len(surface), 1)) * normals
    lo, hi = mesh.bounds
    pad = 0.1 * (hi - lo)
    outliers = rng.uniform(lo - pad, hi + pad, size=(n_out, 3))
    points = np.vstack([surface, outliers])
    flags = np.r_[np.zeros(len(surface), bool), np.ones(n_out, bool)]
    order = rng.permutation(len(points))
    return Scan(points[order], flags[order], sigma)
