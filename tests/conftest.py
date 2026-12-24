"""Synthetic noisy clouds sampled from known analytic surfaces."""

import numpy as np
import pytest

from scan2brep.primitives import orthonormal_basis


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def angle_deg(a, b):
    return float(np.degrees(np.arccos(min(1.0, abs(unit(a) @ unit(b))))))


def noisy_cloud(points, normals, rng, sigma=0.1, outliers=0.05, normal_noise_deg=3.0):
    """Displace along the normal, perturb the normals and append uniform outliers."""
    points = points + rng.normal(0, sigma, (len(points), 1)) * normals
    normals = normals + rng.normal(0, np.radians(normal_noise_deg), normals.shape)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    n_out = int(outliers * len(points))
    lo, hi = points.min(axis=0) - 5, points.max(axis=0) + 5
    random_normals = rng.normal(size=(n_out, 3))
    random_normals /= np.linalg.norm(random_normals, axis=1, keepdims=True)
    return (
        np.vstack([points, rng.uniform(lo, hi, (n_out, 3))]),
        np.vstack([normals, random_normals]),
    )


def cylinder_surface(centre, axis, radius, height, n, rng):
    axis = unit(axis)
    e1, e2 = orthonormal_basis(axis)
    theta = rng.uniform(0, 2 * np.pi, n)
    t = rng.uniform(-height / 2, height / 2, n)
    radial = np.cos(theta)[:, None] * e1 + np.sin(theta)[:, None] * e2
    return np.asarray(centre) + radius * radial + t[:, None] * axis, radial


def cone_surface(apex, axis, half_angle, h0, h1, n, rng):
    axis = unit(axis)
    e1, e2 = orthonormal_basis(axis)
    theta = rng.uniform(0, 2 * np.pi, n)
    h = np.sqrt(rng.uniform(h0**2, h1**2, n))  # area-uniform along the generator
    radial = np.cos(theta)[:, None] * e1 + np.sin(theta)[:, None] * e2
    points = np.asarray(apex) + h[:, None] * axis + (h * np.tan(half_angle))[:, None] * radial
    normals = np.cos(half_angle) * radial - np.sin(half_angle) * axis
    return points, normals


@pytest.fixture
def rng():
    return np.random.default_rng(7)
