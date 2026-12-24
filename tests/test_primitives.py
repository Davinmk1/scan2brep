"""Minimal solvers, RANSAC and Levenberg-Marquardt recovery of the four primitive types."""

import numpy as np
import pytest
from conftest import angle_deg, cone_surface, cylinder_surface, noisy_cloud, unit

from scan2brep.primitives import (
    ConePrimitive,
    CylinderPrimitive,
    PlanePrimitive,
    SpherePrimitive,
    orthonormal_basis,
    ransac_fit,
    refine_primitive,
    solve_cone,
    solve_cylinder,
    solve_plane,
    solve_sphere,
    solve_sphere_4pt,
)

AXIS = unit([0.3, -0.5, 0.8])
CENTRE = np.array([4.0, -7.0, 11.0])
# Levenberg-Marquardt on ~3000 points at sigma = 0.1 mm; limits from the project targets.
SIZE_TOL_MM = 0.05
ANGLE_TOL_DEG = 0.3


def test_plane_minimal_solver_is_exact():
    p = np.array([[[0.0, 0, 2], [3, 0, 2], [0, 5, 2]]])
    normal, offset, valid = solve_plane(p)
    assert valid[0]
    assert angle_deg(normal[0], [0, 0, 1]) < 1e-6
    assert abs(abs(offset[0]) - 2) < 1e-12


def test_cylinder_two_point_solver_is_exact(rng):
    points, normals = cylinder_surface(CENTRE, AXIS, 9.0, 30, 2, rng)
    centre, axis, radius, valid = solve_cylinder(points[None], normals[None])
    assert valid[0]
    assert radius[0] == pytest.approx(9.0, abs=1e-9)
    assert angle_deg(axis[0], AXIS) < 1e-5
    off_axis = (centre[0] - CENTRE) - ((centre[0] - CENTRE) @ AXIS) * AXIS
    assert np.linalg.norm(off_axis) < 1e-9


@pytest.mark.parametrize("solver", ["two_point", "four_point"])
def test_sphere_solvers_are_exact(rng, solver):
    normals = rng.normal(size=(4, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    points = CENTRE + 6.0 * normals
    if solver == "two_point":
        centre, radius, valid = solve_sphere(points[None, :2], normals[None, :2])
    else:
        centre, radius, valid = solve_sphere_4pt(points[None])
    assert valid[0]
    np.testing.assert_allclose(centre[0], CENTRE, atol=1e-8)
    assert radius[0] == pytest.approx(6.0, abs=1e-8)


def test_cone_three_point_solver_is_exact(rng):
    half = np.radians(35)
    e1, e2 = orthonormal_basis(AXIS)
    points, normals = [], []
    for theta, h in ((0.2, 8.0), (2.3, 12.0), (4.1, 17.0)):
        radial = np.cos(theta) * e1 + np.sin(theta) * e2
        points.append(CENTRE + h * AXIS + h * np.tan(half) * radial)
        normals.append(np.cos(half) * radial - np.sin(half) * AXIS)
    apex, axis, angle, valid = solve_cone(np.array([points]), np.array([normals]))
    assert valid[0]
    np.testing.assert_allclose(apex[0], CENTRE, atol=1e-8)
    assert angle_deg(axis[0], AXIS) < 1e-5
    assert angle[0] == pytest.approx(half, abs=1e-9)


def test_plane_recovery_under_noise(rng):
    e1, e2 = orthonormal_basis(AXIS)
    uv = rng.uniform(-30, 30, (3000, 2))
    points = CENTRE + uv[:, :1] * e1 + uv[:, 1:] * e2
    cloud, normals = noisy_cloud(points, np.tile(AXIS, (3000, 1)), rng)
    fit = ransac_fit("plane", cloud, normals, rng=rng)
    assert isinstance(fit, PlanePrimitive)
    assert angle_deg(fit.normal, AXIS) < ANGLE_TOL_DEG
    assert abs(fit.signed_distance(CENTRE[None])[0]) < SIZE_TOL_MM


@pytest.mark.parametrize("is_hole", [False, True])
def test_cylinder_recovery_and_material_side(rng, is_hole):
    points, normals = cylinder_surface(CENTRE, AXIS, 12.0, 40, 3000, rng)
    cloud, cloud_normals = noisy_cloud(points, -normals if is_hole else normals, rng)
    fit = ransac_fit("cylinder", cloud, cloud_normals, rng=rng)
    assert isinstance(fit, CylinderPrimitive)
    assert abs(fit.radius - 12.0) < SIZE_TOL_MM
    assert angle_deg(fit.axis, AXIS) < ANGLE_TOL_DEG
    assert fit.is_hole is is_hole
    assert fit.z_max - fit.z_min == pytest.approx(40, abs=0.5)
    assert fit.coverage > 350


def test_sphere_recovery_from_a_hemisphere(rng):
    normals = rng.normal(size=(3000, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    normals[:, 2] = np.abs(normals[:, 2])
    cloud, cloud_normals = noisy_cloud(CENTRE + 15.0 * normals, normals, rng)
    fit = ransac_fit("sphere", cloud, cloud_normals, rng=rng)
    assert isinstance(fit, SpherePrimitive)
    assert abs(fit.radius - 15.0) < SIZE_TOL_MM
    assert np.linalg.norm(fit.center - CENTRE) < SIZE_TOL_MM
    assert not fit.is_hole


def test_cone_recovery_under_noise(rng):
    half = np.radians(30)
    points, normals = cone_surface(CENTRE, AXIS, half, 10, 40, 4000, rng)
    cloud, cloud_normals = noisy_cloud(points, normals, rng)
    fit = ransac_fit("cone", cloud, cloud_normals, rng=rng)
    assert isinstance(fit, ConePrimitive)
    assert np.linalg.norm(fit.apex - CENTRE) < 0.15  # apex lies 10 mm beyond the data
    assert angle_deg(fit.axis, AXIS) < ANGLE_TOL_DEG
    assert np.degrees(abs(fit.half_angle - half)) < ANGLE_TOL_DEG
    radius_at_25 = 25 * np.tan(fit.half_angle)
    assert abs(radius_at_25 - 25 * np.tan(half)) < SIZE_TOL_MM


def test_levenberg_marquardt_converges_from_a_poor_start(rng):
    points, normals = cylinder_surface(CENTRE, AXIS, 7.0, 25, 1500, rng)
    points = points + rng.normal(0, 0.1, (len(points), 1)) * normals
    start = CylinderPrimitive(CENTRE + [1.0, -0.8, 0.5], unit(AXIS + [0.1, 0.1, 0.0]), 8.5)
    fit = refine_primitive(start, points)
    assert abs(fit.radius - 7.0) < 0.02
    assert angle_deg(fit.axis, AXIS) < 0.1


def test_cone_signed_distance_is_the_orthogonal_distance():
    cone = ConePrimitive(np.zeros(3), np.array([0.0, 0, 1]), np.radians(45))
    query = np.array([[2.0, 0, 0], [0.0, 0, 3], [0.0, 0, -4]])
    np.testing.assert_allclose(cone.signed_distance(query), [np.sqrt(2), -3 / np.sqrt(2), 4])
