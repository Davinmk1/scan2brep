"""Normal orientation, hole/boss classification and segmentation behaviour."""

import build123d as bd
import numpy as np
import pytest

from scan2brep.normals import estimate_noise, estimate_normals_pca, remove_statistical_outliers
from scan2brep.parts import PARTS
from scan2brep.segmenter import segment_primitives
from scan2brep.synthetic import scan_solid


def _clean_scan(part, sigma=0.1, seed=0):
    points = scan_solid(part, sigma=sigma, seed=seed).points
    return points[remove_statistical_outliers(points)]


def _segment(name, sigma=0.1, seed=0):
    points = _clean_scan(PARTS[name](), sigma, seed)
    return segment_primitives(points, estimate_normals_pca(points))


def test_normals_point_out_of_a_sphere():
    rng = np.random.default_rng(1)
    directions = rng.normal(size=(4000, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    points = 20 * directions + rng.normal(0, 0.05, (4000, 3))
    normals = estimate_normals_pca(points)
    assert np.mean(np.einsum("ij,ij->i", normals, directions) > 0.9) > 0.99


def test_normals_point_out_of_a_box_with_sharp_edges():
    points = _clean_scan(bd.Box(40, 30, 20), sigma=0.05)
    normals = estimate_normals_pca(points)
    face = np.argmin(np.abs(np.abs(points) - [20, 15, 10]), axis=1)
    outward = normals[np.arange(len(points)), face] * np.sign(points[np.arange(len(points)), face])
    assert np.mean(outward > 0) > 0.98


def test_noise_estimate_tracks_sigma():
    for sigma in (0.05, 0.1, 0.2):
        estimate = estimate_noise(_clean_scan(bd.Box(40, 30, 20), sigma=sigma))
        assert 0.7 * sigma < estimate < 1.5 * sigma


def test_boss_and_bore_are_told_apart():
    cylinders = [p for p in _segment("flanged_bearing_hub") if p.kind == "cylinder"]
    bosses = sorted(round(c.radius) for c in cylinders if not c.is_hole)
    holes = sorted(round(c.radius) for c in cylinders if c.is_hole)
    assert bosses == [22, 40]
    assert holes == [4, 4, 4, 4, 12]


@pytest.mark.parametrize("sigma", [0.05, 0.2])
def test_horizontal_bore_reached_only_across_sharp_edges_is_a_hole(sigma):
    bore = [p for p in _segment("pillow_block", sigma=sigma) if p.kind == "cylinder" and p.radius > 10]
    assert len(bore) == 1
    assert bore[0].is_hole
    assert abs(bore[0].radius - 13) < 0.05


def test_countersinks_are_cones():
    cones = [p for p in _segment("countersunk_plate") if p.kind == "cone"]
    assert len(cones) == 2
    for cone in cones:
        assert cone.is_hole
        assert np.degrees(cone.half_angle) == pytest.approx(45, abs=1.0)


def test_segmentation_does_not_modify_the_input_normals():
    points = _clean_scan(PARTS["mounting_plate_2bore"]())
    normals = estimate_normals_pca(points)
    before = normals.copy()
    segment_primitives(points, normals)
    np.testing.assert_array_equal(normals, before)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        segment_primitives(np.zeros((10, 3)), np.zeros((9, 3)))
