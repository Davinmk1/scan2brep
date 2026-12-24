"""End to end: CAD solid -> noisy scan -> primitives -> B-Rep -> STEP round trip."""

import sys
from pathlib import Path

import build123d as bd
import pytest

from scan2brep import scan_to_brep
from scan2brep.metrics import brep_iou, parameter_errors, reference_features, surface_distance
from scan2brep.parts import PARTS
from scan2brep.synthetic import scan_solid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from random_parts import random_part  # noqa: E402


def _check(reference, tmp_path, sigma=0.1, seed=0):
    step = tmp_path / "part.step"
    result = scan_to_brep(scan_solid(reference, sigma=sigma, seed=seed).points, step_path=step)

    assert result.is_valid and result.part.is_valid
    assert result.num_solids == 1 and len(result.part.solids()) == 1
    assert result.step_is_valid and result.step_volume_error < 1e-6
    reloaded = bd.import_step(str(step))
    assert len(reloaded.solids()) == 1
    assert brep_iou(reference, result.part) > 0.93
    chamfer, _ = surface_distance(reference, result.part, samples=4000)
    assert chamfer < 0.30
    return result


@pytest.mark.parametrize("name", list(PARTS))
def test_part_round_trip(name, tmp_path):
    reference = PARTS[name]()
    result = _check(reference, tmp_path)
    errors = parameter_errors(result.primitives, reference_features(reference))
    assert errors["recall"] == 1.0
    for match in errors["matches"]:
        if match["kind"] == "cylinder":
            assert match["size_error"] < 0.05
            assert match["axis_error_deg"] < 0.3


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_randomly_posed_part(seed, tmp_path):
    _, reference = random_part(seed)
    _check(reference, tmp_path, seed=seed)


@pytest.mark.parametrize("seed", [105, 125])
def test_orientation_regressions(seed, tmp_path):
    """These reconstructed inside out before the ray-parity stage."""
    _, reference = random_part(seed)
    _check(reference, tmp_path, seed=seed)


def test_iou_of_known_overlap():
    a = bd.Part(children=[bd.Box(10, 10, 10).solids()[0]])
    b = bd.Part(children=[(bd.Pos(5, 0, 0) * bd.Box(10, 10, 10)).solids()[0]])
    assert brep_iou(a, a) == pytest.approx(1.0, abs=1e-9)
    assert brep_iou(a, b) == pytest.approx(1 / 3, abs=1e-9)
    chamfer, hausdorff = surface_distance(a, b, samples=3000)
    assert 0 < chamfer < hausdorff <= 5.0 + 1e-6
