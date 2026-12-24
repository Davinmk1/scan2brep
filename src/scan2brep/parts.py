"""Twelve ground-truth mechanical parts (dimensions in millimetres) used for evaluation.

The reconstruction code never imports this module; it only sees sampled points.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import build123d as bd


def _single(shape) -> bd.Part:
    solids = shape.solids()
    if len(solids) != 1:
        raise ValueError(f"ground-truth part must be one solid, got {len(solids)}")
    return bd.Part(children=[solids[0]])


def _bore(x, y, radius, height=200.0):
    return bd.Pos(x, y, 0) * bd.Cylinder(radius, height)


def mounting_plate_2bore() -> bd.Part:
    plate = bd.Box(80, 50, 10)
    return _single(plate - _bore(-25, 0, 7) - _bore(25, 0, 5))


def mounting_plate_4bore() -> bd.Part:
    plate = bd.Box(100, 70, 12)
    for x in (-38, 38):
        for y in (-24, 24):
            plate -= _bore(x, y, 5)
    return _single(plate)


def l_bracket() -> bd.Part:
    base = bd.Pos(0, 0, 5) * bd.Box(70, 50, 10)
    wall = bd.Pos(-29, 0, 30) * bd.Box(12, 50, 40)
    part = base + wall
    part -= _bore(5, -13, 5) + _bore(22, 12, 6)
    part -= bd.Pos(-29, 0, 32) * bd.Rot(0, 90, 0) * bd.Cylinder(9, 40)
    return _single(part.clean())


def flanged_bearing_hub() -> bd.Part:
    flange = bd.Pos(0, 0, 5) * bd.Cylinder(40, 10)
    hub = bd.Pos(0, 0, 22) * bd.Cylinder(22, 24)
    part = flange + hub
    part -= _bore(0, 0, 12)
    for i in range(4):
        a = math.pi / 4 + i * math.pi / 2
        part -= _bore(31 * math.cos(a), 31 * math.sin(a), 4)
    return _single(part.clean())


def stepped_shaft_axial_bore() -> bd.Part:
    part = (
        bd.Pos(0, 0, 10) * bd.Cylinder(22, 20)
        + bd.Pos(0, 0, 33) * bd.Cylinder(16, 26)
        + bd.Pos(0, 0, 54) * bd.Cylinder(11, 16)
    )
    return _single((part - _bore(0, 0, 5)).clean())


def dual_axis_manifold() -> bd.Part:
    block = bd.Box(60, 60, 44)
    block -= _bore(0, 0, 11)
    block -= bd.Rot(0, 90, 0) * bd.Cylinder(8, 200)
    for x in (-20, 20):
        block -= bd.Pos(x, 20, 0) * bd.Cylinder(4, 200)
    return _single(block)


def counterbored_clamp_block() -> bd.Part:
    block = bd.Pos(0, 0, 12) * bd.Box(76, 40, 24)
    block -= bd.Pos(0, 0, 12) * bd.Rot(90, 0, 0) * bd.Cylinder(9, 100)
    for x in (-25, 25):
        block -= _bore(x, 0, 4.5)
        block -= bd.Pos(x, 0, 24 - 5) * bd.Cylinder(8, 10)
    return _single(block)


def flanged_collar() -> bd.Part:
    part = bd.Pos(0, 0, 4) * bd.Cylinder(34, 8) + bd.Pos(0, 0, 16) * bd.Cylinder(18, 16)
    part -= _bore(0, 0, 10)
    for i in range(6):
        a = i * math.pi / 3
        part -= _bore(26 * math.cos(a), 26 * math.sin(a), 3.5)
    return _single(part.clean())


def cylindrical_housing() -> bd.Part:
    body = bd.Pos(0, 0, 20) * bd.Cylinder(30, 40)
    body -= bd.Pos(0, 0, 28) * bd.Cylinder(23, 40)  # blind pocket, floor at z = 8
    body -= _bore(0, 0, 6)
    return _single(body)


def pillow_block() -> bd.Part:
    base = bd.Pos(0, 0, 6) * bd.Box(100, 36, 12)
    head = bd.Pos(0, 0, 27) * bd.Box(48, 36, 30)
    part = base + head
    part -= bd.Pos(0, 0, 25) * bd.Rot(90, 0, 0) * bd.Cylinder(13, 100)
    part -= _bore(-37, 0, 5) + _bore(37, 0, 5)
    return _single(part.clean())


def countersunk_plate() -> bd.Part:
    plate = bd.Pos(0, 0, 6) * bd.Box(80, 56, 12)
    for x in (-22, 22):
        plate -= _bore(x, 0, 5)
        # 90 degree countersink: radius 5 at z = 6 opening to radius 11 at the top face.
        plate -= bd.Pos(x, 0, 9.5) * bd.Cone(5, 12, 7)
    return _single(plate)


def domed_boss_plate() -> bd.Part:
    plate = bd.Pos(0, 0, 5) * bd.Box(64, 64, 10)
    dome = (bd.Pos(0, 0, 10) * bd.Sphere(18)) - (bd.Pos(0, 0, -10) * bd.Box(50, 50, 40))
    part = plate + dome
    for x in (-23, 23):
        for y in (-23, 23):
            part -= _bore(x, y, 4)
    return _single(part.clean())


PARTS: dict[str, Callable[[], bd.Part]] = {
    "mounting_plate_2bore": mounting_plate_2bore,
    "mounting_plate_4bore": mounting_plate_4bore,
    "l_bracket": l_bracket,
    "flanged_bearing_hub": flanged_bearing_hub,
    "stepped_shaft_axial_bore": stepped_shaft_axial_bore,
    "dual_axis_manifold": dual_axis_manifold,
    "counterbored_clamp_block": counterbored_clamp_block,
    "flanged_collar": flanged_collar,
    "cylindrical_housing": cylindrical_housing,
    "pillow_block": pillow_block,
    "countersunk_plate": countersunk_plate,
    "domed_boss_plate": domed_boss_plate,
}
