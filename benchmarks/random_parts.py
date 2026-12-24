"""Randomly dimensioned and randomly posed parts for a held-out robustness check.

Nothing in the library was written around these: dimensions, hole layouts and the rigid pose
are drawn from the seed.
"""

from __future__ import annotations

import build123d as bd
import numpy as np

FAMILIES = ("drilled_plate", "bossed_plate", "stepped_block", "stepped_shaft")


def _cyl(x, y, z0, z1, radius):
    return bd.Pos(x, y, 0.5 * (z0 + z1)) * bd.Cylinder(radius, z1 - z0)


def _box(x0, x1, y0, y1, z0, z1):
    return bd.Pos(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)) * bd.Box(x1 - x0, y1 - y0, z1 - z0)


def _place_holes(rng, part, count, half_x, half_y, height, keep_out=()):
    """Non-overlapping through, blind or counterbored holes with >= 4 mm walls."""
    placed: list[tuple[float, float, float]] = list(keep_out)
    made = 0
    for _ in range(200):
        if made == count:
            break
        radius = rng.uniform(3.5, 6.5)
        style = rng.choice(["through", "blind", "counterbore"])
        outer = radius + 3.0 if style == "counterbore" else radius
        x = rng.uniform(-half_x + outer + 4, half_x - outer - 4)
        y = rng.uniform(-half_y + outer + 4, half_y - outer - 4)
        if any(np.hypot(x - a, y - b) < outer + r + 4 for a, b, r in placed):
            continue
        if style == "blind":
            part -= _cyl(x, y, height - rng.uniform(0.45, 0.65) * height, height + 5, radius)
        else:
            part -= _cyl(x, y, -5, height + 5, radius)
            if style == "counterbore":
                part -= _cyl(x, y, height - 0.4 * height, height + 5, outer)
        placed.append((x, y, outer))
        made += 1
    return part


def drilled_plate(rng):
    hx, hy, h = rng.uniform(28, 48), rng.uniform(20, 34), rng.uniform(10, 18)
    part = _box(-hx, hx, -hy, hy, 0, h)
    return _place_holes(rng, part, int(rng.integers(2, 5)), hx, hy, h)


def bossed_plate(rng):
    hx, hy, h = rng.uniform(34, 46), rng.uniform(28, 38), rng.uniform(8, 13)
    boss_r, boss_h = rng.uniform(13, 19), rng.uniform(10, 22)
    part = _box(-hx, hx, -hy, hy, 0, h) + _cyl(0, 0, h, h + boss_h, boss_r)
    part -= _cyl(0, 0, -5, h + boss_h + 5, rng.uniform(5, boss_r - 5))
    for sx in (-1, 1):
        for sy in (-1, 1):
            part -= _cyl(sx * (hx - 8), sy * (hy - 8), -5, h + 5, rng.uniform(3.5, 4.5))
    return part


def stepped_block(rng):
    hx, hy = rng.uniform(32, 46), rng.uniform(18, 28)
    low, high = rng.uniform(9, 14), rng.uniform(24, 34)
    split = rng.uniform(-8, 8)
    part = _box(-hx, hx, -hy, hy, 0, low) + _box(-hx, split, -hy, hy, 0, high)
    radius = rng.uniform(4, 6.5)
    part -= _cyl(0.5 * (split + hx), rng.uniform(-6, 6), -5, high + 5, radius)
    side = rng.uniform(4, min(8, (high - low) / 2 - 1.5))
    z = 0.5 * (low + high)
    part -= bd.Pos(0.5 * (split - hx), 0, z) * bd.Rot(90, 0, 0) * bd.Cylinder(side, 4 * hy)
    return part


def stepped_shaft(rng):
    radii = np.sort(rng.uniform(11, 28, size=3))[::-1]
    radii = radii + np.array([6.0, 3.0, 0.0])
    heights = rng.uniform(10, 24, size=3)
    z, part = 0.0, None
    for r, h in zip(radii, heights, strict=True):
        piece = _cyl(0, 0, z, z + h, float(r))
        part = piece if part is None else part + piece
        z += float(h)
    part -= _cyl(0, 0, -5, z + 5, float(rng.uniform(4, radii[-1] - 5)))
    return part


def random_part(seed: int) -> tuple[str, bd.Part]:
    """Part number ``seed``: family by rotation, random dimensions and random rigid pose."""
    rng = np.random.default_rng(1000 + seed)
    family = FAMILIES[seed % len(FAMILIES)]
    shape = globals()[family](rng).clean()
    solids = shape.solids()
    if len(solids) != 1:
        raise ValueError(f"random part {seed} is not a single solid")
    pose = bd.Location(
        tuple(float(v) for v in rng.uniform(-40, 40, size=3)),
        tuple(float(v) for v in rng.uniform(-180, 180, size=3)),
    )
    return f"{family}_{seed:03d}", bd.Part(children=[solids[0].moved(pose)])
