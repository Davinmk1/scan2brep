"""Benchmark figure: segmented scans, reconstructed solids, per-part errors and noise sweep."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

INK, MUTED, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE = "#257de0"
HUES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SHOWCASE = ("flanged_bearing_hub", "counterbored_clamp_block", "countersunk_plate", "domed_boss_plate")
ELEV, AZIM = 34.0, -56.0


def _patch_colours(points, labels, n_labels):
    """Greedy map colouring: primitives that touch receive different hues."""
    used = labels >= 0
    pts, lab = points[used], labels[used]
    dist, idx = cKDTree(pts).query(pts, k=8)
    touching = [set() for _ in range(n_labels)]
    for a, row, d in zip(lab, lab[idx], dist, strict=True):
        for b in row[d < 4.0]:
            if a != b:
                touching[a].add(int(b))
                touching[int(b)].add(int(a))
    colour: dict[int, int] = {}
    for node in np.argsort(-np.bincount(lab, minlength=n_labels)):
        taken = {colour[n] for n in touching[node] if n in colour}
        free = [c for c in range(len(HUES)) if c not in taken]
        colour[int(node)] = free[0] if free else int(node) % len(HUES)
    return colour


def _frame(ax, points):
    centre = 0.5 * (points.min(axis=0) + points.max(axis=0))
    half = 0.5 * np.ptp(points, axis=0).max()
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    ax.set_zlim(centre[2] - half, centre[2] + half)
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    ax.view_init(ELEV, AZIM)
    ax.set_axis_off()


def _view_vector() -> np.ndarray:
    elev, azim = np.radians(ELEV), np.radians(AZIM)
    return np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])


def _draw_scan(ax, geo):
    points, labels = geo["points"], geo["labels"]
    # Hide the far side: cull points whose nearest surface element faces away from the camera.
    vertices, faces = trimesh.remesh.subdivide_to_size(geo["vertices"], geo["faces"], max_edge=2.0)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    nearest = cKDTree(mesh.triangles_center).query(points)[1]
    visible = mesh.face_normals[nearest] @ _view_vector() > 0
    points, labels = points[visible], labels[visible]
    colour = _patch_colours(points, labels, len(geo["kinds"]))
    colours = np.array([HUES[colour[v]] if v >= 0 else BASE for v in labels])
    ax.scatter(*points.T, c=colours, s=1.6, linewidths=0, depthshade=False)


def _draw_mesh(ax, geo):
    vertices, faces = trimesh.remesh.subdivide_to_size(geo["vertices"], geo["faces"], max_edge=3.0)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    view = _view_vector()
    front = mesh.face_normals @ view > 0
    light = view + np.array([0.3, -0.2, 0.7])
    shade = 0.42 + 0.55 * np.clip(mesh.face_normals[front] @ (light / np.linalg.norm(light)), 0, 1)
    colours = np.clip(shade[:, None] * np.array([0.72, 0.80, 0.90]), 0, 1)
    ax.add_collection3d(
        Poly3DCollection(mesh.triangles[front], facecolors=colours, edgecolors=colours, linewidths=0.2)
    )


def _style(ax, grid_axis):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    for side in ("top", "right", "left" if grid_axis == "y" else "bottom"):
        ax.spines[side].set_visible(False)
    for side in ax.spines:
        ax.spines[side].set_color(BASE)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)


def _bars(ax, names, values, title, unit_format):
    y = np.arange(len(names))
    ax.barh(y, values, height=0.62, color=BLUE)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.22)
    for yi, value in zip(y, values, strict=True):
        ax.text(value + max(values) * 0.015, yi, unit_format(value), va="center", fontsize=8.5, color=INK)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    _style(ax, "x")


def _sweep(ax, runs, key, transform, title):
    sigmas = sorted({r["sigma"] for r in runs})
    values = [[transform(r[key]) for r in runs if r["sigma"] == s and r["ok"]] for s in sigmas]
    mean = [np.mean(v) for v in values]
    ax.fill_between(sigmas, [min(v) for v in values], [max(v) for v in values], color=BLUE, alpha=0.14, lw=0)
    ax.plot(sigmas, mean, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2)
    for s, m in zip(sigmas, mean, strict=True):
        ax.annotate(f"{m:.3g}", (s, m), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(sigmas, [f"{s:.2f}" for s in sigmas])
    ax.set_xlim(0.035, 0.215)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("scan noise sigma [mm]", color=MUTED, fontsize=9)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    _style(ax, "y")


def make_figure(results: dict, geometry_runs: list[dict], path: Path) -> None:
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": INK})
    fig = plt.figure(figsize=(13, 14), dpi=150, facecolor="white")
    grid = fig.add_gridspec(
        4,
        4,
        height_ratios=[0.85, 0.85, 1.4, 0.9],
        hspace=0.22,
        wspace=0.05,
        left=0.17,
        right=0.97,
        top=0.945,
        bottom=0.05,
    )
    by_name = {r["part"]: r for r in geometry_runs}
    for column, name in enumerate(SHOWCASE):
        geo = by_name[name]["geometry"]
        for row, draw in enumerate((_draw_scan, _draw_mesh)):
            ax = fig.add_subplot(grid[row, column], projection="3d", computed_zorder=False)
            draw(ax, geo)
            _frame(ax, geo["vertices"])
            if row == 0:
                ax.set_title(name.replace("_", " "), fontsize=10.5, color=INK, y=0.96)

    fig.text(0.02, 0.975, "scan2brep: noisy point cloud to editable B-Rep", fontsize=16, weight="bold")
    fig.text(
        0.02,
        0.855,
        "input scan\n(camera side),\ncoloured by\ndetected\nprimitive\n\ngrey: unassigned\nor outlier",
        fontsize=10,
        color=MUTED,
        va="center",
    )
    fig.text(0.02, 0.66, "reconstructed\nOpenCASCADE\nsolid", fontsize=10, color=MUTED, va="center")

    nominal = [r for r in results["runs"] if r["suite"] == "benchmark" and r["sigma"] == 0.10]
    names = [r["part"].replace("_", " ") for r in nominal]
    lower = grid[2, :].subgridspec(1, 2, wspace=0.12)
    ax_iou = fig.add_subplot(lower[0])
    _bars(
        ax_iou,
        names,
        [100 * (1 - r["iou"]) for r in nominal],
        "Volume mismatch, 100 x (1 - B-Rep IoU) [%]",
        lambda v: f"IoU {1 - v / 100:.4f}",
    )
    ax_cd = fig.add_subplot(lower[1])
    _bars(ax_cd, names, [r["chamfer_mm"] for r in nominal], "Chamfer distance [mm]", lambda v: f"{v:.4f}")
    ax_cd.set_yticklabels([])

    sweep_runs = [r for r in results["runs"] if r["suite"] in ("benchmark", "repeat")]
    holdout = [r for r in results["runs"] if r["suite"] == "holdout"]
    bottom = grid[3, :].subgridspec(1, 3, wspace=0.28)
    panels = [
        (sweep_runs, "iou", lambda v: 100 * (1 - v), "12 parts x 4 scans: 100 x (1 - IoU) [%]"),
        (sweep_runs, "chamfer_mm", float, "12 parts x 4 scans: Chamfer [mm]"),
        (holdout, "iou", lambda v: 100 * (1 - v), "40 held-out parts: 100 x (1 - IoU) [%]"),
    ]
    for cell, (runs, key, transform, title) in zip(bottom, panels, strict=True):
        if runs:
            _sweep(fig.add_subplot(cell), runs, key, transform, title)
    fig.text(
        0.17,
        0.012,
        "Bars: 12 parts at sigma = 0.10 mm, 3 % outliers, 8000 points. Bottom: line = mean, "
        "band = min to max over runs.",
        fontsize=9,
        color=MUTED,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
