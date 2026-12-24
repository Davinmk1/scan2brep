"""Scan-to-B-Rep benchmark.

Suites
  benchmark  12 mechanical parts, 3 noise levels, scan seed 0
  repeat     the same parts and noise levels with 3 further scan seeds
  holdout    40 randomly dimensioned, randomly posed parts (seeds 200-239) at 3 noise levels
  ablation   the 12 parts at sigma = 0.10 mm without geometric regularisation

The 12 named parts and random seeds 0-23 and 100-139 were used while developing the
algorithm (seeds 100-139 exposed normal-orientation failures that led to the ray-parity
stage).  The holdout seeds 200-239 were first evaluated after the algorithm was frozen.

Usage: python benchmarks/run_benchmark.py [--jobs 8] [--quick]
"""

from __future__ import annotations

import os

# One BLAS thread per worker, so that parallel workers do not oversubscribe the machine.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from random_parts import random_part  # noqa: E402

from scan2brep.metrics import brep_iou, parameter_errors, reference_features, surface_distance  # noqa: E402
from scan2brep.normals import remove_statistical_outliers  # noqa: E402
from scan2brep.parts import PARTS  # noqa: E402
from scan2brep.pipeline import scan_to_brep  # noqa: E402
from scan2brep.synthetic import brep_to_mesh, scan_solid  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
SIGMAS = (0.05, 0.10, 0.20)
N_POINTS = 8000
OUTLIERS = 0.03
HOLDOUT_SEEDS = range(200, 240)
TARGETS = {
    "valid": 12,
    "mean_iou_min": 0.94,
    "mean_chamfer_mm_max": 0.25,
    "median_bore_radius_error_mm_max": 0.08,
    "median_axis_error_deg_max": 0.5,
}


def _geometry(scan, result) -> dict:
    """Point labels and reconstructed mesh for the figure and the WebGL export."""
    keep = np.flatnonzero(remove_statistical_outliers(scan.points))
    labels = np.full(len(scan.points), -1)
    for index, prim in enumerate(result.primitives):
        labels[keep[prim.inliers]] = index
    mesh = brep_to_mesh(result.part, tolerance=0.08, angular_tolerance=0.2)
    return {
        "points": scan.points,
        "labels": labels,
        "kinds": [p.kind for p in result.primitives],
        "vertices": np.asarray(mesh.vertices),
        "faces": np.asarray(mesh.faces),
    }


def evaluate(task: dict) -> dict:
    """Run one part through scan synthesis, reconstruction and scoring."""
    record = {k: task[k] for k in ("suite", "sigma", "scan_seed")}
    try:
        if task["suite"] == "holdout":
            record["part"], reference = random_part(task["part"])
        else:
            record["part"], reference = task["part"], PARTS[task["part"]]()
        scan = scan_solid(reference, N_POINTS, task["sigma"], OUTLIERS, task["scan_seed"])
        step = None
        if task["suite"] != "ablation":
            name = f"{record['part']}_s{int(task['sigma'] * 100):03d}_r{task['scan_seed']}.step"
            step = BENCH / "step" / task["suite"] / name
        start = time.perf_counter()
        result = scan_to_brep(scan.points, step_path=step, regularize=task["suite"] != "ablation")
        record["runtime_s"] = time.perf_counter() - start
        chamfer, hausdorff = surface_distance(reference, result.part)
        errors = parameter_errors(result.primitives, reference_features(reference))
        record.update(
            ok=True,
            iou=brep_iou(reference, result.part),
            chamfer_mm=chamfer,
            hausdorff_mm=hausdorff,
            is_valid=result.is_valid,
            num_solids=result.num_solids,
            step_is_valid=result.step_is_valid,
            step_volume_error=result.step_volume_error,
            faces=result.num_faces,
            reference_faces=len(reference.faces()),
            num_primitives=len(result.primitives),
            features=errors,
        )
        if task.get("geometry"):
            record["geometry"] = _geometry(scan, result)
    except Exception as error:  # a failed reconstruction is a result, not a crash
        record.setdefault("part", str(task["part"]))
        record.update(ok=False, error=f"{type(error).__name__}: {error}", trace=traceback.format_exc())
    return record


def summarise(runs: list[dict]) -> dict:
    """Aggregate a list of runs; failed reconstructions count with IoU 0."""
    done = [r for r in runs if r["ok"]]
    matches = [m for r in done for m in r["features"]["matches"]]
    bores = [m["size_error"] for m in matches if m["kind"] == "cylinder" and m["is_hole"]]
    axes = [m["axis_error_deg"] for m in matches if m["axis_error_deg"] is not None]
    valid = [r for r in done if r["is_valid"] and r["num_solids"] == 1 and r["step_is_valid"] is not False]

    def stat(fn, values):
        return float(fn(values)) if len(values) else None

    return {
        "runs": len(runs),
        "failures": len(runs) - len(done),
        "valid": len(valid),
        "mean_iou": stat(np.mean, [r.get("iou", 0.0) for r in runs]),
        "min_iou": stat(np.min, [r.get("iou", 0.0) for r in runs]),
        "mean_chamfer_mm": stat(np.mean, [r["chamfer_mm"] for r in done]),
        "max_chamfer_mm": stat(np.max, [r["chamfer_mm"] for r in done]),
        "max_hausdorff_mm": stat(np.max, [r["hausdorff_mm"] for r in done]),
        "median_bore_radius_error_mm": stat(np.median, bores),
        "median_axis_error_deg": stat(np.median, axes),
        "feature_recall": stat(np.mean, [r["features"]["recall"] for r in done]),
        "spurious_primitives": int(sum(r["features"]["spurious"] for r in done)),
        "face_count_match": sum(r["faces"] == r["reference_faces"] for r in done),
        "max_step_volume_error": stat(
            np.max, [r["step_volume_error"] for r in done if r["step_volume_error"] is not None]
        ),
        "median_runtime_s": stat(np.median, [r["runtime_s"] for r in done]),
    }


def check_targets(summary: dict) -> dict:
    return {
        "valid": summary["valid"] == TARGETS["valid"],
        "mean_iou": summary["mean_iou"] > TARGETS["mean_iou_min"],
        "mean_chamfer": summary["mean_chamfer_mm"] < TARGETS["mean_chamfer_mm_max"],
        "median_bore_radius_error": summary["median_bore_radius_error_mm"]
        < TARGETS["median_bore_radius_error_mm_max"],
        "median_axis_error": summary["median_axis_error_deg"] < TARGETS["median_axis_error_deg_max"],
    }


def export_showcase(runs: list[dict], path: Path) -> None:
    """Compact WebGL-ready JSON: one labelled point cloud and mesh per part."""
    rng = np.random.default_rng(0)
    parts = []
    for run in runs:
        geo = run["geometry"]
        pick = rng.choice(len(geo["points"]), size=min(2000, len(geo["points"])), replace=False)
        parts.append(
            {
                "name": run["part"],
                "sigma_mm": run["sigma"],
                "iou": round(run["iou"], 5),
                "chamfer_mm": round(run["chamfer_mm"], 5),
                "points": np.round(geo["points"][pick], 2).tolist(),
                "labels": geo["labels"][pick].tolist(),
                "primitive_types": geo["kinds"],
                "vertices": np.round(geo["vertices"], 3).tolist(),
                "faces": geo["faces"].tolist(),
            }
        )
    featured = next(p for p in parts if p["name"] == "flanged_bearing_hub")
    payload = {
        "vertices": featured["vertices"],
        "faces": featured["faces"],
        "meta": {k: featured[k] for k in ("name", "sigma_mm", "iou", "chamfer_mm")},
        "parts": parts,
    }
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--quick", action="store_true", help="only the 12-part suite")
    parser.add_argument(
        "--copy-to",
        type=Path,
        default=None,
        help="optional directory to copy showcase JSON into",
    )
    args = parser.parse_args()

    tasks = [
        {"suite": "benchmark", "part": n, "sigma": s, "scan_seed": 0, "geometry": s == 0.10}
        for s in SIGMAS
        for n in PARTS
    ]
    if not args.quick:
        tasks += [
            {"suite": "repeat", "part": n, "sigma": s, "scan_seed": seed}
            for s in SIGMAS
            for n in PARTS
            for seed in (1, 2, 3)
        ]
        tasks += [
            {"suite": "holdout", "part": seed, "sigma": s, "scan_seed": seed}
            for s in SIGMAS
            for seed in HOLDOUT_SEEDS
        ]
        tasks += [{"suite": "ablation", "part": n, "sigma": 0.10, "scan_seed": 0} for n in PARTS]

    started = time.perf_counter()
    print(f"running {len(tasks)} reconstructions on {args.jobs} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(evaluate, tasks))
    wall = time.perf_counter() - started

    geometry_runs = [r for r in runs if "geometry" in r]
    summary: dict = {}
    for suite in dict.fromkeys(t["suite"] for t in tasks):
        for sigma in SIGMAS:
            group = [r for r in runs if r["suite"] == suite and r["sigma"] == sigma]
            if group:
                summary.setdefault(suite, {})[f"{sigma:.2f}"] = summarise(group)
    checks = {s: check_targets(summary["benchmark"][s]) for s in summary["benchmark"]}

    header = f"{'suite':10s} {'sigma':>5s} {'valid':>8s} {'mIoU':>7s} {'minIoU':>7s} {'CD mm':>7s} "
    print(header + f"{'r err':>7s} {'ax deg':>7s} {'recall':>6s} {'faces=':>7s}")
    for suite, by_sigma in summary.items():
        for sigma, s in by_sigma.items():
            print(
                f"{suite:10s} {sigma:>5s} {s['valid']:>4d}/{s['runs']:<3d} {s['mean_iou']:7.4f} "
                f"{s['min_iou']:7.4f} {s['mean_chamfer_mm']:7.4f} {s['median_bore_radius_error_mm']:7.4f} "
                f"{s['median_axis_error_deg']:7.4f} {s['feature_recall']:6.3f} "
                f"{s['face_count_match']:>3d}/{s['runs']}"
            )
    for run in runs:
        if not run["ok"]:
            print(f"FAILED {run['suite']} {run['part']} sigma={run['sigma']}: {run['error']}")

    payload = {
        "config": {
            "points_per_scan": N_POINTS,
            "outlier_fraction": OUTLIERS,
            "noise_sigma_mm": list(SIGMAS),
            "holdout_seeds": [HOLDOUT_SEEDS.start, HOLDOUT_SEEDS.stop - 1],
            "python": platform.python_version(),
            "jobs": args.jobs,
            "wall_time_s": round(wall, 1),
        },
        "targets": TARGETS,
        "target_checks": checks,
        "summary": summary,
        "runs": [{k: v for k, v in r.items() if k not in ("geometry", "trace")} for r in runs],
    }
    name = "results_quick.json" if args.quick else "results.json"
    (BENCH / name).write_text(json.dumps(payload, indent=1), encoding="utf-8")

    passed = all(all(c.values()) for c in checks.values())
    if len(geometry_runs) == len(PARTS) and all(r["ok"] for r in geometry_runs):
        showcase = BENCH / "scan2brep_showcase.json"
        export_showcase(geometry_runs, showcase)
        if args.copy_to is not None and args.copy_to.is_dir():
            shutil.copy2(showcase, args.copy_to / showcase.name)
            print(f"copied showcase to {args.copy_to}")
        if not args.quick:
            from figure import make_figure

            make_figure(payload, geometry_runs, ROOT / "figures" / "scan2brep_benchmark.png")
    print(f"targets {'PASSED' if passed else 'FAILED'} in {wall:.0f} s wall time")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
