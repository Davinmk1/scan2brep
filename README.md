# scan2brep

Reverse engineering of noisy, unstructured 3D point clouds into analytic CAD primitives
(planes, cylinders, spheres, cones) and a single OpenCASCADE B-Rep solid exported as STEP.

![benchmark](figures/scan2brep_benchmark.png)

## Install and use

Python 3.12 or newer. The kernel is provided by `build123d` 0.15.

```bash
pip install -e ".[dev]"
```

```python
import numpy as np
from scan2brep import scan_to_brep

points = np.loadtxt("scan.xyz")  # (N, 3), millimetres
result = scan_to_brep(points, step_path="part.step")

print(result.is_valid, result.num_solids, result.num_faces)
for primitive in result.primitives:
    print(primitive.kind, getattr(primitive, "radius", ""), getattr(primitive, "is_hole", ""))
```

Units are millimetres. Several tolerances are absolute, and the method has been evaluated on
parts between roughly 40 and 100 mm.

## Method

1. **Preprocessing** (`normals.py`). Statistical outlier removal, k-NN PCA normals, sign
   propagation over a minimum spanning tree (Hoppe et al. 1992), with the edge-reflection
   criterion of Koenig and Gumhold (2009) across sharp edges and a convex-hull vote for the
   global sign. The noise level is estimated from the smallest PCA eigenvalue.
2. **Detection** (`segmenter.py`, `primitives.py`). Sequential RANSAC with spatially local
   samples and batched minimal solvers: 3 points for a plane, 2 oriented points for a
   cylinder (Schnabel et al. 2007) or sphere, 3 oriented points for a cone. Candidates are
   restricted to their largest connected component, scored MSAC-style, and refined by
   Levenberg-Marquardt on exact orthogonal distances. Curved fits that two planes explain,
   spheres that a cylinder explains, and fits with residuals above the noise level are rejected.
3. **Material side** (`parity.py`). Whether a cylinder is a bore or a boss is decided by ray
   parity against the supported surfaces, which does not depend on normal orientation.
4. **Regularisation.** Directions within 2 degrees of parallel or orthogonal are snapped, and
   coaxial cylinders share one axis (in the spirit of GlobFit, Li et al. 2011).
5. **Solid construction** (`reconstruct.py`).
   - Planes, bosses and partial surfaces split an enlarged bounding box into cells. A cell is
     material if the generalised winding number (Barill et al. 2018) of the oriented inliers
     exceeds 1/2. The union of material cells is the base solid. There are no per-part
     templates and no axis-alignment assumption.
   - Full-circle bores, counterbores and countersinks are subtracted to their measured depth,
     or through the part where the end is open.
   - Cylinder ends without a segmented face receive an inferred cap plane (narrow step
     annuli, shallow floors).

## Evaluation

Scans are synthesised from ground-truth `build123d` solids: 8000 points, Gaussian noise along
the surface normal (sigma 0.05, 0.10, 0.20 mm) and 3 % uniform outliers. The reconstruction
sees only the points. IoU is `vol(ref & rec) / vol(ref + rec)` from exact B-Rep booleans.
Chamfer is the symmetric mean point-to-triangle distance on fine tessellations.

```bash
python benchmarks/run_benchmark.py     # about 6 minutes on 8 worker processes
pytest -v
```

### Twelve mechanical parts

| sigma [mm] | valid single solid | mean IoU | min IoU | mean Chamfer [mm] | median bore radius error [mm] | median axis error [deg] |
|---|---|---|---|---|---|---|
| 0.05 | 12/12 | 0.9992 | 0.9984 | 0.0037 | 0.0025 | 0.007 |
| 0.10 | 12/12 | 0.9984 | 0.9968 | 0.0071 | 0.0047 | 0.019 |
| 0.20 | 12/12 | 0.9966 | 0.9936 | 0.0136 | 0.0097 | 0.044 |

Targets (12/12 valid, mean IoU > 0.94, mean Chamfer < 0.25 mm, median bore radius error
< 0.08 mm, median axis error < 0.5 deg) are met at all three noise levels.

Per part at sigma = 0.10 mm:

| part | IoU | Chamfer [mm] | Hausdorff [mm] | faces (rec / ref) | median bore radius error [mm] |
|---|---|---|---|---|---|
| mounting_plate_2bore | 0.9982 | 0.0062 | 0.025 | 8 / 8 | 0.0121 |
| mounting_plate_4bore | 0.9989 | 0.0047 | 0.059 | 10 / 10 | 0.0063 |
| l_bracket | 0.9979 | 0.0077 | 0.044 | 11 / 11 | 0.0033 |
| flanged_bearing_hub | 0.9989 | 0.0048 | 0.039 | 10 / 10 | 0.0044 |
| stepped_shaft_axial_bore | 0.9990 | 0.0059 | 0.022 | 8 / 8 | 0.0065 |
| dual_axis_manifold | 0.9991 | 0.0050 | 0.029 | 11 / 11 | 0.0018 |
| counterbored_clamp_block | 0.9972 | 0.0107 | 0.042 | 13 / 13 | 0.0036 |
| flanged_collar | 0.9978 | 0.0071 | 0.052 | 12 / 12 | 0.0124 |
| cylindrical_housing | 0.9989 | 0.0066 | 0.018 | 6 / 6 | 0.0058 |
| pillow_block | 0.9986 | 0.0060 | 0.044 | 13 / 13 | 0.0047 |
| countersunk_plate | 0.9968 | 0.0127 | 0.079 | 10 / 10 | 0.0035 |
| domed_boss_plate | 0.9993 | 0.0073 | 0.050 | 11 / 11 | 0.0043 |

### Repeat scans and held-out parts

The twelve parts above were used during development, so their numbers alone say little about
generalisation. Two further suites are reported:

- **repeat**: the same parts with three new scan seeds.
- **holdout**: 40 parts from `benchmarks/random_parts.py` (seeds 200-239) with random
  dimensions, hole layouts and 3D pose, first evaluated after the algorithm was frozen.
  Earlier random seeds (0-23 and 100-139) were used for debugging; 100-139 exposed
  inside-out reconstructions that motivated the ray-parity stage.

| suite | sigma [mm] | valid | mean IoU | min IoU | mean Chamfer [mm] | max Hausdorff [mm] | feature recall |
|---|---|---|---|---|---|---|---|
| repeat | 0.05 | 36/36 | 0.9991 | 0.9980 | 0.0043 | 0.04 | 1.000 |
| repeat | 0.10 | 36/36 | 0.9981 | 0.9959 | 0.0076 | 0.15 | 1.000 |
| repeat | 0.20 | 36/36 | 0.9962 | 0.9904 | 0.0148 | 0.28 | 1.000 |
| holdout | 0.05 | 40/40 | 0.9992 | 0.9979 | 0.0036 | 0.37 | 1.000 |
| holdout | 0.10 | 40/40 | 0.9984 | 0.9957 | 0.0067 | 0.38 | 1.000 |
| holdout | 0.20 | 40/40 | 0.9970 | 0.9933 | 0.0128 | 2.05 | 0.990 |

The reconstructed face count equals the reference face count in all 264 runs of the three
suites. In two holdout runs at sigma = 0.20 mm one of five reference cylinders was not
matched by a detected primitive.

Disabling regularisation (12 parts, sigma = 0.10 mm) leaves mean IoU at 0.998 but raises the
median axis error from 0.019 to 0.26 degrees.

Full per-run records are in `benchmarks/results.json`. `benchmarks/scan2brep_showcase.json`
holds labelled point clouds and meshes for a WebGL viewer.

## Limitations

- **Synthetic data only.** Scans cover the whole surface with independent Gaussian noise.
  Occlusion, registration error, anisotropic noise and missing regions are not modelled, and
  no physical scanner data has been evaluated. Expect worse results on real scans.
- **Four surface types.** No tori, fillets or free-form surfaces.
- **Feature size.** Features only a few point spacings across (about 1.3 mm here) are at the
  limit: shallow counterbores and narrow faces are the observed weak cases. Walls thinner
  than about 4 mm were not tested.
- **Part variety.** The parts, including the random ones, are prismatic and turned machine
  parts from a small set of families. Holdout results show independence from dimensions and
  pose, not coverage of arbitrary CAD.
- **Regularisation assumes design intent.** Intentional angles within 2 degrees of parallel
  or perpendicular would be snapped; use `segment_primitives(..., regularize=False)`.
- **Output** is a B-Rep with analytic faces, not a parametric feature history.
- **Kernel booleans.** OpenCASCADE booleans between nearly coincident solids can fail
  silently. The IoU metric cross-checks three boolean results and, if they disagree, shifts
  the candidate by at most 5 micrometres before recomputing.

## Layout

```
src/scan2brep/
  normals.py      outlier removal, noise estimate, oriented normals
  primitives.py   primitive types, minimal solvers, RANSAC, LM refinement
  segmenter.py    multi-primitive extraction, merging, regularisation
  parity.py       orientation-free inside/outside test
  reconstruct.py  cell decomposition, bores, STEP export
  metrics.py      B-Rep IoU, Chamfer, parameter errors
  synthetic.py    scan simulation
  parts.py        twelve ground-truth parts
  pipeline.py     scan_to_brep
benchmarks/       benchmark runner, random parts, figure
tests/            solver, segmentation and end-to-end tests
```

## References

- H. Hoppe et al., Surface reconstruction from unorganized points, SIGGRAPH 1992.
- R. Schnabel, R. Wahl, R. Klein, Efficient RANSAC for point-cloud shape detection, CGF 2007.
- S. Koenig, S. Gumhold, Consistent propagation of normal orientations in point clouds, VMV 2009.
- Y. Li et al., GlobFit: consistently fitting primitives by discovering global relations,
  SIGGRAPH 2011.
- G. Barill et al., Fast winding numbers for soups and clouds, SIGGRAPH 2018.

## License

MIT, Copyright (c) 2026 Davin Kaufmann.
