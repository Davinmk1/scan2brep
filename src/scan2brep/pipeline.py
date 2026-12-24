"""One-call scan-to-solid pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .normals import estimate_normals_pca, remove_statistical_outliers
from .reconstruct import ReconstructionResult, reconstruct_brep
from .segmenter import segment_primitives


def scan_to_brep(
    points: np.ndarray, step_path: str | Path | None = None, seed: int = 0, regularize: bool = True
) -> ReconstructionResult:
    """Outlier removal, oriented normals, primitive segmentation and B-Rep reconstruction.

    ``result.primitives[i].inliers`` index into the outlier-filtered cloud returned by
    ``points[remove_statistical_outliers(points)]``.
    """
    points = np.asarray(points, dtype=float)
    clean = points[remove_statistical_outliers(points)]
    normals = estimate_normals_pca(clean)
    primitives = segment_primitives(clean, normals, seed=seed, regularize=regularize)
    return reconstruct_brep(primitives, clean, step_path=step_path, seed=seed)
