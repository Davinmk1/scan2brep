"""scan2brep: analytic primitive fitting and B-Rep reconstruction from 3D scans."""

from .normals import estimate_normals_pca, remove_statistical_outliers
from .pipeline import scan_to_brep
from .primitives import (
    ConePrimitive,
    CylinderPrimitive,
    PlanePrimitive,
    SpherePrimitive,
    ransac_fit,
    refine_primitive,
)
from .reconstruct import ReconstructionResult, reconstruct_brep
from .segmenter import segment_primitives

__version__ = "0.1.0"

__all__ = [
    "ConePrimitive",
    "CylinderPrimitive",
    "PlanePrimitive",
    "ReconstructionResult",
    "SpherePrimitive",
    "estimate_normals_pca",
    "ransac_fit",
    "reconstruct_brep",
    "refine_primitive",
    "remove_statistical_outliers",
    "scan_to_brep",
    "segment_primitives",
]
