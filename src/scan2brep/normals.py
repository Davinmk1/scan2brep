"""Point-cloud preprocessing: outlier removal, noise estimation and oriented normals."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
from scipy.spatial import ConvexHull, QhullError, cKDTree

SMOOTH_COS = 0.75  # neighbouring normals closer than ~41 degrees count as one smooth patch


def point_spacing(points: np.ndarray, k: int = 8) -> float:
    """Median equivalent sample spacing, sqrt(pi * r_k^2 / k), of a surface point cloud."""
    k = min(k, len(points) - 1)
    dist, _ = cKDTree(points).query(points, k=k + 1)
    return float(np.median(dist[:, -1]) * np.sqrt(np.pi / k))


def remove_statistical_outliers(points: np.ndarray, k: int = 12, factor: float = 1.9) -> np.ndarray:
    """Boolean mask of points whose mean k-NN distance is below ``factor`` times the median."""
    k = min(k, len(points) - 1)
    dist, _ = cKDTree(points).query(points, k=k + 1)
    mean_dist = dist[:, 1:].mean(axis=1)
    return mean_dist <= factor * np.median(mean_dist)


def _local_pca(points: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eigen-decomposition of every k-NN covariance matrix (vectorised)."""
    k = min(k, len(points) - 1)
    _, idx = cKDTree(points).query(points, k=k + 1)
    nbrs = points[idx]
    centred = nbrs - nbrs.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centred, centred) / (k + 1)
    evals, evecs = np.linalg.eigh(cov)
    return evals, evecs, idx


def estimate_noise(points: np.ndarray, k: int = 16) -> float:
    """Robust estimate of the normal-direction noise level.

    The smallest PCA eigenvalue of a locally flat neighbourhood equals the noise variance.
    The median over all points ignores the minority of neighbourhoods at edges and on
    small-radius surfaces.  The estimate includes the (k+1)/(k-2) small-sample correction.
    """
    evals, _, _ = _local_pca(points, k)
    k_eff = min(k, len(points) - 1) + 1
    return float(np.sqrt(max(np.median(evals[:, 0]), 0.0) * k_eff / max(k_eff - 3, 1)))


def _reflected(normals: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mirror normals in the plane orthogonal to each (unit) edge direction."""
    return normals - 2.0 * np.einsum("ij,ij->i", normals, edges)[:, None] * edges


def _orient_mst(points: np.ndarray, normals: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Propagate a consistent sign along a minimum spanning tree of the k-NN graph.

    This is Hoppe's (1992) Riemannian MST.  Across sharp edges, where the plain dot product
    of the two normals is near zero and its sign is arbitrary, it uses the edge-reflection
    criterion of Koenig and Gumhold (2009): the source normal is mirrored in the plane
    orthogonal to the connecting edge before comparison.  Reflection is not applied to
    agreeing normals, because short edges between noisy samples have unreliable directions.
    """
    n = len(points)
    rows = np.repeat(np.arange(n), idx.shape[1] - 1)
    cols = idx[:, 1:].ravel()
    edges = points[cols] - points[rows]
    dist = np.linalg.norm(edges, axis=1)
    edges = edges / (dist[:, None] + 1e-12)
    plain = np.abs(np.einsum("ij,ij->i", normals[rows], normals[cols]))
    mirrored = np.abs(np.einsum("ij,ij->i", _reflected(normals[rows], edges), normals[cols]))
    cos = np.where(plain >= SMOOTH_COS, plain, mirrored)
    # Normal agreement dominates; the small distance term favours short, reliable edges.
    weight = 1.0 - np.minimum(cos, 1.0) + 2e-2 * dist / (np.median(dist) + 1e-12) + 1e-9
    graph = csr_matrix((weight, (rows, cols)), shape=(n, n))
    graph = graph.maximum(graph.T)
    tree = minimum_spanning_tree(graph)
    tree = tree + tree.T
    n_comp, labels = connected_components(tree, directed=False)

    oriented = normals.copy()
    for comp in range(n_comp):
        members = np.flatnonzero(labels == comp)
        root = members[np.argmax(points[members, 2])]
        if oriented[root, 2] < 0:
            oriented[root] *= -1
        order, pred = breadth_first_order(tree, root, directed=False, return_predecessors=True)
        for node in order[1:]:
            parent = pred[node]
            source = oriented[parent]
            if abs(oriented[node] @ source) < SMOOTH_COS:
                edge = points[node] - points[parent]
                edge = edge / (np.linalg.norm(edge) + 1e-12)
                source = source - 2.0 * (source @ edge) * edge
            if oriented[node] @ source < 0:
                oriented[node] *= -1
    return oriented, labels


def _orient_outward(points: np.ndarray, normals: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Fix the global sign of each component using convex-hull vertices.

    At a hull vertex p with outward normal n the supporting hyperplane gives n . (p - c) > 0
    for any interior point c, so the vertices vote on whether the component is inside out.
    """
    try:
        hull = ConvexHull(points).vertices
    except (QhullError, ValueError):
        hull = np.arange(len(points))
    centroid = points.mean(axis=0)
    oriented = normals.copy()
    for comp in np.unique(labels):
        sel = hull[labels[hull] == comp]
        if len(sel) == 0:
            continue
        outward = points[sel] - centroid
        outward /= np.linalg.norm(outward, axis=1, keepdims=True) + 1e-12
        if np.einsum("ij,ij->i", normals[sel], outward).sum() < 0:
            oriented[labels == comp] *= -1
    return oriented


def estimate_normals_pca(points: np.ndarray, k: int = 16, orient: bool = True) -> np.ndarray:
    """Unit normals from local k-NN covariance PCA.

    With ``orient=True`` the signs are made consistent over a Riemannian minimum spanning
    tree and then turned outward using the convex hull.  Remove gross outliers first
    (:func:`remove_statistical_outliers`); they would otherwise dominate the hull.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4:
        raise ValueError("points must be an (N, 3) array with N >= 4")
    _, evecs, idx = _local_pca(points, k)
    normals = evecs[:, :, 0]
    if not orient:
        return normals
    normals, labels = _orient_mst(points, normals, idx)
    return _orient_outward(points, normals, labels)
