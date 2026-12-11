"""Projected-coordinate kNNDM with Ward clustering and a fixed candidate grid."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp, wasserstein_distance


@dataclass(frozen=True)
class Result:
    folds: np.ndarray
    prediction_distances: np.ndarray
    loo_distances: np.ndarray
    cv_distances: np.ndarray
    wasserstein: float
    ks_pvalue: float
    selected_clusters: int | None
    candidate_scores: tuple[tuple[int, float], ...]


def _points(value, minimum):
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < minimum:
        raise ValueError(f"Expected at least {minimum} two-dimensional points")
    if not np.isfinite(points).all():
        raise ValueError("Coordinates must be finite")
    return points


def _cv_distances(points, folds):
    result = np.empty(len(points))
    for fold in np.unique(folds):
        test = folds == fold
        result[test] = cKDTree(points[~test]).query(points[test])[0]
    return result


def _merge(clusters, projected, k):
    counts = np.bincount(clusters)
    centers = np.bincount(clusters, weights=projected) / counts
    order = np.argsort(centers, kind="stable")
    large = order[counts[order] * k >= len(clusters)]
    small = order[counts[order] * k < len(clusters)]
    fold_by_cluster = np.empty(len(counts), dtype=np.int64)
    fold_by_cluster[large] = np.arange(len(large))
    if len(small):
        fold_by_cluster[small] = len(large) + np.arange(len(small)) % (k - len(large))
    return fold_by_cluster[clusters]


def knndm(training, prediction, k=5, *, max_fold_proportion=0.5, n_candidates=100, seed=0, alpha=0.05):
    """Return target-oriented CV folds and empirical distance diagnostics.

    Inputs must share a projected CRS. Distances use input coordinate units.
    The Ward candidate search follows the published principal-component
    merge. Random fallback uses balanced folds and NumPy's seeded generator.
    """
    training = _points(training, 3)
    prediction = _points(prediction, 1)
    n = len(training)
    if not isinstance(k, (int, np.integer)) or not 2 <= k <= n:
        raise ValueError("k must be an integer between 2 and the number of training points")
    if not isinstance(n_candidates, (int, np.integer)) or n_candidates < 2:
        raise ValueError("At least two candidate grid positions are required")
    if not math.ceil(n / k) / n <= max_fold_proportion < 1:
        raise ValueError("The maximum fold proportion cannot accommodate k nonempty folds")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")

    tree = cKDTree(training)
    prediction_distances = tree.query(prediction)[0]
    # The second query result excludes the point itself, but retains zero
    # when a different training observation occupies the same location.
    loo_distances = tree.query(training, k=2)[0][:, 1]
    if not np.isfinite(prediction_distances).all() or not np.isfinite(loo_distances).all():
        raise ValueError("Coordinate differences exceed the supported numeric range")
    pvalue = float(ks_2samp(loo_distances, prediction_distances, alternative="greater").pvalue)
    if pvalue >= alpha:
        folds = np.random.default_rng(seed).permutation(np.arange(n) % k)
        distances = _cv_distances(training, folds)
        return Result(folds + 1, prediction_distances, loo_distances, distances,
                      float(wasserstein_distance(distances, prediction_distances)), pvalue, None, ())

    if n > 5000:
        raise ValueError("The development Ward implementation supports at most 5,000 training points")
    upper = max(k, n - 2)
    grid = np.unique(np.rint(np.geomspace(k, upper, n_candidates)).astype(int))
    dendrogram = linkage(training, method="ward")
    center = training - training.mean(axis=0)
    _, _, axes = np.linalg.svd(center, full_matrices=False)
    component = axes[0]
    component *= 1 if component[np.argmax(np.abs(component))] >= 0 else -1
    projected = center @ component
    assignments = cut_tree(dendrogram, n_clusters=grid)

    scores = []
    winner = None
    for count, clusters in zip(grid, assignments.T):
        folds = _merge(clusters, projected, k)
        size = np.bincount(folds, minlength=k)
        if np.any(size == 0) or np.max(size) / n > max_fold_proportion:
            continue
        distances = _cv_distances(training, folds)
        score = float(wasserstein_distance(distances, prediction_distances))
        scores.append((int(count), score))
        if winner is None or score < winner[0]:
            winner = (score, folds, distances, int(count))
    if winner is None:
        raise ValueError("No spatial candidate satisfies the fold-size limit")
    score, folds, distances, count = winner
    return Result(folds + 1, prediction_distances, loo_distances, distances, score, pvalue, count, tuple(scores))
