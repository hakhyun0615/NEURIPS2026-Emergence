"""Group discovery via spectral clustering on P column correlations."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.linalg import svd, eigvalsh
from sklearn.cluster import SpectralClustering

from .measures import compute_erank


def discover_groups(
    P: np.ndarray,
    threshold_percentile: float = 90,
    max_k: int = 15,
) -> Tuple[Dict[str, List[int]], int]:
    """Discover functional groups from P via spectral clustering.

    1. Identify circuit heads (top percentile of mean |effect|)
    2. Compute correlation affinity among circuit heads
    3. Determine k via eigengap heuristic
    4. Spectral clustering

    Returns: (groups_dict, k)
    """
    mean_effects = np.mean(np.abs(P), axis=0)
    threshold = np.percentile(mean_effects, threshold_percentile)
    circuit_idx = np.where(mean_effects >= threshold)[0]

    if len(circuit_idx) < 3:
        return {"group_0": circuit_idx.tolist()}, 1

    P_circ = P[:, circuit_idx]
    corr = np.corrcoef(P_circ.T)
    corr = np.nan_to_num(corr, nan=0.0)
    affinity = (corr + 1) / 2
    np.fill_diagonal(affinity, 0)

    k = _eigengap_k(affinity, max_k=min(max_k, len(circuit_idx) // 2))

    clustering = SpectralClustering(
        n_clusters=k,
        affinity="precomputed",
        random_state=0,
    ).fit(affinity)

    groups: Dict[str, List[int]] = {}
    for c in range(k):
        mask = clustering.labels_ == c
        groups[f"group_{c}"] = circuit_idx[mask].tolist()

    return groups, k


def _eigengap_k(affinity: np.ndarray, max_k: int = 15) -> int:
    """Eigengap heuristic for optimal cluster count."""
    D = np.diag(affinity.sum(axis=1))
    L = D - affinity
    evals = np.sort(eigvalsh(L))[: max_k + 1]
    gaps = np.diff(evals)
    if len(gaps) < 2:
        return 2
    k = int(np.argmax(gaps[1:])) + 2
    return max(2, k)


def compute_grouped_erank(
    P: np.ndarray,
    groups: Dict[str, List[int]],
) -> Tuple[float, int]:
    """Compute s_group = erank(P_grouped) from group definitions."""
    group_names = sorted(groups.keys())
    n_groups = len(group_names)
    M = P.shape[0]

    P_grouped = np.zeros((M, n_groups), dtype=np.float32)
    for g, name in enumerate(group_names):
        cols = groups[name]
        if len(cols) > 0:
            P_grouped[:, g] = P[:, cols].mean(axis=1)

    _, sigma, _ = svd(P_grouped, full_matrices=False)
    return compute_erank(sigma), n_groups
