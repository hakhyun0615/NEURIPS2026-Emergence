"""Spectral measures: erank, s_τ, spectral gap, participation ratio."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.linalg import svd


@dataclass
class SpectralResult:
    """All spectral measures from one patching matrix."""

    erank: float
    s_90: int
    s_95: int
    top1_variance: float  # σ₁² / Σσᵢ²
    spectral_gap: float  # σ₁ / σ₂
    participation_ratio: float  # (Σσᵢ²)² / Σσᵢ⁴
    singular_values: List[float] = field(default_factory=list)
    s_group: Optional[float] = None
    modularity_ratio: Optional[float] = None
    n_groups: Optional[int] = None


def compute_erank(sigma: np.ndarray) -> float:
    """erank = exp(-Σ σ̄ᵢ log σ̄ᵢ) where σ̄ᵢ = σᵢ / Σσⱼ."""
    sv = sigma[sigma > 1e-12]
    if len(sv) == 0:
        return 1.0
    sv_norm = sv / sv.sum()
    entropy = -float(np.sum(sv_norm * np.log(sv_norm)))
    return float(np.exp(entropy))


def compute_threshold_rank(sigma: np.ndarray, tau: float) -> int:
    """Minimum k such that top-k singular values explain ≥ τ fraction of variance."""
    sv_sq = sigma**2
    total = sv_sq.sum()
    if total < 1e-12:
        return 1
    cumvar = np.cumsum(sv_sq) / total
    return int(np.searchsorted(cumvar, tau)) + 1


def compute_all_measures(P: np.ndarray, groups: dict = None) -> SpectralResult:
    """Compute all spectral measures from patching matrix P."""
    _, sigma, _ = svd(P, full_matrices=False)

    erank = compute_erank(sigma)
    s_90 = compute_threshold_rank(sigma, 0.90)
    s_95 = compute_threshold_rank(sigma, 0.95)

    sv_sq = sigma**2
    total_var = float(sv_sq.sum())
    top1_var = float(sv_sq[0] / total_var) if total_var > 0 else 0.0
    spec_gap = float(sigma[0] / sigma[1]) if len(sigma) > 1 and sigma[1] > 1e-12 else float("inf")

    sv_4 = float((sigma**4).sum())
    part_ratio = float(total_var**2 / sv_4) if sv_4 > 0 else 1.0

    result = SpectralResult(
        erank=erank,
        s_90=s_90,
        s_95=s_95,
        top1_variance=top1_var,
        spectral_gap=spec_gap,
        participation_ratio=part_ratio,
        singular_values=sigma.tolist(),
    )

    if groups is not None:
        from .groups import compute_grouped_erank

        s_group, n_groups = compute_grouped_erank(P, groups)
        result.s_group = s_group
        result.n_groups = n_groups
        result.modularity_ratio = erank / s_group if s_group > 1e-12 else float("inf")

    return result
