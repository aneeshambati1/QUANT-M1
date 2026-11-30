"""PSD-safe stress covariance (Mission 3, F6).

Builds a stressed covariance that is mathematically valid (symmetric, finite,
positive semidefinite within tolerance). It does NOT use elementwise
max(rho, 0.70), which can destroy PSD. Instead it blends the correlation
matrix toward a constant-correlation target and scales volatilities, then
applies an eigenvalue floor to guarantee PSD.

This module grants no authority and routes no orders.
"""
from __future__ import annotations

import math
import numpy as np


def _validate_cov(cov: np.ndarray) -> np.ndarray:
    C = np.asarray(cov, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1] or C.shape[0] < 1:
        raise ValueError("cov must be a square non-empty matrix")
    if not np.all(np.isfinite(C)):
        raise ValueError("cov must be finite")
    return C


def is_psd(C: np.ndarray, tol: float = 1e-8) -> bool:
    C = _validate_cov(C)
    sym = 0.5 * (C + C.T)
    if not np.allclose(C, sym, atol=1e-10):
        return False
    eig = float(np.linalg.eigvalsh(sym).min())
    return eig >= -tol


def nearest_psd(C: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    """Symmetrize and floor eigenvalues to guarantee PSD."""
    C = _validate_cov(C)
    sym = 0.5 * (C + C.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, floor)
    out = (eigvecs * eigvals) @ eigvecs.T
    return 0.5 * (out + out.T)


def stress_covariance(
    cov: np.ndarray,
    *,
    target_corr: float = 0.70,
    vol_multiplier: float = 1.5,
    blend: float = 1.0,
    eig_floor: float = 1e-10,
) -> np.ndarray:
    """Stress a covariance matrix while preserving PSD.

    Steps:
      1. Extract vols and correlation from input cov.
      2. Blend correlation toward constant target_corr (blend in [0,1]).
      3. Scale vols by vol_multiplier (>= 1 for stress; <1 allowed but unusual).
      4. Reconstruct covariance; apply eigenvalue floor -> guaranteed PSD.

    target_corr in [-1, 1]; for small asset counts the constant-correlation
    matrix may be indefinite, so the eigenvalue floor is essential. blend=0
    returns the original (floored) covariance; blend=1 full constant-corr target.
    """
    C = _validate_cov(C)
    n = C.shape[0]
    if isinstance(target_corr, bool) or not isinstance(target_corr, (int, float)) or not -1.0 <= target_corr <= 1.0:
        raise ValueError("target_corr must be in [-1, 1]")
    if isinstance(vol_multiplier, bool) or not isinstance(vol_multiplier, (int, float)) or vol_multiplier <= 0 or not math.isfinite(vol_multiplier):
        raise ValueError("vol_multiplier must be finite and > 0")
    if isinstance(blend, bool) or not isinstance(blend, (int, float)) or not 0.0 <= blend <= 1.0:
        raise ValueError("blend must be in [0, 1]")
    if eig_floor <= 0:
        raise ValueError("eig_floor must be > 0")

    var = np.diag(C).copy()
    if np.any(var <= 0):
        raise ValueError("covariance diagonal must be positive")
    std = np.sqrt(var)
    corr = C / np.outer(std, std)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)

    target = np.full((n, n), float(target_corr))
    np.fill_diagonal(target, 1.0)
    stressed_corr = (1.0 - blend) * corr + blend * target
    np.fill_diagonal(stressed_corr, 1.0)

    stressed_std = std * float(vol_multiplier)
    out = stressed_corr * np.outer(stressed_std, stressed_std)
    out = nearest_psd(out, floor=eig_floor)
    return out
