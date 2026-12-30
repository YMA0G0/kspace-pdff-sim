"""Cramér-Rao Bound (CRB) and delta-method variance for 1-voxel multi-echo GRE."""

from __future__ import annotations

import numpy as np

from .physics import FatSpectrum, jacobian_1voxel, pdff_gradient


def fisher_information_matrix(
    theta: np.ndarray,
    te_sec: np.ndarray,
    sigma: float,
    spectrum: FatSpectrum,
) -> np.ndarray:
    """Compute the 5x5 Fisher Information Matrix F = (2 / sigma^2) * Re(J^H J).

    Args:
        theta: Parameter vector [rho_w, rho_f, phi, R2s, psi].
        te_sec: Echo times in seconds, shape (M,).
        sigma: Noise standard deviation such that E[|n|^2] = sigma^2.
        spectrum: FatSpectrum instance.
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive.")
    jac = jacobian_1voxel(theta, te_sec, spectrum)
    fim = (2.0 / (sigma ** 2)) * np.real(jac.conj().T @ jac)
    # Enforce exact symmetry against floating-point roundoff
    return 0.5 * (fim + fim.T)


def crb_matrix(
    theta: np.ndarray,
    te_sec: np.ndarray,
    sigma: float,
    spectrum: FatSpectrum,
) -> np.ndarray:
    """Compute the 5x5 Cramér-Rao Bound covariance matrix F^{-1}."""
    fim = fisher_information_matrix(theta, te_sec, sigma, spectrum)
    return np.linalg.inv(fim)


def crb_pdff_variance(
    theta: np.ndarray,
    te_sec: np.ndarray,
    sigma: float,
    spectrum: FatSpectrum,
) -> float:
    """Compute CRB variance of PDFF via the delta method: grad^T F^{-1} grad."""
    cov = crb_matrix(theta, te_sec, sigma, spectrum)
    grad = pdff_gradient(theta)
    return float(grad @ cov @ grad)


def crb_summary(
    theta: np.ndarray,
    te_sec: np.ndarray,
    sigma: float,
    spectrum: FatSpectrum,
) -> dict[str, float]:
    """Return CRB standard deviations for PDFF, R2s, psi, rho_w, rho_f, phi."""
    cov = crb_matrix(theta, te_sec, sigma, spectrum)
    grad = pdff_gradient(theta)
    pdff_var = float(grad @ cov @ grad)
    return {
        "crb_std_pdff": float(np.sqrt(max(pdff_var, 0.0))),
        "crb_std_rho_w": float(np.sqrt(max(cov[0, 0], 0.0))),
        "crb_std_rho_f": float(np.sqrt(max(cov[1, 1], 0.0))),
        "crb_std_phi": float(np.sqrt(max(cov[2, 2], 0.0))),
        "crb_std_r2s": float(np.sqrt(max(cov[3, 3], 0.0))),
        "crb_std_psi": float(np.sqrt(max(cov[4, 4], 0.0))),
    }
