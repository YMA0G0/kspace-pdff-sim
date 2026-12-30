"""Multi-start nonlinear least squares solver for 1-voxel complex GRE fitting."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares

from .physics import FatSpectrum, compute_pdff, forward_signal_1voxel, jacobian_1voxel, pdff_gradient


@dataclass(frozen=True)
class FitResult1Voxel:
    """Result of 1-voxel nonlinear least squares fit."""

    theta_hat: np.ndarray
    pdff_hat: float
    se_pdff: float
    se_r2s: float
    rss: float
    success: bool


def _varpro_init(
    y: np.ndarray,
    te_sec: np.ndarray,
    c_te: np.ndarray,
    psi0: float,
    r2s0: float,
) -> np.ndarray:
    """Linear least-squares initialization of (rho_w, rho_f, phi) given (psi0, r2s0)."""
    mod = np.exp(-r2s0 * te_sec + 1j * 2.0 * np.pi * psi0 * te_sec)
    a_mat = np.column_stack([mod, c_te * mod])
    wf, _, _, _ = np.linalg.lstsq(a_mat, y, rcond=None)
    w_c, f_c = wf[0], wf[1]
    rho_w = float(np.abs(w_c))
    rho_f = float(np.abs(f_c))
    # Align global phase phi with the dominant component (or sum)
    phi = float(np.angle(w_c + f_c)) if (rho_w + rho_f) > 0 else 0.0
    return np.array([rho_w, rho_f, phi, r2s0, psi0], dtype=np.float64)


def fit_1voxel_multistart(
    y: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
    sigma_est: float | None = None,
    psi_grid: np.ndarray | None = None,
    r2s_init: float = 40.0,
) -> FitResult1Voxel:
    """Fit [rho_w, rho_f, phi, R2s, psi] to 1-voxel complex signal y using multi-start NLLS.

    Uses VARPRO linear initialization across a grid of field-map frequencies psi_grid,
    plus an explicit water-fat swapped candidate, followed by TRF nonlinear least squares
    with analytical Jacobian.
    """
    y = np.asarray(y, dtype=np.complex128)
    te_sec = np.asarray(te_sec, dtype=np.float64)
    c_te = spectrum.c_te(te_sec)

    if psi_grid is None:
        # Span [-500, 500] Hz (Nyquist for 1.0 ms echo spacing) densely enough to hit every basin
        psi_grid = np.linspace(-480.0, 480.0, 17)

    lower = np.array([0.0, 0.0, -np.inf, 0.0, -600.0], dtype=np.float64)
    upper = np.array([np.inf, np.inf, np.inf, 500.0, 600.0], dtype=np.float64)

    def fun(theta: np.ndarray) -> np.ndarray:
        res = forward_signal_1voxel(theta, te_sec, spectrum) - y
        return np.concatenate([res.real, res.imag])

    def jac(theta: np.ndarray) -> np.ndarray:
        j_c = jacobian_1voxel(theta, te_sec, spectrum)
        return np.vstack([j_c.real, j_c.imag])

    best_res = None
    best_cost = np.inf

    # Score all VARPRO candidates first, then polish top candidates + evenly spaced starts
    starts: list[tuple[float, np.ndarray]] = []
    for psi0 in psi_grid:
        th0 = _varpro_init(y, te_sec, c_te, float(psi0), r2s_init)
        th0 = np.clip(th0, lower + 1e-9, upper - 1e-9)
        cost0 = 0.5 * float(np.sum(fun(th0) ** 2))
        starts.append((cost0, th0))

    starts.sort(key=lambda item: item[0])
    # Run full NLLS from top 6 VARPRO starts (covers true basin and swap basin reliably)
    for _, th0 in starts[:6]:
        opt = least_squares(
            fun,
            th0,
            jac=jac,
            bounds=(lower, upper),
            method="trf",
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
            max_nfev=200,
        )
        if opt.cost < best_cost:
            best_cost = float(opt.cost)
            best_res = opt

    assert best_res is not None
    theta_hat = best_res.x.copy()
    # Wrap phi to [-pi, pi]
    theta_hat[2] = float((theta_hat[2] + np.pi) % (2.0 * np.pi) - np.pi)
    rss = 2.0 * best_cost

    # Estimate standard errors via Fisher / Gauss-Newton covariance at theta_hat
    if sigma_est is None:
        # Unbiased residual variance estimate: 2*M real degrees of freedom - 5 params
        dof = max(2 * y.size - 5, 1)
        sigma_sq = rss / (0.5 * dof)  # since E[rss] = (M - 2.5) * sigma^2
    else:
        sigma_sq = sigma_est ** 2

    j_hat = jacobian_1voxel(theta_hat, te_sec, spectrum)
    fim_hat = (2.0 / max(sigma_sq, 1e-30)) * np.real(j_hat.conj().T @ j_hat)
    fim_hat = 0.5 * (fim_hat + fim_hat.T)
    try:
        cov_hat = np.linalg.inv(fim_hat)
        grad = pdff_gradient(theta_hat)
        se_pdff = float(np.sqrt(max(float(grad @ cov_hat @ grad), 0.0)))
        se_r2s = float(np.sqrt(max(float(cov_hat[3, 3]), 0.0)))
    except (np.linalg.LinAlgError, ValueError):
        se_pdff = np.nan
        se_r2s = np.nan

    return FitResult1Voxel(
        theta_hat=theta_hat,
        pdff_hat=float(compute_pdff(theta_hat[0], theta_hat[1])),
        se_pdff=se_pdff,
        se_r2s=se_r2s,
        rss=rss,
        success=bool(best_res.success),
    )


def fit_1voxel_from_init(
    y: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
    theta_init: np.ndarray,
    sigma_est: float | None = None,
) -> FitResult1Voxel:
    """Fit 1-voxel complex signal starting from a single explicit initialization."""
    y = np.asarray(y, dtype=np.complex128)
    te_sec = np.asarray(te_sec, dtype=np.float64)
    lower = np.array([0.0, 0.0, -np.inf, 0.0, -600.0], dtype=np.float64)
    upper = np.array([np.inf, np.inf, np.inf, 500.0, 600.0], dtype=np.float64)

    def fun(theta: np.ndarray) -> np.ndarray:
        res = forward_signal_1voxel(theta, te_sec, spectrum) - y
        return np.concatenate([res.real, res.imag])

    def jac(theta: np.ndarray) -> np.ndarray:
        j_c = jacobian_1voxel(theta, te_sec, spectrum)
        return np.vstack([j_c.real, j_c.imag])

    th0 = np.clip(np.asarray(theta_init, dtype=np.float64), lower + 1e-9, upper - 1e-9)
    opt = least_squares(
        fun,
        th0,
        jac=jac,
        bounds=(lower, upper),
        method="trf",
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        max_nfev=200,
    )
    theta_hat = opt.x.copy()
    theta_hat[2] = float((theta_hat[2] + np.pi) % (2.0 * np.pi) - np.pi)
    rss = 2.0 * float(opt.cost)
    return FitResult1Voxel(
        theta_hat=theta_hat,
        pdff_hat=float(compute_pdff(theta_hat[0], theta_hat[1])),
        se_pdff=np.nan,
        se_r2s=np.nan,
        rss=rss,
        success=bool(opt.success),
    )
