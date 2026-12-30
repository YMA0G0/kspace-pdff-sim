"""Stage 4 solvers: ROI-wise constant (rho_w, rho_f, R2*) + smooth low-order basis for (phi, psi).

Supports both image-space fitting and readout-aware direct k-space fitting,
with K>1 multi-start over psi and wide [-600, 600] Hz bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from .operators import ifft2_ortho
from .physics import FatSpectrum
from .readout import dft1d_matrix_ortho, readout_time_matrix
from .solvers_2d import FitResult2D, _unpack_theta_map, varpro_init_2d


@dataclass(frozen=True)
class Stage4FitResult:
    """Fit result with optimizer convergence and cost diagnostics."""

    maps: FitResult2D
    x_hat: np.ndarray
    rss: float
    all_converged: bool
    n_starts_converged: int


def init_roi_basis_params(
    img_noisy: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
    roi_labels: np.ndarray,
    fg_mask: np.ndarray,
    basis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Initialize ROI (rho_w, rho_f, R2*) and smooth basis (phi, psi) from VARPRO."""
    theta_vox = varpro_init_2d(img_noisy, te_sec, spectrum, mask=fg_mask)
    roi_fg = roi_labels[fg_mask]
    roi_ids = np.unique(roi_fg)
    roi_ids = roi_ids[roi_ids > 0]
    n_roi = roi_ids.size
    fg_roi_idx = np.searchsorted(roi_ids, roi_fg)

    th_fg = theta_vox[fg_mask]
    roi_params = np.zeros((n_roi, 3), dtype=np.float64)
    for r_idx in range(n_roi):
        rmask = fg_roi_idx == r_idx
        roi_params[r_idx, 0] = float(np.median(th_fg[rmask, 0]))
        roi_params[r_idx, 1] = float(np.median(th_fg[rmask, 1]))
        roi_params[r_idx, 2] = float(np.median(th_fg[rmask, 3])) * 1e-3

    # Project unwrapped-like complex phase and psi onto orthonormal basis
    # Weight psi projection by signal amplitude; use unit-amplitude phasor for phi
    phi_c = basis.T @ th_fg[:, 2]
    psi_c = (basis.T @ th_fg[:, 4]) * 1e-3
    x0 = np.concatenate([roi_params.ravel(), phi_c, psi_c])
    return x0, roi_ids, fg_roi_idx


def _basis_bounds(n_roi: int, n_basis: int, fg_mask: np.ndarray, basis: np.ndarray) -> list[tuple[float | None, float | None]]:
    """Bounds: rho_w, rho_f >= 0; R2* in [0, 500] s^-1; mean(psi) in [-600, 600] Hz."""
    roi_b = [(0.0, None), (0.0, None), (0.0, 0.5)] * n_roi
    phi_b = [(None, None)] * n_basis
    # basis[:, 0] is constant = 1 / sqrt(N_fg), so c_psi[0] = sqrt(N_fg) * mean(psi_kHz)
    scale0 = float(np.sqrt(np.sum(fg_mask)))
    psi_b = [(-0.6 * scale0, 0.6 * scale0)] + [(-0.5 * scale0, 0.5 * scale0)] * (n_basis - 1)
    return roi_b + phi_b + psi_b


def _multistart_vectors(
    x0: np.ndarray,
    n_roi: int,
    n_basis: int,
    fg_mask: np.ndarray,
    psi_offsets_hz: tuple[float, ...] = (-434.0, -200.0, 0.0, 200.0, 434.0),
) -> list[np.ndarray]:
    """Generate K>1 multi-start vectors shifting the constant psi basis coefficient."""
    scale0 = float(np.sqrt(np.sum(fg_mask)))
    psi_idx0 = 3 * n_roi + n_basis
    starts = []
    for off_hz in psi_offsets_hz:
        xk = x0.copy()
        xk[psi_idx0] = np.clip(x0[psi_idx0] + (off_hz * 1e-3) * scale0, -0.59 * scale0, 0.59 * scale0)
        starts.append(xk)
    return starts


def _unpack_roi_basis(
    x: np.ndarray,
    n_roi: int,
    n_basis: int,
    fg_roi_idx: np.ndarray,
    fg_mask: np.ndarray,
    basis: np.ndarray,
) -> FitResult2D:
    ny, nx = fg_mask.shape
    roi_p = x[: 3 * n_roi].reshape(n_roi, 3)
    phi_c = x[3 * n_roi : 3 * n_roi + n_basis]
    psi_c = x[3 * n_roi + n_basis :]

    theta_map = np.zeros((ny, nx, 5), dtype=np.float64)
    fg_th = np.empty((fg_roi_idx.size, 5), dtype=np.float64)
    fg_th[:, 0] = roi_p[fg_roi_idx, 0]
    fg_th[:, 1] = roi_p[fg_roi_idx, 1]
    fg_th[:, 2] = basis @ phi_c
    fg_th[:, 3] = roi_p[fg_roi_idx, 2] * 1e3
    fg_th[:, 4] = (basis @ psi_c) * 1e3
    theta_map[fg_mask] = fg_th
    return _unpack_theta_map(theta_map)


def image_roi_basis_loss_and_grad(
    x: np.ndarray,
    y_fg: np.ndarray,
    te_sec: np.ndarray,
    c_te: np.ndarray,
    n_roi: int,
    n_basis: int,
    fg_roi_idx: np.ndarray,
    basis: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Objective 0.5 * ||s(x) - y_fg||^2 and analytical gradient."""
    roi_p = x[: 3 * n_roi].reshape(n_roi, 3)
    phi_c = x[3 * n_roi : 3 * n_roi + n_basis]
    psi_c = x[3 * n_roi + n_basis :]

    rw = roi_p[fg_roi_idx, 0][None, :]
    rf = roi_p[fg_roi_idx, 1][None, :]
    r2 = (roi_p[fg_roi_idx, 2] * 1e3)[None, :]
    phi = (basis @ phi_c)[None, :]
    psi = ((basis @ psi_c) * 1e3)[None, :]
    te = te_sec[:, None]
    c = c_te[:, None]

    e = np.exp(1j * phi - r2 * te + 1j * 2.0 * np.pi * psi * te)
    s_fg = (rw + rf * c) * e
    res = s_fg - y_fg
    loss = 0.5 * float(np.sum(res.real ** 2 + res.imag ** 2))

    res_conj = res.conj()
    g_rw_v = np.sum(np.real(res_conj * e), axis=0)
    g_rf_v = np.sum(np.real(res_conj * (c * e)), axis=0)
    g_r2_v = np.sum(np.real(res_conj * (-te * 1e3 * s_fg)), axis=0)

    g_roi = np.zeros((n_roi, 3), dtype=np.float64)
    np.add.at(g_roi[:, 0], fg_roi_idx, g_rw_v)
    np.add.at(g_roi[:, 1], fg_roi_idx, g_rf_v)
    np.add.at(g_roi[:, 2], fg_roi_idx, g_r2_v)

    g_phi_v = np.sum(np.real(res_conj * (1j * s_fg)), axis=0)
    g_psi_v = np.sum(np.real(res_conj * (1j * 2.0 * np.pi * te * 1e3 * s_fg)), axis=0)

    g_phi_c = basis.T @ g_phi_v
    g_psi_c = basis.T @ g_psi_v
    return loss, np.concatenate([g_roi.ravel(), g_phi_c, g_psi_c])


def kspace_readout_roi_basis_loss_and_grad(
    x: np.ndarray,
    kspace_noisy: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
    t_read_sec: float,
    n_roi: int,
    n_basis: int,
    fg_roi_idx: np.ndarray,
    fg_mask: np.ndarray,
    basis: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Readout-aware k-space objective 0.5 * ||A(s(x)) - k_noisy||^2 and analytical gradient."""
    m_echoes, ny, nx = kspace_noisy.shape
    roi_p = x[: 3 * n_roi].reshape(n_roi, 3)
    phi_c = x[3 * n_roi : 3 * n_roi + n_basis]
    psi_c = x[3 * n_roi + n_basis :]

    rw = roi_p[fg_roi_idx, 0]
    rf = roi_p[fg_roi_idx, 1]
    r2 = roi_p[fg_roi_idx, 2] * 1e3
    phi = basis @ phi_c
    psi = (basis @ psi_c) * 1e3

    t_mat = readout_time_matrix(te_sec, nx, t_read_sec)  # (M, Nx_k)
    w_x = dft1d_matrix_ortho(nx)  # (Nx_k, Nx)
    fg_y, fg_x = np.where(fg_mask)  # length N_fg
    n_fg = fg_y.size

    # Precompute sparse scatter matrix P_y (Ny, N_fg) and W_x restricted to fg_x (Nx_k, N_fg)
    p_y_csr = csr_matrix((np.ones(n_fg, dtype=np.float64), (fg_y, np.arange(n_fg))), shape=(ny, n_fg))
    w_fg = w_x[:, fg_x]  # (Nx_k, N_fg)

    # Vectorize across all (M, Nx_k)
    c_mat = spectrum.c_te(t_mat.ravel()).reshape(m_echoes, nx)  # (M, Nx_k)
    t3 = t_mat[:, :, None]  # (M, Nx_k, 1)
    c3 = c_mat[:, :, None]  # (M, Nx_k, 1)

    e_phi = np.exp(1j * phi)[None, None, :]  # (1, 1, N_fg)
    e_tr = np.exp((-r2[None, None, :] + 1j * 2.0 * np.pi * psi[None, None, :]) * t3)  # (M, Nx_k, N_fg)
    e3 = e_phi * e_tr
    s_fg = (rw[None, None, :] + rf[None, None, :] * c3) * e3  # (M, Nx_k, N_fg)

    # Forward: sx[m, y, kx] = sum_{i: fg_y[i]==y} s_fg[m, kx, i] * w_fg[kx, i]
    weighted = (s_fg * w_fg[None, :, :]).reshape(m_echoes * nx, n_fg)  # (M*Nx_k, N_fg)
    sx = (p_y_csr @ weighted.T).T.reshape(m_echoes, nx, ny).transpose(0, 2, 1)  # (M, Ny, Nx_k)
    k_res = np.fft.fft(sx, axis=1, norm="ortho") - kspace_noisy  # (M, Ny, Nx_k)
    loss = 0.5 * float(np.sum(k_res.real ** 2 + k_res.imag ** 2))

    # Adjoint
    u = np.fft.ifft(k_res, axis=1, norm="ortho")  # (M, Ny, Nx_k)
    u_fg = u[:, fg_y, :].transpose(0, 2, 1)  # (M, Nx_k, N_fg)
    res_conj = (u_fg * w_fg.conj()[None, :, :]).conj()  # (M, Nx_k, N_fg)

    g_rw_v = np.sum(np.real(res_conj * e3), axis=(0, 1))
    g_rf_v = np.sum(np.real(res_conj * (c3 * e3)), axis=(0, 1))
    g_r2_v = np.sum(np.real(res_conj * (-t3 * 1e3 * s_fg)), axis=(0, 1))
    g_phi_v = np.sum(np.real(res_conj * (1j * s_fg)), axis=(0, 1))
    g_psi_v = np.sum(np.real(res_conj * (1j * 2.0 * np.pi * t3 * 1e3 * s_fg)), axis=(0, 1))

    g_roi = np.zeros((n_roi, 3), dtype=np.float64)
    np.add.at(g_roi[:, 0], fg_roi_idx, g_rw_v)
    np.add.at(g_roi[:, 1], fg_roi_idx, g_rf_v)
    np.add.at(g_roi[:, 2], fg_roi_idx, g_r2_v)

    g_phi_c = basis.T @ g_phi_v
    g_psi_c = basis.T @ g_psi_v
    return loss, np.concatenate([g_roi.ravel(), g_phi_c, g_psi_c])


def fit_roi_basis_image(
    img_data: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
    roi_labels: np.ndarray,
    fg_mask: np.ndarray,
    basis: np.ndarray,
    x0: np.ndarray,
    roi_ids: np.ndarray,
    fg_roi_idx: np.ndarray,
    multistart: bool = True,
    ftol: float = 0.0,
    gtol: float = 1e-10,
    maxiter: int = 600,
) -> Stage4FitResult:
    """Multi-start image-space ROI + smooth-basis fit."""
    n_roi = roi_ids.size
    n_basis = basis.shape[1]
    y_fg = img_data[:, fg_mask]
    c_te = spectrum.c_te(te_sec)
    bounds = _basis_bounds(n_roi, n_basis, fg_mask, basis)
    starts = _multistart_vectors(x0, n_roi, n_basis, fg_mask) if multistart else [x0.copy()]

    best_opt = None
    best_fun = np.inf
    n_conv = 0
    for x_init in starts:
        opt = minimize(
            lambda x: image_roi_basis_loss_and_grad(x, y_fg, te_sec, c_te, n_roi, n_basis, fg_roi_idx, basis),
            x_init,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": ftol, "gtol": gtol, "maxiter": maxiter, "maxcor": 25},
        )
        if opt.success:
            n_conv += 1
        if opt.fun < best_fun:
            best_fun = float(opt.fun)
            best_opt = opt

    assert best_opt is not None
    maps = _unpack_roi_basis(best_opt.x, n_roi, n_basis, fg_roi_idx, fg_mask, basis)
    return Stage4FitResult(
        maps=maps,
        x_hat=best_opt.x.copy(),
        rss=2.0 * best_fun,
        all_converged=(n_conv == len(starts)),
        n_starts_converged=n_conv,
    )


def fit_roi_basis_kspace_readout(
    kspace_noisy: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
    roi_labels: np.ndarray,
    fg_mask: np.ndarray,
    basis: np.ndarray,
    t_read_sec: float,
    x0: np.ndarray,
    roi_ids: np.ndarray,
    fg_roi_idx: np.ndarray,
    multistart: bool = True,
    ftol: float = 0.0,
    gtol: float = 1e-10,
    maxiter: int = 600,
    psi_offsets_hz: tuple[float, ...] = (-434.0, -200.0, 0.0, 200.0, 434.0),
) -> Stage4FitResult:
    """Multi-start readout-aware direct k-space ROI + smooth-basis fit."""
    n_roi = roi_ids.size
    n_basis = basis.shape[1]
    bounds = _basis_bounds(n_roi, n_basis, fg_mask, basis)
    starts = _multistart_vectors(x0, n_roi, n_basis, fg_mask, psi_offsets_hz=psi_offsets_hz) if multistart else [x0.copy()]

    best_opt = None
    best_fun = np.inf
    n_conv = 0
    for x_init in starts:
        opt = minimize(
            lambda x: kspace_readout_roi_basis_loss_and_grad(
                x, kspace_noisy, te_sec, spectrum, t_read_sec, n_roi, n_basis, fg_roi_idx, fg_mask, basis
            ),
            x_init,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": ftol, "gtol": gtol, "maxiter": maxiter, "maxcor": 25},
        )
        if opt.success:
            n_conv += 1
        if opt.fun < best_fun:
            best_fun = float(opt.fun)
            best_opt = opt

    assert best_opt is not None
    maps = _unpack_roi_basis(best_opt.x, n_roi, n_basis, fg_roi_idx, fg_mask, basis)
    return Stage4FitResult(
        maps=maps,
        x_hat=best_opt.x.copy(),
        rss=2.0 * best_fun,
        all_converged=(n_conv == len(starts)),
        n_starts_converged=n_conv,
    )
