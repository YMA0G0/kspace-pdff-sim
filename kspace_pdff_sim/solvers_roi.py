"""Stage 3 ROI-wise solvers:
- PDFF (rho_w, rho_f) and R2* are constant per ROI.
- phi and psi are spatially varying (voxelwise) across foreground voxels.
Both image-based and k-space methods share the exact same parameterization,
initialization, bounds, and L-BFGS-B optimizer.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .operators import fft2_ortho, ifft2_ortho
from .physics import FatSpectrum
from .solvers_2d import FitResult2D, _unpack_theta_map, varpro_init_2d


def init_roi_params(
    img_noisy: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
    roi_labels: np.ndarray,
    fg_mask: np.ndarray,
    psi_grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Initialize [rho_w_r, rho_f_r, r2s_r*1e-3] per ROI and [phi_i, psi_i*1e-3] per voxel.

    Returns:
        x0: 1D parameter vector of length 3*R + 2*N_fg.
        roi_ids: Sorted unique positive ROI IDs, shape (R,).
        fg_roi_idx: Integer ROI index in [0, R-1] for each foreground voxel, shape (N_fg,).
    """
    if psi_grid is None:
        psi_grid = np.linspace(-480.0, 480.0, 49)

    theta_vox = varpro_init_2d(img_noisy, te_sec, spectrum, mask=fg_mask, psi_grid=psi_grid)
    roi_fg = roi_labels[fg_mask]
    roi_ids = np.unique(roi_fg)
    roi_ids = roi_ids[roi_ids > 0]
    n_roi = roi_ids.size
    fg_roi_idx = np.searchsorted(roi_ids, roi_fg)

    th_fg = theta_vox[fg_mask]  # (N_fg, 5)
    roi_params = np.zeros((n_roi, 3), dtype=np.float64)
    for r_idx in range(n_roi):
        rmask = fg_roi_idx == r_idx
        roi_params[r_idx, 0] = float(np.median(th_fg[rmask, 0]))
        roi_params[r_idx, 1] = float(np.median(th_fg[rmask, 1]))
        roi_params[r_idx, 2] = float(np.median(th_fg[rmask, 3])) * 1e-3

    # Re-align per-voxel (phi, psi) given the ROI-median (rho_w, rho_f, r2s)
    y_fg = img_noisy[:, fg_mask]  # (M, N_fg)
    c_te = spectrum.c_te(te_sec)
    rw_v = roi_params[fg_roi_idx, 0]
    rf_v = roi_params[fg_roi_idx, 1]
    r2_v = roi_params[fg_roi_idx, 2] * 1e3

    # Base complex envelope per voxel without phi/psi: (rho_w + rho_f*c) * exp(-R2s*TE)
    base = (rw_v[None, :] + rf_v[None, :] * c_te[:, None]) * np.exp(-r2_v[None, :] * te_sec[:, None])
    best_cost = np.full(y_fg.shape[1], np.inf, dtype=np.float64)
    best_phi = np.zeros(y_fg.shape[1], dtype=np.float64)
    best_psi = np.zeros(y_fg.shape[1], dtype=np.float64)

    for psi0 in psi_grid:
        pred_no_phi = base * np.exp(1j * 2.0 * np.pi * psi0 * te_sec[:, None])
        inner = np.sum(pred_no_phi.conj() * y_fg, axis=0)
        phi0 = np.angle(inner)
        pred = pred_no_phi * np.exp(1j * phi0[None, :])
        cost = np.sum(np.abs(pred - y_fg) ** 2, axis=0)
        better = cost < best_cost
        if np.any(better):
            best_cost[better] = cost[better]
            best_phi[better] = phi0[better]
            best_psi[better] = float(psi0) * 1e-3

    vox_params = np.column_stack([best_phi, best_psi])
    x0 = np.concatenate([roi_params.ravel(), vox_params.ravel()])
    return x0, roi_ids, fg_roi_idx


def _unpack_roi_to_map(
    x: np.ndarray,
    n_roi: int,
    fg_roi_idx: np.ndarray,
    fg_mask: np.ndarray,
) -> FitResult2D:
    ny, nx = fg_mask.shape
    roi_p = x[: 3 * n_roi].reshape(n_roi, 3)
    vox_p = x[3 * n_roi :].reshape(-1, 2)

    theta_map = np.zeros((ny, nx, 5), dtype=np.float64)
    fg_th = np.empty((vox_p.shape[0], 5), dtype=np.float64)
    fg_th[:, 0] = roi_p[fg_roi_idx, 0]
    fg_th[:, 1] = roi_p[fg_roi_idx, 1]
    fg_th[:, 2] = vox_p[:, 0]
    fg_th[:, 3] = roi_p[fg_roi_idx, 2] * 1e3
    fg_th[:, 4] = vox_p[:, 1] * 1e3
    theta_map[fg_mask] = fg_th
    return _unpack_theta_map(theta_map)


def _roi_bounds(n_roi: int, n_fg: int) -> list[tuple[float | None, float | None]]:
    roi_b = [(0.0, None), (0.0, None), (0.0, 0.5)] * n_roi
    vox_b = [(None, None), (-0.6, 0.6)] * n_fg
    return roi_b + vox_b


def fit_roi_image_complex(
    img_noisy: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
    roi_labels: np.ndarray,
    fg_mask: np.ndarray,
    x0: np.ndarray,
    roi_ids: np.ndarray,
    fg_roi_idx: np.ndarray,
) -> FitResult2D:
    """Image-based ROI fit with constant (rho_w, rho_f, R2*) per ROI and voxelwise (phi, psi)."""
    n_roi = roi_ids.size
    n_fg = fg_roi_idx.size
    y_fg = img_noisy[:, fg_mask]
    c_te = spectrum.c_te(te_sec)[:, None]
    te = te_sec[:, None]
    bounds = _roi_bounds(n_roi, n_fg)

    def loss_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        roi_p = x[: 3 * n_roi].reshape(n_roi, 3)
        vox_p = x[3 * n_roi :].reshape(n_fg, 2)

        rw = roi_p[fg_roi_idx, 0][None, :]
        rf = roi_p[fg_roi_idx, 1][None, :]
        r2 = (roi_p[fg_roi_idx, 2] * 1e3)[None, :]
        phi = vox_p[:, 0][None, :]
        psi = (vox_p[:, 1] * 1e3)[None, :]

        e = np.exp(1j * phi - r2 * te + 1j * 2.0 * np.pi * psi * te)
        s_fg = (rw + rf * c_te) * e
        res = s_fg - y_fg
        loss = 0.5 * float(np.sum(res.real ** 2 + res.imag ** 2))

        res_conj = res.conj()
        g_rw_vox = np.sum(np.real(res_conj * e), axis=0)
        g_rf_vox = np.sum(np.real(res_conj * (c_te * e)), axis=0)
        g_r2_vox = np.sum(np.real(res_conj * (-te * 1e3 * s_fg)), axis=0)

        g_roi = np.zeros((n_roi, 3), dtype=np.float64)
        np.add.at(g_roi[:, 0], fg_roi_idx, g_rw_vox)
        np.add.at(g_roi[:, 1], fg_roi_idx, g_rf_vox)
        np.add.at(g_roi[:, 2], fg_roi_idx, g_r2_vox)

        g_vox = np.empty((n_fg, 2), dtype=np.float64)
        g_vox[:, 0] = np.sum(np.real(res_conj * (1j * s_fg)), axis=0)
        g_vox[:, 1] = np.sum(np.real(res_conj * (1j * 2.0 * np.pi * te * 1e3 * s_fg)), axis=0)

        return loss, np.concatenate([g_roi.ravel(), g_vox.ravel()])

    opt = minimize(
        loss_and_grad,
        x0.copy(),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 0.0, "gtol": 1e-11, "maxiter": 1500, "maxcor": 30},
    )
    return _unpack_roi_to_map(opt.x, n_roi, fg_roi_idx, fg_mask)


def fit_roi_kspace_direct(
    kspace_noisy: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
    roi_labels: np.ndarray,
    fg_mask: np.ndarray,
    x0: np.ndarray,
    roi_ids: np.ndarray,
    fg_roi_idx: np.ndarray,
) -> FitResult2D:
    """Direct k-space ROI fit with constant (rho_w, rho_f, R2*) per ROI and voxelwise (phi, psi)."""
    m_echoes, ny, nx = kspace_noisy.shape
    n_roi = roi_ids.size
    n_fg = fg_roi_idx.size
    c_te = spectrum.c_te(te_sec)[:, None]
    te = te_sec[:, None]
    bounds = _roi_bounds(n_roi, n_fg)

    def loss_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        roi_p = x[: 3 * n_roi].reshape(n_roi, 3)
        vox_p = x[3 * n_roi :].reshape(n_fg, 2)

        rw = roi_p[fg_roi_idx, 0][None, :]
        rf = roi_p[fg_roi_idx, 1][None, :]
        r2 = (roi_p[fg_roi_idx, 2] * 1e3)[None, :]
        phi = vox_p[:, 0][None, :]
        psi = (vox_p[:, 1] * 1e3)[None, :]

        e = np.exp(1j * phi - r2 * te + 1j * 2.0 * np.pi * psi * te)
        s_fg = (rw + rf * c_te) * e

        s_img = np.zeros((m_echoes, ny, nx), dtype=np.complex128)
        s_img[:, fg_mask] = s_fg

        k_res = fft2_ortho(s_img) - kspace_noisy
        loss = 0.5 * float(np.sum(k_res.real ** 2 + k_res.imag ** 2))

        img_res = ifft2_ortho(k_res)
        res_conj = img_res[:, fg_mask].conj()

        g_rw_vox = np.sum(np.real(res_conj * e), axis=0)
        g_rf_vox = np.sum(np.real(res_conj * (c_te * e)), axis=0)
        g_r2_vox = np.sum(np.real(res_conj * (-te * 1e3 * s_fg)), axis=0)

        g_roi = np.zeros((n_roi, 3), dtype=np.float64)
        np.add.at(g_roi[:, 0], fg_roi_idx, g_rw_vox)
        np.add.at(g_roi[:, 1], fg_roi_idx, g_rf_vox)
        np.add.at(g_roi[:, 2], fg_roi_idx, g_r2_vox)

        g_vox = np.empty((n_fg, 2), dtype=np.float64)
        g_vox[:, 0] = np.sum(np.real(res_conj * (1j * s_fg)), axis=0)
        g_vox[:, 1] = np.sum(np.real(res_conj * (1j * 2.0 * np.pi * te * 1e3 * s_fg)), axis=0)

        return loss, np.concatenate([g_roi.ravel(), g_vox.ravel()])

    opt = minimize(
        loss_and_grad,
        x0.copy(),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 0.0, "gtol": 1e-11, "maxiter": 1500, "maxcor": 30},
    )
    return _unpack_roi_to_map(opt.x, n_roi, fg_roi_idx, fg_mask)
