"""2D solvers for Stage 2:
(a) Voxelwise complex image fit
(b) Direct k-space fit
(c1) Magnitude image fit (plain NLLS)
(c2) Magnitude image fit (Rician MLE)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import i0e, i1e

from .operators import fft2_ortho, ifft2_ortho
from .physics import FatSpectrum, compute_pdff


@dataclass(frozen=True)
class FitResult2D:
    """2D parameter map fit result."""

    rho_w: np.ndarray
    rho_f: np.ndarray
    phi: np.ndarray
    r2s: np.ndarray
    psi: np.ndarray
    pdff: np.ndarray


def varpro_init_2d(
    img_noisy: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
    mask: np.ndarray | None = None,
    psi_grid: np.ndarray | None = None,
    r2s_grid: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-voxel VARPRO initialization of shape (Ny, Nx, 5) for [rho_w, rho_f, phi, R2s, psi]."""
    m_echoes, ny, nx = img_noisy.shape
    if mask is None:
        mask = np.ones((ny, nx), dtype=bool)
    if psi_grid is None:
        psi_grid = np.linspace(-480.0, 480.0, 49)
    if r2s_grid is None:
        r2s_grid = np.array([25.0, 55.0, 100.0], dtype=np.float64)

    c_te = spectrum.c_te(te_sec)
    y_flat = img_noisy[:, mask]  # (M, N_fg)
    n_fg = y_flat.shape[1]

    best_cost = np.full(n_fg, np.inf, dtype=np.float64)
    best_theta = np.zeros((n_fg, 5), dtype=np.float64)

    for r2s0 in r2s_grid:
        for psi0 in psi_grid:
            mod = np.exp(-r2s0 * te_sec + 1j * 2.0 * np.pi * psi0 * te_sec)
            a_mat = np.column_stack([mod, c_te * mod])  # (M, 2)
            pinv_a = np.linalg.pinv(a_mat)  # (2, M)
            wf = pinv_a @ y_flat  # (2, N_fg)
            rho_w0 = np.abs(wf[0])
            rho_f0 = np.abs(wf[1])
            phi0 = np.angle(wf[0] + wf[1])

            e = np.exp(1j * phi0[None, :] - r2s0 * te_sec[:, None] + 1j * 2.0 * np.pi * psi0 * te_sec[:, None])
            s_pred = (rho_w0[None, :] + rho_f0[None, :] * c_te[:, None]) * e
            cost = 0.5 * np.sum(np.abs(s_pred - y_flat) ** 2, axis=0)

            better = cost < best_cost
            if np.any(better):
                best_cost[better] = cost[better]
                best_theta[better, 0] = rho_w0[better]
                best_theta[better, 1] = rho_f0[better]
                best_theta[better, 2] = phi0[better]
                best_theta[better, 3] = float(r2s0)
                best_theta[better, 4] = float(psi0)

    theta_map = np.zeros((ny, nx, 5), dtype=np.float64)
    theta_map[mask] = best_theta
    return theta_map


def _unpack_theta_map(theta_map: np.ndarray) -> FitResult2D:
    rho_w = theta_map[..., 0].copy()
    rho_f = theta_map[..., 1].copy()
    phi = ((theta_map[..., 2] + np.pi) % (2.0 * np.pi)) - np.pi
    r2s = theta_map[..., 3].copy()
    psi = theta_map[..., 4].copy()
    pdff = compute_pdff(rho_w, rho_f)
    return FitResult2D(rho_w=rho_w, rho_f=rho_f, phi=phi, r2s=r2s, psi=psi, pdff=pdff)


def _complex_fg_loss_and_grad(
    x_fg: np.ndarray,
    y_fg: np.ndarray,
    te_sec: np.ndarray,
    c_te: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Loss 0.5 * ||s(theta) - y||^2 and analytical gradient for N_fg independent voxels.

    Internal optimizer scaling: R2s in ms^-1 (1e-3 * s^-1) and psi in kHz (1e-3 * Hz)
    so all 5 parameters are O(1) and well-conditioned for L-BFGS-B.
    """
    th = x_fg.reshape(-1, 5)
    rho_w = th[:, 0][None, :]
    rho_f = th[:, 1][None, :]
    phi = th[:, 2][None, :]
    r2s = (th[:, 3] * 1e3)[None, :]
    psi = (th[:, 4] * 1e3)[None, :]
    te = te_sec[:, None]
    c = c_te[:, None]

    e = np.exp(1j * phi - r2s * te + 1j * 2.0 * np.pi * psi * te)
    s = (rho_w + rho_f * c) * e
    res = s - y_fg
    loss = 0.5 * float(np.sum(res.real ** 2 + res.imag ** 2))

    res_conj = res.conj()
    g = np.empty_like(th)
    g[:, 0] = np.sum(np.real(res_conj * e), axis=0)
    g[:, 1] = np.sum(np.real(res_conj * (c * e)), axis=0)
    g[:, 2] = np.sum(np.real(res_conj * (1j * s)), axis=0)
    g[:, 3] = np.sum(np.real(res_conj * (-te * 1e3 * s)), axis=0)
    g[:, 4] = np.sum(np.real(res_conj * (1j * 2.0 * np.pi * te * 1e3 * s)), axis=0)
    return loss, g.ravel()


def fit_2d_image_complex(
    img_noisy: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
    theta0_map: np.ndarray,
    mask: np.ndarray | None = None,
) -> FitResult2D:
    """(a) Voxelwise complex image fit using L-BFGS-B from theta0_map."""
    _, ny, nx = img_noisy.shape
    if mask is None:
        mask = np.ones((ny, nx), dtype=bool)
    c_te = spectrum.c_te(te_sec)
    y_fg = img_noisy[:, mask]
    x0_fg = theta0_map[mask].copy()
    x0_fg[:, 3] *= 1e-3
    x0_fg[:, 4] *= 1e-3

    bounds = [(0.0, None), (0.0, None), (None, None), (0.0, 0.5), (-0.6, 0.6)]
    out_fg = np.empty_like(x0_fg)

    for idx in range(x0_fg.shape[0]):
        y_v = y_fg[:, idx : idx + 1]
        opt = minimize(
            lambda x: _complex_fg_loss_and_grad(x, y_v, te_sec, c_te),
            x0_fg[idx],
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 0.0, "gtol": 1e-11, "maxiter": 500},
        )
        out_fg[idx] = opt.x

    out_fg[:, 3] *= 1e3
    out_fg[:, 4] *= 1e3
    theta_map = np.zeros((ny, nx, 5), dtype=np.float64)
    theta_map[mask] = out_fg
    return _unpack_theta_map(theta_map)


def fit_2d_kspace_direct(
    kspace_noisy: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
    theta0_map: np.ndarray,
    mask: np.ndarray | None = None,
) -> FitResult2D:
    """(b) Direct k-space fit using L-BFGS-B with unitary FFT forward & adjoint."""
    m_echoes, ny, nx = kspace_noisy.shape
    if mask is None:
        mask = np.ones((ny, nx), dtype=bool)
    c_te = spectrum.c_te(te_sec)
    x0_fg = theta0_map[mask].copy()
    x0_fg[:, 3] *= 1e-3
    x0_fg[:, 4] *= 1e-3
    n_fg = int(np.sum(mask))

    bounds = [(0.0, None), (0.0, None), (None, None), (0.0, 0.5), (-0.6, 0.6)] * n_fg
    te = te_sec[:, None]
    c = c_te[:, None]

    def loss_and_grad(x_fg: np.ndarray) -> tuple[float, np.ndarray]:
        th = x_fg.reshape(n_fg, 5)
        rho_w = th[:, 0][None, :]
        rho_f = th[:, 1][None, :]
        phi = th[:, 2][None, :]
        r2s = (th[:, 3] * 1e3)[None, :]
        psi = (th[:, 4] * 1e3)[None, :]

        e = np.exp(1j * phi - r2s * te + 1j * 2.0 * np.pi * psi * te)
        s_fg = (rho_w + rho_f * c) * e

        s_img = np.zeros((m_echoes, ny, nx), dtype=np.complex128)
        s_img[:, mask] = s_fg

        k_pred = fft2_ortho(s_img)
        k_res = k_pred - kspace_noisy
        loss = 0.5 * float(np.sum(k_res.real ** 2 + k_res.imag ** 2))

        # Adjoint of unitary fft2 is ifft2_ortho
        img_res = ifft2_ortho(k_res)
        res_conj = img_res[:, mask].conj()

        g = np.empty_like(th)
        g[:, 0] = np.sum(np.real(res_conj * e), axis=0)
        g[:, 1] = np.sum(np.real(res_conj * (c * e)), axis=0)
        g[:, 2] = np.sum(np.real(res_conj * (1j * s_fg)), axis=0)
        g[:, 3] = np.sum(np.real(res_conj * (-te * 1e3 * s_fg)), axis=0)
        g[:, 4] = np.sum(np.real(res_conj * (1j * 2.0 * np.pi * te * 1e3 * s_fg)), axis=0)
        return loss, g.ravel()

    opt = minimize(
        loss_and_grad,
        x0_fg.ravel(),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 0.0, "gtol": 1e-11, "maxiter": 1000, "maxcor": 30},
    )

    out_fg = opt.x.reshape(n_fg, 5).copy()
    out_fg[:, 3] *= 1e3
    out_fg[:, 4] *= 1e3
    theta_map = np.zeros((ny, nx, 5), dtype=np.float64)
    theta_map[mask] = out_fg
    return _unpack_theta_map(theta_map)


def _mag_nu_and_grad(
    rho_w: float,
    rho_f: float,
    r2s: float,
    te_sec: np.ndarray,
    c_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Magnitude signal nu = |rho_w + rho_f * c| * exp(-R2s * TE) and derivatives wrt (rho_w, rho_f, R2s)."""
    a_c = rho_w + rho_f * c_te
    a_abs = np.sqrt(a_c.real ** 2 + a_c.imag ** 2 + 1e-24)
    decay = np.exp(-r2s * te_sec)
    nu = a_abs * decay
    d_rw = ((rho_w + rho_f * c_te.real) / a_abs) * decay
    d_rf = (np.real(a_c.conj() * c_te) / a_abs) * decay
    d_r2 = -te_sec * nu
    return nu, d_rw, d_rf, d_r2


def fit_2d_magnitude(
    img_noisy: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
    sigma: float,
    mode: str = "nlls",
    mask: np.ndarray | None = None,
) -> FitResult2D:
    """(c) Fit on magnitude images |I_noisy| using either 'nlls' (plain LS) or 'rician' (Rician MLE)."""
    if mode not in ("nlls", "rician"):
        raise ValueError(f"Unknown magnitude mode: {mode}")
    _, ny, nx = img_noisy.shape
    if mask is None:
        mask = np.ones((ny, nx), dtype=bool)

    mag_fg = np.abs(img_noisy[:, mask])
    c_te = spectrum.c_te(te_sec)
    sigma_r2 = (sigma ** 2) / 2.0  # Re/Im variance is sigma^2 / 2
    n_fg = mag_fg.shape[1]

    bounds = [(0.0, None), (0.0, None), (0.0, 500.0)]
    pdff_starts = [0.05, 0.25, 0.50, 0.75, 0.95]

    out_fg = np.zeros((n_fg, 3), dtype=np.float64)

    for idx in range(n_fg):
        m_obs = mag_fg[:, idx]
        m0_est = max(float(m_obs[0]) * np.exp(40.0 * te_sec[0]), 1e-3)

        def obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            rw, rf, r2 = float(x[0]), float(x[1]), float(x[2])
            nu, d_rw, d_rf, d_r2 = _mag_nu_and_grad(rw, rf, r2, te_sec, c_te)
            if mode == "nlls":
                res = nu - m_obs
                loss = 0.5 * float(np.sum(res ** 2))
                w = res
            else:
                z = np.clip((m_obs * nu) / sigma_r2, 0.0, 1e6)
                loss = float(np.sum(((m_obs - nu) ** 2) / (2.0 * sigma_r2) - np.log(np.maximum(i0e(z), 1e-300))))
                ratio = i1e(z) / np.maximum(i0e(z), 1e-300)
                w = (nu - m_obs * ratio) / sigma_r2
            grad = np.array(
                [np.sum(w * d_rw), np.sum(w * d_rf), np.sum(w * d_r2)],
                dtype=np.float64,
            )
            return loss, grad

        best_opt = None
        best_fun = np.inf
        for p0 in pdff_starts:
            x0 = np.array([m0_est * (1.0 - p0), m0_est * p0, 50.0], dtype=np.float64)
            opt = minimize(
                obj,
                x0,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 300},
            )
            if opt.fun < best_fun:
                best_fun = float(opt.fun)
                best_opt = opt
        assert best_opt is not None
        out_fg[idx] = best_opt.x

    theta_map = np.zeros((ny, nx, 5), dtype=np.float64)
    theta_map[mask, 0] = out_fg[:, 0]
    theta_map[mask, 1] = out_fg[:, 1]
    theta_map[mask, 3] = out_fg[:, 2]
    return _unpack_theta_map(theta_map)
