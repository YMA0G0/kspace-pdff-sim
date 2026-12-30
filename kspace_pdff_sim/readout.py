"""Readout signal evolution forward/adjoint operators and regularized image recon."""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from .operators import ifft2_ortho
from .physics import FatSpectrum


def readout_time_matrix(te_sec: np.ndarray, nx: int, t_read_sec: float) -> np.ndarray:
    """Return acquisition time t[m, kx] = TE[m] + dt[kx] of shape (M, Nx)."""
    fx = np.fft.fftfreq(nx, d=1.0)  # [-0.5, 0.5)
    dt_kx = t_read_sec * fx
    return te_sec[:, None] + dt_kx[None, :]


def dft1d_matrix_ortho(nx: int) -> np.ndarray:
    """Return unitary 1D DFT matrix W of shape (Nx, Nx): W[kx, x] = exp(-i*2*pi*kx*x/Nx)/sqrt(Nx)."""
    k = np.arange(nx, dtype=np.float64)[:, None]
    x = np.arange(nx, dtype=np.float64)[None, :]
    return np.exp(-1j * 2.0 * np.pi * k * x / nx) / np.sqrt(nx)


def forward_kspace_readout(
    rho_w: np.ndarray,
    rho_f: np.ndarray,
    phi: np.ndarray,
    r2s: np.ndarray,
    psi: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
    t_read_sec: float,
) -> np.ndarray:
    """Simulate 2D k-space of shape (M, Ny, Nx) including signal evolution during readout."""
    m_echoes = te_sec.size
    ny, nx = rho_w.shape
    t_mat = readout_time_matrix(te_sec, nx, t_read_sec)  # (M, Nx_k)
    w_x = dft1d_matrix_ortho(nx)  # (Nx_k, Nx)

    k_out = np.empty((m_echoes, ny, nx), dtype=np.complex128)
    for m in range(m_echoes):
        t_kx = t_mat[m]  # (Nx_k,)
        c_kx = spectrum.c_te(t_kx)  # (Nx_k,)
        # s_all: (Nx_k, Ny, Nx)
        t3 = t_kx[:, None, None]
        c3 = c_kx[:, None, None]
        e3 = np.exp(1j * phi[None, :, :] - r2s[None, :, :] * t3 + 1j * 2.0 * np.pi * psi[None, :, :] * t3)
        s3 = (rho_w[None, :, :] + rho_f[None, :, :] * c3) * e3
        # Project each kx slice onto its 1D x-DFT row, then 1D y-FFT
        sx = np.einsum("kx,kyx->yk", w_x, s3)  # (Ny, Nx_k)
        k_out[m] = np.fft.fft(sx, axis=0, norm="ortho")
    return k_out


def recon_readout_corrected(
    k_noisy: np.ndarray,
    te_sec: np.ndarray,
    psi_est: np.ndarray,
    r2s_est: np.ndarray,
    t_read_sec: float,
    reg_lambda: float = 1e-3,
) -> np.ndarray:
    """Regularized CG image reconstruction correcting B0 off-resonance and R2* decay during readout.

    Solves per-echo: min_I ||A_m(I) - K_m||_2^2 + reg_lambda * ||grad(I)||_2^2
    where A_m incorporates exp((-r2s_est + i*2*pi*psi_est) * dt_kx) during readout.
    """
    m_echoes, ny, nx = k_noisy.shape
    if t_read_sec == 0.0:
        return ifft2_ortho(k_noisy)

    dt_kx = t_read_sec * np.fft.fftfreq(nx, d=1.0)  # (Nx_k,)
    w_x = dft1d_matrix_ortho(nx)  # (Nx_k, Nx)
    z_map = -r2s_est + 1j * 2.0 * np.pi * psi_est  # (Ny, Nx)
    # Modulation tensor mod[kx, y, x] = exp(z_map[y, x] * dt_kx[kx])
    mod = np.exp(dt_kx[:, None, None] * z_map[None, :, :])  # (Nx_k, Ny, Nx)
    mod_conj = mod.conj()

    n_pix = ny * nx

    def fwd_a(img_flat: np.ndarray) -> np.ndarray:
        img = img_flat.reshape(ny, nx)
        # sx[y, kx] = sum_x W_x[kx, x] * mod[kx, y, x] * img[y, x]
        sx = np.einsum("kx,kyx,yx->yk", w_x, mod, img)
        return np.fft.fft(sx, axis=0, norm="ortho").ravel()

    def adj_a(k_flat: np.ndarray) -> np.ndarray:
        k_2d = k_flat.reshape(ny, nx)
        u = np.fft.ifft(k_2d, axis=0, norm="ortho")  # (Ny, Nx_k)
        # img[y, x] = sum_kx conj(W_x[kx, x]) * conj(mod[kx, y, x]) * u[y, kx]
        img = np.einsum("kx,kyx,yk->yx", w_x.conj(), mod_conj, u)
        return img.ravel()

    def normal_op(img_flat: np.ndarray) -> np.ndarray:
        img = img_flat.reshape(ny, nx)
        ah_a = adj_a(fwd_a(img_flat)).reshape(ny, nx)
        # Finite-difference Laplacian regularization
        lap = np.zeros_like(img)
        lap[1:, :] += img[1:, :] - img[:-1, :]
        lap[:-1, :] += img[:-1, :] - img[1:, :]
        lap[:, 1:] += img[:, 1:] - img[:, :-1]
        lap[:, :-1] += img[:, :-1] - img[:, 1:]
        return (ah_a + reg_lambda * lap).ravel()

    lin_op = LinearOperator((n_pix, n_pix), matvec=normal_op, dtype=np.complex128)
    img_init = ifft2_ortho(k_noisy)
    img_corr = np.empty_like(img_init)

    for m in range(m_echoes):
        rhs = adj_a(k_noisy[m].ravel())
        x_sol, _ = cg(lin_op, rhs, x0=img_init[m].ravel(), rtol=1e-6, maxiter=40)
        img_corr[m] = x_sol.reshape(ny, nx)
    return img_corr
