"""8-coil sensitivity simulation, coil combination, RSS magnitude, and noncentral-chi CRB."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ive

from .physics import FatSpectrum, jacobian_1voxel, pdff_gradient


def make_coil_sensitivities(ny: int, nx: int, n_coils: int = 8) -> np.ndarray:
    """Generate smooth complex 2D coil sensitivities of shape (C, Ny, Nx) with sum_c |S_c|^2 = 1."""
    yy, xx = np.mgrid[0:ny, 0:nx]
    yn = (yy - (ny - 1) / 2.0) / max(ny / 2.0, 1.0)
    xn = (xx - (nx - 1) / 2.0) / max(nx / 2.0, 1.0)

    sens = np.empty((n_coils, ny, nx), dtype=np.complex128)
    r_coil = 1.25
    for c in range(n_coils):
        ang = 2.0 * np.pi * c / n_coils
        yc, xc = r_coil * np.sin(ang), r_coil * np.cos(ang)
        dist_sq = (yn - yc) ** 2 + (xn - xc) ** 2 + 0.35 ** 2
        phase = 0.6 * (xn * np.cos(ang) + yn * np.sin(ang))
        sens[c] = (1.0 / dist_sq) * np.exp(1j * phase)

    norm = np.sqrt(np.sum(np.abs(sens) ** 2, axis=0, keepdims=True))
    return sens / np.maximum(norm, 1e-12)


def optimal_coil_combine(img_coils: np.ndarray, sens: np.ndarray) -> np.ndarray:
    """Optimal Roemer/SENSE coil combination: sum_c conj(S_c) * img_c.

    Input shape: (C, M, Ny, Nx), sens shape: (C, Ny, Nx).
    Output shape: (M, Ny, Nx).
    """
    return np.sum(sens.conj()[:, None, :, :] * img_coils, axis=0)


def rss_magnitude(img_coils: np.ndarray) -> np.ndarray:
    """Root-sum-of-squares magnitude across coils: sqrt(sum_c |img_c|^2).

    Input shape: (C, M, Ny, Nx) -> Output shape: (M, Ny, Nx).
    """
    return np.sqrt(np.sum(img_coils.real ** 2 + img_coils.imag ** 2, axis=0))


def denoise_magnitude_gaussian(
    mag: np.ndarray,
    fg_mask: np.ndarray,
    sigma_px: float = 0.8,
) -> np.ndarray:
    """Normalized 2D Gaussian spatial smoothing within fg_mask (avoids air-zero edge drop)."""
    mask_f = fg_mask.astype(np.float64)
    w_smooth = gaussian_filter(mask_f, sigma=sigma_px, mode="constant", cval=0.0)
    out = np.zeros_like(mag)
    for m in range(mag.shape[0]):
        num = gaussian_filter(mag[m] * mask_f, sigma=sigma_px, mode="constant", cval=0.0)
        out[m] = np.where(fg_mask & (w_smooth > 1e-8), num / np.maximum(w_smooth, 1e-8), 0.0)
    return out


def nc_chi_nll_and_dnu(
    m_obs: np.ndarray,
    nu: np.ndarray,
    sigma: float,
    n_coils: int,
) -> tuple[float, np.ndarray]:
    """Noncentral-chi negative log-likelihood and d(NLL)/d(nu) for RSS magnitude of C coils.

    Under i.i.d. CN(0, sigma^2) per coil, each real/imag component has variance sigma_r^2 = sigma^2/2,
    and M ~ nc_chi_{2C}(nu, sigma_r).
    """
    sigma_r2 = (sigma ** 2) / 2.0
    nu_safe = np.maximum(nu, 1e-12)
    z = np.clip((m_obs * nu_safe) / sigma_r2, 0.0, 1e6)
    order = n_coils - 1

    i_ord = np.maximum(ive(order, z), 1e-300)
    i_ord_p1 = ive(order + 1, z)

    # NLL = sum [ (M - nu)^2 / (2 sigma_r^2) + (C - 1) log(nu) - log(ive(C-1, z)) ]
    nll = float(
        np.sum(
            ((m_obs - nu_safe) ** 2) / (2.0 * sigma_r2)
            + order * np.log(nu_safe)
            - np.log(i_ord)
        )
    )
    # Using d/dz log I_v(z) = v/z + I_{v+1}(z)/I_v(z):
    # d(NLL)/d(nu) = (nu - M)/sigma_r^2 + (C-1)/nu - (M/sigma_r^2) * ((C-1)/z + I_C(z)/I_{C-1}(z))
    # Note (C-1)/nu - (M/sigma_r^2)*(C-1)/z = 0! So it simplifies cleanly to:
    # d(NLL)/d(nu) = (nu - M * I_C(z) / I_{C-1}(z)) / sigma_r^2
    ratio = i_ord_p1 / i_ord
    d_nu = (nu_safe - m_obs * ratio) / sigma_r2
    return nll, d_nu


def crb_pdff_rss_1voxel(
    theta: np.ndarray,
    te_sec: np.ndarray,
    sigma: float,
    spectrum: FatSpectrum,
    n_coils: int = 8,
) -> float:
    """Compute CRB std of PDFF for RSS magnitude (3-param model: rho_w, rho_f, R2*) via 1D quadrature."""
    rho_w, rho_f, _, r2s, _ = [float(x) for x in theta]
    c_te = spectrum.c_te(te_sec)
    a_c = rho_w + rho_f * c_te
    a_abs = np.abs(a_c)
    decay = np.exp(-r2s * te_sec)
    nu_vec = a_abs * decay

    # Derivatives of nu_m wrt [rho_w, rho_f, R2s]
    d_nu = np.column_stack([
        ((rho_w + rho_f * c_te.real) / np.maximum(a_abs, 1e-12)) * decay,
        (np.real(a_c.conj() * c_te) / np.maximum(a_abs, 1e-12)) * decay,
        -te_sec * nu_vec,
    ])  # (M, 3)

    sigma_r = sigma / np.sqrt(2.0)
    sigma_r2 = sigma_r ** 2
    order = n_coils - 1

    # Fisher info per echo: I_nu(m) = E[(d log p(M|nu_m) / d nu_m)^2]
    fim = np.zeros((3, 3), dtype=np.float64)
    for m_idx, nu_m in enumerate(nu_vec):
        m_min = max(1e-6, nu_m - 8.0 * sigma_r)
        m_max = max(nu_m + 10.0 * sigma_r, 8.0 * np.sqrt(n_coils) * sigma_r)
        grid = np.linspace(m_min, m_max, 1500)
        dm = grid[1] - grid[0]
        z = np.clip((grid * nu_m) / sigma_r2, 0.0, 1e6)
        i_ord = np.maximum(ive(order, z), 1e-300)
        i_ord_p1 = ive(order + 1, z)
        # Exact nc-chi PDF using exponentially scaled ive:
        # p(m) = (m^C / (sigma_r^2 * nu^(C-1))) * exp(-(m - nu)^2 / (2*sigma_r^2)) * ive(C-1, z)
        log_p = (
            n_coils * np.log(grid)
            - np.log(sigma_r2)
            - order * np.log(max(nu_m, 1e-12))
            - ((grid - nu_m) ** 2) / (2.0 * sigma_r2)
            + np.log(i_ord)
        )
        pdf = np.exp(log_p - np.max(log_p))
        pdf /= np.sum(pdf) * dm
        score = (grid * (i_ord_p1 / i_ord) - nu_m) / sigma_r2
        i_nu_m = float(np.sum((score ** 2) * pdf) * dm)
        fim += i_nu_m * np.outer(d_nu[m_idx], d_nu[m_idx])

    cov = np.linalg.inv(0.5 * (fim + fim.T))
    grad = pdff_gradient(theta)[:3]
    return float(np.sqrt(max(float(grad @ cov @ grad), 0.0)))
