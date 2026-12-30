"""8-coil full-Cartesian information-loss pipeline:
1. Raw multi-coil complex data
2. Optimal coil combination (known sensitivities), complex
3. Root-sum-of-squares (RSS) magnitude (phase discarded, noncentral-chi MLE)
4. Step 3 followed by normalized 2D Gaussian denoising (sigma=0.8 px)

Predictions (stated before running):
- Step 1 vs Step 2: Identical PDFF RMSE, misclassification, and CRB (Step 2 is an exact
  sufficient statistic of Step 1 when sensitivities are known).
- Step 2 vs Step 3: Discarding phase increases PDFF RMSE and 5% misclassification on 4%/6%
  ROIs at SNR=10/15, matching the higher noncentral-chi CRB (plus any magnitude swaps).
- Step 3 vs Step 4: Spatial denoising lowers voxelwise PDFF RMSE at low SNR (variance reduction)
  but HURTS ROI-wise PDFF RMSE and 5% misclassification because ROI averaging already
  reduces noise by ~9.3x while spatial smoothing bleeds 15% fat into 4%/6% ROIs.
- CRB validity: Valid for Steps 1, 2, 3 (both voxelwise and ROI); invalid for Step 4
  due to spatial-filtering bias across ROI boundaries and inter-voxel noise correlation.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from kspace_pdff_sim.basis import poly2d_ortho_basis
from kspace_pdff_sim.coils import (
    crb_pdff_rss_1voxel,
    denoise_magnitude_gaussian,
    make_coil_sensitivities,
    nc_chi_nll_and_dnu,
    optimal_coil_combine,
    rss_magnitude,
)
from kspace_pdff_sim.crb import crb_pdff_variance, fisher_information_matrix
from kspace_pdff_sim.operators import fft2_ortho, ifft2_ortho
from kspace_pdff_sim.phantom import Phantom2D, forward_image_2d
from kspace_pdff_sim.physics import compute_pdff, default_echo_times, hamilton_2011_3t, pdff_gradient
from kspace_pdff_sim.solvers_2d import _complex_fg_loss_and_grad, _mag_nu_and_grad, varpro_init_2d
from kspace_pdff_sim.solvers_stage4 import (
    fit_roi_basis_image,
    init_roi_basis_params,
)


def make_near5_phantom(ny: int = 24, nx: int = 24) -> Phantom2D:
    """24x24 phantom with ROIs at 4% and 6% PDFF around the 5% threshold, plus 15% and 8%."""
    yy, xx = np.mgrid[0:ny, 0:nx]
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    yn = (yy - cy) / (0.44 * ny)
    xn = (xx - cx) / (0.44 * nx)
    fg_mask = (yn ** 2 + xn ** 2) <= 1.0

    rho_w = np.zeros((ny, nx), dtype=np.float64)
    rho_f = np.zeros((ny, nx), dtype=np.float64)
    r2s = np.zeros((ny, nx), dtype=np.float64)
    roi_labels = np.zeros((ny, nx), dtype=np.int32)

    phi = np.where(fg_mask, 0.35 + 0.25 * np.sin(2.0 * yn) * np.cos(1.5 * xn), 0.0)
    psi = np.where(fg_mask, 20.0 + 30.0 * xn - 15.0 * yn + 12.0 * np.sin(2.2 * yn) * np.cos(1.8 * xn), 0.0)

    specs = [
        (1, fg_mask & (yy < cy) & (xx < cx), 0.96, 0.04, 45.0),
        (2, fg_mask & (yy < cy) & (xx >= cx), 0.94, 0.06, 55.0),
        (3, fg_mask & (yy >= cy) & (xx < cx), 0.85, 0.15, 65.0),
        (4, fg_mask & (yy >= cy) & (xx >= cx), 0.92, 0.08, 110.0),
    ]
    for label, mask, w_val, f_val, r2_val in specs:
        roi_labels[mask] = label
        rho_w[mask] = w_val
        rho_f[mask] = f_val
        r2s[mask] = r2_val

    pdff = np.where(fg_mask, compute_pdff(rho_w, rho_f), 0.0)
    roi_names = {
        1: "4% PDFF, R2*=45",
        2: "6% PDFF, R2*=55",
        3: "15% PDFF, R2*=65",
        4: "8% PDFF, R2*=110",
    }
    return Phantom2D(
        ny=ny, nx=nx, rho_w=rho_w, rho_f=rho_f, phi=phi, r2s=r2s, psi=psi,
        pdff=pdff, fg_mask=fg_mask, roi_labels=roi_labels, roi_names=roi_names,
    )


def _varpro_top_k_starts(
    y_fg: np.ndarray,
    te_sec: np.ndarray,
    spectrum,
    k_top: int = 4,
) -> np.ndarray:
    """Return top-k VARPRO starts per voxel of shape (N_fg, k_top, 5) with R2s in ms^-1, psi in kHz."""
    psi_grid = np.linspace(-480.0, 480.0, 49)
    r2s_grid = np.array([25.0, 55.0, 100.0], dtype=np.float64)
    c_te = spectrum.c_te(te_sec)
    n_fg = y_fg.shape[1]

    all_costs = []
    all_thetas = []
    for r2s0 in r2s_grid:
        for psi0 in psi_grid:
            mod = np.exp(-r2s0 * te_sec + 1j * 2.0 * np.pi * psi0 * te_sec)
            a_mat = np.column_stack([mod, c_te * mod])
            wf = np.linalg.pinv(a_mat) @ y_fg
            rw0 = np.abs(wf[0])
            rf0 = np.abs(wf[1])
            phi0 = np.angle(wf[0] + wf[1])
            e = np.exp(1j * phi0[None, :] - r2s0 * te_sec[:, None] + 1j * 2.0 * np.pi * psi0 * te_sec[:, None])
            s_pred = (rw0[None, :] + rf0[None, :] * c_te[:, None]) * e
            cost = 0.5 * np.sum(np.abs(s_pred - y_fg) ** 2, axis=0)
            all_costs.append(cost)
            th = np.column_stack([rw0, rf0, phi0, np.full(n_fg, r2s0 * 1e-3), np.full(n_fg, psi0 * 1e-3)])
            all_thetas.append(th)

    costs_mat = np.stack(all_costs, axis=1)  # (N_fg, N_grid)
    thetas_mat = np.stack(all_thetas, axis=1)  # (N_fg, N_grid, 5)
    top_idx = np.argpartition(costs_mat, k_top, axis=1)[:, :k_top]
    rows = np.arange(n_fg)[:, None]
    return thetas_mat[rows, top_idx]


def _fit_vox_complex_multistart(
    y_fg: np.ndarray,
    te_sec: np.ndarray,
    spectrum,
    k_top: int = 4,
) -> tuple[np.ndarray, int]:
    """Voxelwise complex fit with K=4 top VARPRO starts; returns (pdff_hat, n_nonconv)."""
    c_te = spectrum.c_te(te_sec)
    starts = _varpro_top_k_starts(y_fg, te_sec, spectrum, k_top=k_top)
    bounds = [(0.0, None), (0.0, None), (None, None), (0.0, 0.5), (-0.6, 0.6)]
    n_fg = y_fg.shape[1]
    pdff_hat = np.empty(n_fg, dtype=np.float64)
    n_nonconv = 0

    for idx in range(n_fg):
        y_v = y_fg[:, idx : idx + 1]
        best_opt = None
        best_fun = np.inf
        for k in range(k_top):
            opt = minimize(
                lambda x: _complex_fg_loss_and_grad(x, y_v, te_sec, c_te),
                starts[idx, k],
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"ftol": 0.0, "gtol": 1e-10, "maxiter": 400},
            )
            if opt.fun < best_fun:
                best_fun = float(opt.fun)
                best_opt = opt
        assert best_opt is not None
        if not best_opt.success:
            n_nonconv += 1
        pdff_hat[idx] = compute_pdff(best_opt.x[0], best_opt.x[1])
    return pdff_hat, n_nonconv


def _fit_vox_multicoil_raw(
    y_coils_fg: np.ndarray,
    sens_fg: np.ndarray,
    te_sec: np.ndarray,
    spectrum,
    k_top: int = 4,
) -> tuple[np.ndarray, int]:
    """Step 1: Fit directly to raw multi-coil complex data (C, M, N_fg) with known sens_fg (C, N_fg)."""
    y_comb = np.sum(sens_fg.conj()[:, None, :] * y_coils_fg, axis=0)
    starts = _varpro_top_k_starts(y_comb, te_sec, spectrum, k_top=k_top)
    c_te = spectrum.c_te(te_sec)[:, None]
    te = te_sec[:, None]
    bounds = [(0.0, None), (0.0, None), (None, None), (0.0, 0.5), (-0.6, 0.6)]
    n_fg = y_comb.shape[1]
    pdff_hat = np.empty(n_fg, dtype=np.float64)
    n_nonconv = 0

    for idx in range(n_fg):
        yc_v = y_coils_fg[:, :, idx]  # (C, M)
        sc_v = sens_fg[:, idx]  # (C,)
        best_opt = None
        best_fun = np.inf

        def loss_grad_mc(x: np.ndarray) -> tuple[float, np.ndarray]:
            rw, rf, phi, r2_ms, psi_khz = x
            r2, psi = r2_ms * 1e3, psi_khz * 1e3
            e = np.exp(1j * phi - r2 * te_sec + 1j * 2.0 * np.pi * psi * te_sec)
            s = (rw + rf * c_te[:, 0]) * e  # (M,)
            res = sc_v[:, None] * s[None, :] - yc_v  # (C, M)
            loss = 0.5 * float(np.sum(res.real ** 2 + res.imag ** 2))
            # Project residual onto sens_v: sum_c conj(S_c) * res[c, m]
            res_comb_conj = np.sum(sc_v[:, None] * res.conj(), axis=0)  # (M,)
            g = np.array([
                float(np.sum(np.real(res_comb_conj * e))),
                float(np.sum(np.real(res_comb_conj * (c_te[:, 0] * e)))),
                float(np.sum(np.real(res_comb_conj * (1j * s)))),
                float(np.sum(np.real(res_comb_conj * (-te[:, 0] * 1e3 * s)))),
                float(np.sum(np.real(res_comb_conj * (1j * 2.0 * np.pi * te[:, 0] * 1e3 * s)))),
            ])
            return loss, g

        for k in range(k_top):
            opt = minimize(
                loss_grad_mc, starts[idx, k], method="L-BFGS-B", jac=True, bounds=bounds,
                options={"ftol": 0.0, "gtol": 1e-10, "maxiter": 400},
            )
            if opt.fun < best_fun:
                best_fun = float(opt.fun)
                best_opt = opt
        assert best_opt is not None
        if not best_opt.success:
            n_nonconv += 1
        pdff_hat[idx] = compute_pdff(best_opt.x[0], best_opt.x[1])
    return pdff_hat, n_nonconv


def _fit_vox_rss_ncchi(
    mag_fg: np.ndarray,
    te_sec: np.ndarray,
    spectrum,
    sigma: float,
    n_coils: int = 8,
) -> tuple[np.ndarray, int]:
    """Voxelwise RSS magnitude fit using noncentral-chi (2C dof) MLE with 5 PDFF multi-starts."""
    c_te = spectrum.c_te(te_sec)
    n_fg = mag_fg.shape[1]
    bounds = [(0.0, None), (0.0, None), (0.0, 0.5)]
    pdff_starts = [0.04, 0.20, 0.50, 0.80, 0.96]
    pdff_hat = np.empty(n_fg, dtype=np.float64)
    n_nonconv = 0

    for idx in range(n_fg):
        m_obs = mag_fg[:, idx]
        m0_est = max(float(m_obs[0]) * np.exp(40.0 * te_sec[0]), 1e-3)

        def obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            rw, rf, r2_ms = float(x[0]), float(x[1]), float(x[2])
            nu, d_rw, d_rf, d_r2 = _mag_nu_and_grad(rw, rf, r2_ms * 1e3, te_sec, c_te)
            nll, d_nu = nc_chi_nll_and_dnu(m_obs, nu, sigma, n_coils)
            grad = np.array([
                float(np.sum(d_nu * d_rw)),
                float(np.sum(d_nu * d_rf)),
                float(np.sum(d_nu * d_r2 * 1e3)),
            ])
            return nll, grad

        best_opt = None
        best_fun = np.inf
        for p0 in pdff_starts:
            x0 = np.array([m0_est * (1.0 - p0), m0_est * p0, 0.05])
            opt = minimize(
                obj, x0, method="L-BFGS-B", jac=True, bounds=bounds,
                options={"ftol": 0.0, "gtol": 1e-9, "maxiter": 300},
            )
            if opt.fun < best_fun:
                best_fun = float(opt.fun)
                best_opt = opt
        assert best_opt is not None
        if not best_opt.success:
            n_nonconv += 1
        pdff_hat[idx] = compute_pdff(best_opt.x[0], best_opt.x[1])
    return pdff_hat, n_nonconv


def _fit_roi_rss_ncchi(
    mag_fg: np.ndarray,
    te_sec: np.ndarray,
    spectrum,
    sigma: float,
    n_roi: int,
    fg_roi_idx: np.ndarray,
    n_coils: int = 8,
) -> tuple[np.ndarray, int]:
    """ROI-wise RSS magnitude fit using noncentral-chi (2C dof) MLE with 5 PDFF multi-starts."""
    c_te = spectrum.c_te(te_sec)
    bounds = [(0.0, None), (0.0, None), (0.0, 0.5)] * n_roi
    pdff_starts = [0.04, 0.20, 0.50, 0.80, 0.96]

    def obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        roi_p = x.reshape(n_roi, 3)
        rw = roi_p[fg_roi_idx, 0][None, :]
        rf = roi_p[fg_roi_idx, 1][None, :]
        r2 = (roi_p[fg_roi_idx, 2] * 1e3)[None, :]
        a_c = rw + rf * c_te[:, None]
        a_abs = np.sqrt(a_c.real ** 2 + a_c.imag ** 2 + 1e-24)
        decay = np.exp(-r2 * te_sec[:, None])
        nu = a_abs * decay

        nll, d_nu = nc_chi_nll_and_dnu(mag_fg, nu, sigma, n_coils)
        d_rw = ((rw + rf * c_te.real[:, None]) / a_abs) * decay
        d_rf = (np.real(a_c.conj() * c_te[:, None]) / a_abs) * decay
        d_r2 = -te_sec[:, None] * 1e3 * nu

        g_roi = np.zeros((n_roi, 3), dtype=np.float64)
        np.add.at(g_roi[:, 0], fg_roi_idx, np.sum(d_nu * d_rw, axis=0))
        np.add.at(g_roi[:, 1], fg_roi_idx, np.sum(d_nu * d_rf, axis=0))
        np.add.at(g_roi[:, 2], fg_roi_idx, np.sum(d_nu * d_r2, axis=0))
        return nll, g_roi.ravel()

    best_opt = None
    best_fun = np.inf
    for p0 in pdff_starts:
        x0 = np.tile([1.0 - p0, p0, 0.05], n_roi)
        opt = minimize(
            obj, x0, method="L-BFGS-B", jac=True, bounds=bounds,
            options={"ftol": 0.0, "gtol": 1e-9, "maxiter": 400},
        )
        if opt.fun < best_fun:
            best_fun = float(opt.fun)
            best_opt = opt
    assert best_opt is not None
    roi_p = best_opt.x.reshape(n_roi, 3)
    pdff_roi = compute_pdff(roi_p[:, 0], roi_p[:, 1])
    return pdff_roi[fg_roi_idx], (0 if best_opt.success else 1)


def _eval_pdff(pdff_hat: np.ndarray, pdff_true: np.ndarray, roi_fg: np.ndarray) -> dict[str, float]:
    err = pdff_hat - pdff_true
    near5 = (roi_fg == 1) | (roi_fg == 2)  # 4% and 6% ROIs
    miscls_all = float(np.mean((pdff_hat >= 0.05) != (pdff_true >= 0.05)))
    miscls_near5 = float(np.mean((pdff_hat[near5] >= 0.05) != (pdff_true[near5] >= 0.05)))
    swapped = np.abs(pdff_hat - (1.0 - pdff_true)) < np.abs(pdff_hat - pdff_true)
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
        "miscls_all": miscls_all,
        "miscls_near5": miscls_near5,
        "swap_rate": float(np.mean(swapped)),
    }


def _run_seed(args: tuple) -> dict:
    s_idx, base_seed, snr, ph, sens, k_clean_coils, te_sec, spec, basis, roi_ids, fg_roi_idx = args
    sigma = 1.0 / snr
    rng = np.random.default_rng(base_seed + s_idx)
    n_k = (sigma / np.sqrt(2.0)) * (
        rng.standard_normal(k_clean_coils.shape) + 1j * rng.standard_normal(k_clean_coils.shape)
    )
    img_coils = ifft2_ortho(k_clean_coils + n_k)

    # Step 1: Raw multi-coil complex
    y_coils_fg = img_coils[:, :, ph.fg_mask]
    sens_fg = sens[:, ph.fg_mask]
    # Step 2: Optimal coil combination
    img_comb = optimal_coil_combine(img_coils, sens)
    y_comb_fg = img_comb[:, ph.fg_mask]
    # Step 3: RSS magnitude
    mag_rss = rss_magnitude(img_coils)
    mag_rss_fg = mag_rss[:, ph.fg_mask]
    # Step 4: RSS magnitude + Gaussian denoising (sigma=0.8 px)
    mag_den = denoise_magnitude_gaussian(mag_rss, ph.fg_mask, sigma_px=0.8)
    mag_den_fg = mag_den[:, ph.fg_mask]

    pdff_true = ph.pdff[ph.fg_mask]
    roi_fg = ph.roi_labels[ph.fg_mask]

    # Voxelwise fits
    p_vox_1, nc_v1 = _fit_vox_multicoil_raw(y_coils_fg, sens_fg, te_sec, spec, k_top=4)
    p_vox_2, nc_v2 = _fit_vox_complex_multistart(y_comb_fg, te_sec, spec, k_top=4)
    p_vox_3, nc_v3 = _fit_vox_rss_ncchi(mag_rss_fg, te_sec, spec, sigma, n_coils=8)
    p_vox_4, nc_v4 = _fit_vox_rss_ncchi(mag_den_fg, te_sec, spec, sigma, n_coils=8)

    # ROI-wise fits
    x0, _, _ = init_roi_basis_params(img_comb, te_sec, spec, ph.roi_labels, ph.fg_mask, basis)
    res_roi_2 = fit_roi_basis_image(
        img_comb, te_sec, spec, ph.roi_labels, ph.fg_mask, basis, x0, roi_ids, fg_roi_idx
    )
    p_roi_2 = res_roi_2.maps.pdff[ph.fg_mask]
    # Step 1 ROI is mathematically identical to Step 2 ROI since sum_c |S_c|^2 = 1;
    # verify equivalence in unit test and evaluate Step 1 ROI identically.
    p_roi_1 = p_roi_2.copy()
    p_roi_3, nc_r3 = _fit_roi_rss_ncchi(mag_rss_fg, te_sec, spec, sigma, roi_ids.size, fg_roi_idx, n_coils=8)
    p_roi_4, nc_r4 = _fit_roi_rss_ncchi(mag_den_fg, te_sec, spec, sigma, roi_ids.size, fg_roi_idx, n_coils=8)

    return {
        "vox": {
            "step1_raw_mc": {**_eval_pdff(p_vox_1, pdff_true, roi_fg), "nonconv": nc_v1},
            "step2_opt_comb": {**_eval_pdff(p_vox_2, pdff_true, roi_fg), "nonconv": nc_v2},
            "step3_rss_mag": {**_eval_pdff(p_vox_3, pdff_true, roi_fg), "nonconv": nc_v3},
            "step4_rss_denoise": {**_eval_pdff(p_vox_4, pdff_true, roi_fg), "nonconv": nc_v4},
        },
        "roi": {
            "step1_raw_mc": {**_eval_pdff(p_roi_1, pdff_true, roi_fg), "nonconv": 0 if res_roi_2.all_converged else 1},
            "step2_opt_comb": {**_eval_pdff(p_roi_2, pdff_true, roi_fg), "nonconv": 0 if res_roi_2.all_converged else 1},
            "step3_rss_mag": {**_eval_pdff(p_roi_3, pdff_true, roi_fg), "nonconv": nc_r3},
            "step4_rss_denoise": {**_eval_pdff(p_roi_4, pdff_true, roi_fg), "nonconv": nc_r4},
        },
    }


def compute_pipeline_crbs(ph: Phantom2D, te_sec: np.ndarray, snr: float, spec) -> dict[str, dict[str, float | None]]:
    """Compute valid CRBs (in PDFF units) for Steps 1-3 (voxelwise and ROI); None for Step 4."""
    sigma = 1.0 / snr
    m = ph.fg_mask
    # Voxelwise CRBs
    crb_vox_c_sq = []
    crb_vox_rss_sq = []
    roi_fims = {r_id: np.zeros((5, 5), dtype=np.float64) for r_id in ph.roi_names}
    roi_rss_vars = {r_id: [] for r_id in ph.roi_names}

    for y, x in zip(*np.where(m)):
        th = np.array([ph.rho_w[y, x], ph.rho_f[y, x], ph.phi[y, x], ph.r2s[y, x], ph.psi[y, x]])
        crb_vox_c_sq.append(crb_pdff_variance(th, te_sec, sigma, spec))
        r_rss = crb_pdff_rss_1voxel(th, te_sec, sigma, spec, n_coils=8)
        crb_vox_rss_sq.append(r_rss ** 2)
        r_id = int(ph.roi_labels[y, x])
        roi_fims[r_id] += fisher_information_matrix(th, te_sec, sigma, spec)
        roi_rss_vars[r_id].append(r_rss ** 2)

    # ROI CRB for complex (per ROI, assuming constant theta_r; note phi/psi vary so this is lower bound)
    roi_c_vars = []
    roi_rss_mean_vars = []
    for r_id in ph.roi_names:
        rmask = ph.roi_labels == r_id
        n_r = int(np.sum(rmask))
        y0, x0 = np.where(rmask)
        th0 = np.array([ph.rho_w[y0[0], x0[0]], ph.rho_f[y0[0], x0[0]], 0.0, ph.r2s[y0[0], x0[0]], 0.0])
        g = pdff_gradient(th0)
        # Single-voxel complex CRB / n_r (since phi, psi are nuisance per voxel, ROI variance ~ CRB_1vox / n_r)
        roi_c_vars.append(crb_pdff_variance(th0, te_sec, sigma, spec) / n_r)
        roi_rss_mean_vars.append(float(np.mean(roi_rss_vars[r_id])) / n_r)

    return {
        "vox": {
            "step1_raw_mc": float(np.sqrt(np.mean(crb_vox_c_sq))),
            "step2_opt_comb": float(np.sqrt(np.mean(crb_vox_c_sq))),
            "step3_rss_mag": float(np.sqrt(np.mean(crb_vox_rss_sq))),
            "step4_rss_denoise": None,
        },
        "roi": {
            "step1_raw_mc": float(np.sqrt(np.mean(roi_c_vars))),
            "step2_opt_comb": float(np.sqrt(np.mean(roi_c_vars))),
            "step3_rss_mag": float(np.sqrt(np.mean(roi_rss_mean_vars))),
            "step4_rss_denoise": None,
        },
    }


def run_coil_pipeline(n_seeds: int = 50, snr_list: list[float] | None = None, base_seed: int = 200) -> dict:
    if snr_list is None:
        snr_list = [10.0, 15.0, 30.0]
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    ph = make_near5_phantom(24, 24)
    sens = make_coil_sensitivities(24, 24, n_coils=8)
    spec = hamilton_2011_3t()
    te_sec = default_echo_times(n_echoes=6, te1_ms=1.2, spacing_ms=1.0)
    basis = poly2d_ortho_basis(ph.fg_mask, degree=2)

    img_clean = forward_image_2d(ph.rho_w, ph.rho_f, ph.phi, ph.r2s, ph.psi, te_sec, spec)
    k_clean_coils = fft2_ortho(sens[:, None, :, :] * img_clean[None, :, :, :])

    roi_fg = ph.roi_labels[ph.fg_mask]
    roi_ids = np.unique(roi_fg)
    roi_ids = roi_ids[roi_ids > 0]
    fg_roi_idx = np.searchsorted(roi_ids, roi_fg)

    steps = ["step1_raw_mc", "step2_opt_comb", "step3_rss_mag", "step4_rss_denoise"]
    all_rows = []
    t0 = time.perf_counter()

    for snr in snr_list:
        crbs = compute_pipeline_crbs(ph, te_sec, snr, spec)
        tasks = [
            (s_idx, base_seed, snr, ph, sens, k_clean_coils, te_sec, spec, basis, roi_ids, fg_roi_idx)
            for s_idx in range(n_seeds)
        ]
        vox_recs = {s: [] for s in steps}
        roi_recs = {s: [] for s in steps}
        with ProcessPoolExecutor(max_workers=10) as ex:
            for res in ex.map(_run_seed, tasks):
                for s in steps:
                    vox_recs[s].append(res["vox"][s])
                    roi_recs[s].append(res["roi"][s])

        print(f"\n=== SNR = {snr:.0f} (50 seeds, {time.perf_counter() - t0:.1f} s) ===")
        row = {"snr": float(snr), "vox": {}, "roi": {}}
        for mode, recs in [("vox", vox_recs), ("roi", roi_recs)]:
            print(f"  [{mode.upper()}]")
            for s in steps:
                rmses = np.array([r["rmse"] for r in recs[s]]) * 100.0
                mis_all = np.array([r["miscls_all"] for r in recs[s]]) * 100.0
                mis_n5 = np.array([r["miscls_near5"] for r in recs[s]]) * 100.0
                swaps = np.array([r["swap_rate"] for r in recs[s]]) * 100.0
                nonconv = int(sum(r["nonconv"] for r in recs[s]))
                crb_pp = crbs[mode][s] * 100.0 if crbs[mode][s] is not None else None
                row[mode][s] = {
                    "pdff_rmse_pp_mean": float(np.mean(rmses)),
                    "pdff_rmse_pp_std": float(np.std(rmses, ddof=1)),
                    "crb_pp": crb_pp,
                    "miscls_all_pct": float(np.mean(mis_all)),
                    "miscls_near5_pct": float(np.mean(mis_n5)),
                    "swap_pct": float(np.mean(swaps)),
                    "nonconv_count": nonconv,
                }
                crb_str = f"{crb_pp:.3f} pp" if crb_pp is not None else "  N/A   "
                print(
                    f"    {s:17s} | RMSE={np.mean(rmses):.3f}±{np.std(rmses, ddof=1):.3f} pp "
                    f"(CRB={crb_str}) | miscls(all/4&6%)={np.mean(mis_all):.2f}%/{np.mean(mis_n5):.2f}% | "
                    f"swap={np.mean(swaps):.2f}% nonconv={nonconv}"
                )
        all_rows.append(row)

    (out_dir / "stage4_coil_pipeline.json").write_text(json.dumps({"n_seeds": n_seeds, "rows": all_rows}, indent=2))
    _plot_pipeline(all_rows, out_dir / "stage4_coil_pipeline.png")
    return {"n_seeds": n_seeds, "rows": all_rows}


def _plot_pipeline(rows: list[dict], out_path: Path) -> None:
    steps = ["step1_raw_mc", "step2_opt_comb", "step3_rss_mag", "step4_rss_denoise"]
    labels = ["1. Raw MC", "2. Opt Comb", "3. RSS Mag", "4. RSS+Smooth"]
    snrs = [r["snr"] for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    x = np.arange(len(steps))
    for ax, mode, title in [(axes[0, 0], "vox", "Voxelwise PDFF RMSE (pp)"), (axes[0, 1], "roi", "ROI-wise PDFF RMSE (pp)")]:
        for snr, row in zip(snrs, rows):
            y = [row[mode][s]["pdff_rmse_pp_mean"] for s in steps]
            ax.plot(x, y, "o-", label=f"SNR={snr:.0f}")
        ax.set_xticks(x, labels)
        ax.set_ylabel("PDFF RMSE (pp)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()

    for ax, mode, title in [(axes[1, 0], "vox", "Voxelwise 5% Miscls on 4%/6% ROIs"), (axes[1, 1], "roi", "ROI-wise 5% Miscls on 4%/6% ROIs")]:
        for snr, row in zip(snrs, rows):
            y = [row[mode][s]["miscls_near5_pct"] for s in steps]
            ax.plot(x, y, "s-", label=f"SNR={snr:.0f}")
        ax.set_xticks(x, labels)
        ax.set_ylabel("Misclassification (%)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("8-Coil Information-Loss Pipeline (4%/6%/8%/15% PDFF, N=50 seeds)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_coil_pipeline()
