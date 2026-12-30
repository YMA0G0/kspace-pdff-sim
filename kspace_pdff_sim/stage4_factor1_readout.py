"""Stage 4, Factor (i): Readout signal evolution only (T_read = 0.8 ms).

Compares over 50 noise seeds at realistic SNR=15:
  1. img_naive: Unitary IFFT + ROI/basis fit
  2. img_corr: Regularized off-resonance + R2* readout-corrected recon + ROI/basis fit
  3. kspace_direct: Readout-aware direct k-space ROI/basis fit
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize

from kspace_pdff_sim.basis import poly2d_ortho_basis
from kspace_pdff_sim.operators import ifft2_ortho
from kspace_pdff_sim.phantom import Phantom2D, make_liver_phantom_2d
from kspace_pdff_sim.physics import default_echo_times, hamilton_2011_3t
from kspace_pdff_sim.readout import forward_kspace_readout, recon_readout_corrected
from kspace_pdff_sim.solvers_stage4 import (
    _basis_bounds,
    fit_roi_basis_image,
    fit_roi_basis_kspace_readout,
    image_roi_basis_loss_and_grad,
    init_roi_basis_params,
    kspace_readout_roi_basis_loss_and_grad,
)
from kspace_pdff_sim.stage2_cartesian_2d import evaluate_2d_fit


def make_stage4_phantom(ny: int = 24, nx: int = 24) -> Phantom2D:
    """Phantom where neither phi nor psi lies in the degree-2 polynomial basis."""
    base = make_liver_phantom_2d(ny=ny, nx=nx)
    yy, xx = np.mgrid[0:ny, 0:nx]
    yn = (yy - (ny - 1) / 2.0) / (0.44 * ny)
    xn = (xx - (nx - 1) / 2.0) / (0.44 * nx)
    psi_nonpoly = np.where(
        base.fg_mask,
        base.psi + 12.0 * np.sin(2.2 * yn) * np.cos(1.8 * xn),
        0.0,
    )
    return Phantom2D(
        ny=base.ny,
        nx=base.nx,
        rho_w=base.rho_w,
        rho_f=base.rho_f,
        phi=base.phi,
        r2s=base.r2s,
        psi=psi_nonpoly,
        pdff=base.pdff,
        fg_mask=base.fg_mask,
        roi_labels=base.roi_labels,
        roi_names=base.roi_names,
    )


def _truth_projected_x(
    ph: Phantom2D,
    basis: np.ndarray,
    roi_ids: np.ndarray,
    fg_roi_idx: np.ndarray,
) -> np.ndarray:
    n_roi = roi_ids.size
    roi_p = np.zeros((n_roi, 3), dtype=np.float64)
    for r_idx in range(n_roi):
        rm = fg_roi_idx == r_idx
        roi_p[r_idx, 0] = float(ph.rho_w[ph.fg_mask][rm][0])
        roi_p[r_idx, 1] = float(ph.rho_f[ph.fg_mask][rm][0])
        roi_p[r_idx, 2] = float(ph.r2s[ph.fg_mask][rm][0]) * 1e-3
    phi_c = basis.T @ ph.phi[ph.fg_mask]
    psi_c = (basis.T @ ph.psi[ph.fg_mask]) * 1e-3
    return np.concatenate([roi_p.ravel(), phi_c, psi_c])


def run_stage4_factor1(
    n_seeds: int = 50,
    snr: float = 15.0,
    t_read_ms: float = 0.8,
    base_seed: int = 100,
    out_dir: Path | None = None,
) -> dict:
    if out_dir is None:
        out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    ph = make_stage4_phantom(ny=24, nx=24)
    spec = hamilton_2011_3t()
    te_sec = default_echo_times(n_echoes=6, te1_ms=1.2, spacing_ms=1.0)
    t_read_sec = t_read_ms * 1e-3
    c_te = spec.c_te(te_sec)

    basis = poly2d_ortho_basis(ph.fg_mask, degree=2)
    n_basis = basis.shape[1]
    k_clean = forward_kspace_readout(
        ph.rho_w, ph.rho_f, ph.phi, ph.r2s, ph.psi, te_sec, spec, t_read_sec
    )
    sigma = 1.0 / snr

    roi_fg = ph.roi_labels[ph.fg_mask]
    roi_ids = np.unique(roi_fg)
    roi_ids = roi_ids[roi_ids > 0]
    n_roi = roi_ids.size
    fg_roi_idx = np.searchsorted(roi_ids, roi_fg)
    x_true_proj = _truth_projected_x(ph, basis, roi_ids, fg_roi_idx)
    bounds = _basis_bounds(n_roi, n_basis, ph.fg_mask, basis)

    names = ["img_naive", "img_corr", "kspace_direct"]
    per_method: dict[str, list[dict]] = {n: [] for n in names}
    opt_failures: dict[str, dict[str, int]] = {
        n: {"not_converged": 0, "suboptimal_vs_truth_init": 0} for n in names
    }

    t0 = time.perf_counter()
    for s_idx in range(n_seeds):
        rng = np.random.default_rng(base_seed + s_idx)
        n_k = (sigma / np.sqrt(2.0)) * (
            rng.standard_normal(k_clean.shape) + 1j * rng.standard_normal(k_clean.shape)
        )
        k_noisy = k_clean + n_k
        img_naive = ifft2_ortho(k_noisy)

        # Shared initialization from img_naive
        x0, _, _ = init_roi_basis_params(img_naive, te_sec, spec, ph.roi_labels, ph.fg_mask, basis)

        # 1. Naive image fit
        res_naive = fit_roi_basis_image(
            img_naive, te_sec, spec, ph.roi_labels, ph.fg_mask, basis, x0, roi_ids, fg_roi_idx
        )

        # 2. Readout-corrected image recon (using preliminary psi, r2s from img_naive) + fit
        img_corr = recon_readout_corrected(
            k_noisy, te_sec, res_naive.maps.psi, res_naive.maps.r2s, t_read_sec, reg_lambda=1e-3
        )
        res_corr = fit_roi_basis_image(
            img_corr, te_sec, spec, ph.roi_labels, ph.fg_mask, basis, x0, roi_ids, fg_roi_idx
        )

        # 3. Direct readout-aware k-space fit
        res_ksp = fit_roi_basis_kspace_readout(
            k_noisy, te_sec, spec, ph.roi_labels, ph.fg_mask, basis, t_read_sec, x0, roi_ids, fg_roi_idx
        )

        # Track metrics and optimizer failures
        for m_name, res_obj, data_arr, is_ksp in [
            ("img_naive", res_naive, img_naive[:, ph.fg_mask], False),
            ("img_corr", res_corr, img_corr[:, ph.fg_mask], False),
            ("kspace_direct", res_ksp, k_noisy, True),
        ]:
            per_method[m_name].append(evaluate_2d_fit(res_obj.maps, ph))
            if not res_obj.all_converged:
                opt_failures[m_name]["not_converged"] += 1

            # Check suboptimality vs truth-projected initialization
            if is_ksp:
                opt_t = minimize(
                    lambda x: kspace_readout_roi_basis_loss_and_grad(
                        x, data_arr, te_sec, spec, t_read_sec, n_roi, n_basis, fg_roi_idx, ph.fg_mask, basis
                    ),
                    x_true_proj,
                    method="L-BFGS-B",
                    jac=True,
                    bounds=bounds,
                    options={"ftol": 0.0, "gtol": 1e-10, "maxiter": 600, "maxcor": 25},
                )
            else:
                opt_t = minimize(
                    lambda x: image_roi_basis_loss_and_grad(
                        x, data_arr, te_sec, c_te, n_roi, n_basis, fg_roi_idx, basis
                    ),
                    x_true_proj,
                    method="L-BFGS-B",
                    jac=True,
                    bounds=bounds,
                    options={"ftol": 0.0, "gtol": 1e-10, "maxiter": 600, "maxcor": 25},
                )
            if 2.0 * float(opt_t.fun) < res_obj.rss - 1e-6:
                opt_failures[m_name]["suboptimal_vs_truth_init"] += 1

        if (s_idx + 1) % 10 == 0:
            print(f"  Completed seed {s_idx + 1}/{n_seeds} ({time.perf_counter() - t0:.1f} s)", flush=True)

    elapsed = time.perf_counter() - t0
    print(f"Stage 4 Factor (i) (N={n_seeds} seeds, SNR={snr:.0f}, T_read={t_read_ms:.1f} ms) finished in {elapsed:.1f} s\n")

    summary_methods = {}
    for m_name in names:
        recs = per_method[m_name]
        pdff_rmses = np.array([r["pdff_rmse"] for r in recs])
        r2s_rmses = np.array([r["r2s_rmse"] for r in recs])
        pdff_biases = np.array([r["pdff_bias"] for r in recs])
        r2s_biases = np.array([r["r2s_bias"] for r in recs])
        swaps = np.array([r["swap_rate"] for r in recs])
        miscls = np.array([r["miscls_5pct"] for r in recs])

        summary_methods[m_name] = {
            "pdff_rmse_mean": float(np.mean(pdff_rmses)),
            "pdff_rmse_std": float(np.std(pdff_rmses, ddof=1)),
            "pdff_bias_mean": float(np.mean(pdff_biases)),
            "r2s_rmse_mean": float(np.mean(r2s_rmses)),
            "r2s_bias_mean": float(np.mean(r2s_biases)),
            "swap_rate_mean": float(np.mean(swaps)),
            "miscls_5pct_mean": float(np.mean(miscls)),
            "opt_failures": opt_failures[m_name],
        }
        print(
            f"{m_name:14s} | PDFF bias={np.mean(pdff_biases):+.5f} rmse={np.mean(pdff_rmses):.5f}±{np.std(pdff_rmses, ddof=1):.5f} | "
            f"R2* bias={np.mean(r2s_biases):+.2f} rmse={np.mean(r2s_rmses):.2f} | "
            f"swap={np.mean(swaps):.4f} miscls5%={np.mean(miscls):.4f} | "
            f"opt_fail(nc={opt_failures[m_name]['not_converged']}, sub={opt_failures[m_name]['suboptimal_vs_truth_init']})"
        )

    # Paired RMSE difference: kspace_direct - best_img_baseline
    best_img_name = min(["img_naive", "img_corr"], key=lambda n: summary_methods[n]["pdff_rmse_mean"])
    rmse_ksp = np.array([r["pdff_rmse"] for r in per_method["kspace_direct"]])
    rmse_best_img = np.array([r["pdff_rmse"] for r in per_method[best_img_name]])
    diff = rmse_ksp - rmse_best_img
    mean_diff = float(np.mean(diff))
    se_diff = float(np.std(diff, ddof=1) / np.sqrt(n_seeds))
    ci95 = [mean_diff - 1.95996 * se_diff, mean_diff + 1.95996 * se_diff]
    rel_reduction_pct = -100.0 * mean_diff / float(np.mean(rmse_best_img))

    print(
        f"\nPaired PDFF RMSE diff (kspace_direct - {best_img_name}): "
        f"mean = {mean_diff:+.6f}, 95% CI = [{ci95[0]:+.6f}, {ci95[1]:+.6f}] "
        f"(relative reduction = {rel_reduction_pct:+.2f}%)"
    )

    out = {
        "n_seeds": n_seeds,
        "snr": snr,
        "t_read_ms": t_read_ms,
        "best_img_baseline": best_img_name,
        "methods": summary_methods,
        "paired_pdff_rmse_diff": {
            "mean": mean_diff,
            "ci95": ci95,
            "relative_reduction_pct": rel_reduction_pct,
        },
    }
    (out_dir / "stage4_factor1_readout.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_stage4_factor1()
