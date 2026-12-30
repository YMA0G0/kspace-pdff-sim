"""Stage 2 diagnostics (separate from stage2_summary.json):
1. Refit every swapped voxel in (a) from true parameters to classify optimizer failure vs genuine ambiguity,
   reported by SNR and by ROI, plus histogram of psi error.
2. Rerun (a) with a narrower, physically motivated psi range ([-200, 200] Hz).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from kspace_pdff_sim.operators import fft2_ortho, ifft2_ortho
from kspace_pdff_sim.phantom import forward_image_2d, make_liver_phantom_2d
from kspace_pdff_sim.physics import default_echo_times, hamilton_2011_3t
from kspace_pdff_sim.solvers_2d import (
    _complex_fg_loss_and_grad,
    fit_2d_image_complex,
    varpro_init_2d,
)
from kspace_pdff_sim.stage2_cartesian_2d import evaluate_2d_fit


def run_stage2_diagnostics(
    seed: int = 42,
    snr_list: list[float] | None = None,
    out_dir: Path | None = None,
) -> dict:
    if snr_list is None:
        snr_list = [10.0, 15.0, 30.0]
    if out_dir is None:
        out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    ph = make_liver_phantom_2d(ny=24, nx=24)
    spec = hamilton_2011_3t()
    te_sec = default_echo_times(n_echoes=6, te1_ms=1.2, spacing_ms=1.0)
    c_te = spec.c_te(te_sec)
    img_clean = forward_image_2d(ph.rho_w, ph.rho_f, ph.phi, ph.r2s, ph.psi, te_sec, spec)
    k_clean = fft2_ortho(img_clean)

    m = ph.fg_mask
    bounds_wide = [(0.0, None), (0.0, None), (None, None), (0.0, 0.5), (-0.6, 0.6)]
    psi_grid_narrow = np.linspace(-200.0, 200.0, 21)

    diag_rows: list[dict] = []
    narrow_rows: list[dict] = []
    psi_errs_by_snr: dict[float, np.ndarray] = {}

    for snr in snr_list:
        sigma = 1.0 / snr
        n_k = (sigma / np.sqrt(2.0)) * (
            rng.standard_normal(k_clean.shape) + 1j * rng.standard_normal(k_clean.shape)
        )
        img_noisy = ifft2_ortho(k_clean + n_k)

        # 1. Original (a) fit & swap refit from true parameters
        theta0_wide = varpro_init_2d(img_noisy, te_sec, spec, mask=m)
        fit_a = fit_2d_image_complex(img_noisy, te_sec, spec, theta0_wide, mask=m)

        pdff_hat = fit_a.pdff[m]
        pdff_true = ph.pdff[m]
        psi_hat = fit_a.psi[m]
        psi_true = ph.psi[m]
        roi_fg = ph.roi_labels[m]
        y_fg = img_noisy[:, m]

        swapped = np.abs(pdff_hat - (1.0 - pdff_true)) < np.abs(pdff_hat - pdff_true)
        psi_errs_by_snr[snr] = psi_hat[swapped] - psi_true[swapped]

        opt_fail = np.zeros(pdff_hat.shape, dtype=bool)
        lik_ambig = np.zeros(pdff_hat.shape, dtype=bool)

        for idx in np.where(swapped)[0]:
            y_v = y_fg[:, idx : idx + 1]
            x_a = np.array([
                fit_a.rho_w[m][idx],
                fit_a.rho_f[m][idx],
                fit_a.phi[m][idx],
                fit_a.r2s[m][idx] * 1e-3,
                fit_a.psi[m][idx] * 1e-3,
            ])
            loss_a, _ = _complex_fg_loss_and_grad(x_a, y_v, te_sec, c_te)

            x_true = np.array([
                ph.rho_w[m][idx],
                ph.rho_f[m][idx],
                ph.phi[m][idx],
                ph.r2s[m][idx] * 1e-3,
                ph.psi[m][idx] * 1e-3,
            ])
            opt = minimize(
                lambda x: _complex_fg_loss_and_grad(x, y_v, te_sec, c_te),
                x_true,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds_wide,
                options={"ftol": 0.0, "gtol": 1e-11, "maxiter": 500},
            )
            if opt.fun < loss_a - 1e-10:
                opt_fail[idx] = True
            else:
                lik_ambig[idx] = True

        by_roi = {}
        for r_id, r_name in ph.roi_names.items():
            rmask = roi_fg == r_id
            n_r = int(np.sum(rmask))
            n_sw = int(np.sum(swapped & rmask))
            by_roi[str(r_id)] = {
                "name": r_name,
                "n_voxels": n_r,
                "n_swaps": n_sw,
                "swap_rate": n_sw / n_r,
                "opt_fail": int(np.sum(opt_fail & rmask)),
                "lik_ambig": int(np.sum(lik_ambig & rmask)),
            }

        n_sw_tot = int(np.sum(swapped))
        diag_row = {
            "snr": float(snr),
            "n_swaps": n_sw_tot,
            "swap_rate": float(np.mean(swapped)),
            "opt_fail": int(np.sum(opt_fail)),
            "lik_ambig": int(np.sum(lik_ambig)),
            "by_roi": by_roi,
        }
        diag_rows.append(diag_row)
        print(
            f"\nSNR={snr:.0f} | Swaps={n_sw_tot}/{pdff_hat.size} ({diag_row['swap_rate']:.3f}) | "
            f"opt_fail={diag_row['opt_fail']}, lik_ambig={diag_row['lik_ambig']}"
        )
        for r_id, r_info in by_roi.items():
            print(
                f"  ROI {r_id} ({r_info['name']}): swaps={r_info['n_swaps']}/{r_info['n_voxels']} "
                f"({r_info['swap_rate']:.3f}) | opt_fail={r_info['opt_fail']}, lik_ambig={r_info['lik_ambig']}"
            )

        # 2. Rerun (a) with narrower psi range [-200, 200] Hz
        theta0_narrow = varpro_init_2d(img_noisy, te_sec, spec, mask=m, psi_grid=psi_grid_narrow)
        # Fit with [-200, 200] Hz bounds
        y_fg_arr = img_noisy[:, m]
        x0_fg = theta0_narrow[m].copy()
        x0_fg[:, 3] *= 1e-3
        x0_fg[:, 4] *= 1e-3
        bounds_narrow = [(0.0, None), (0.0, None), (None, None), (0.0, 0.5), (-0.2, 0.2)]
        out_fg = np.empty_like(x0_fg)
        for idx in range(x0_fg.shape[0]):
            y_v = y_fg_arr[:, idx : idx + 1]
            opt = minimize(
                lambda x: _complex_fg_loss_and_grad(x, y_v, te_sec, c_te),
                x0_fg[idx],
                method="L-BFGS-B",
                jac=True,
                bounds=bounds_narrow,
                options={"ftol": 0.0, "gtol": 1e-11, "maxiter": 500},
            )
            out_fg[idx] = opt.x
        out_fg[:, 3] *= 1e3
        out_fg[:, 4] *= 1e3
        th_map = np.zeros((ph.ny, ph.nx, 5), dtype=np.float64)
        th_map[m] = out_fg
        from kspace_pdff_sim.solvers_2d import _unpack_theta_map
        fit_narrow = _unpack_theta_map(th_map)
        n_metrics = evaluate_2d_fit(fit_narrow, ph)
        narrow_rows.append({"snr": float(snr), "metrics": n_metrics})
        print(
            f"  (a) psi in [-200,200] Hz | ALL: PDFF bias={n_metrics['pdff_bias']:+.4f} "
            f"rmse={n_metrics['pdff_rmse']:.4f} swap={n_metrics['swap_rate']:.3f} "
            f"miscls5%={n_metrics['miscls_5pct']:.3f} | "
            f"NOSWAP: PDFF std={n_metrics['pdff_noswap_std']:.4f} R2* rmse={n_metrics['r2s_noswap_rmse']:.2f}"
        )

    # Save histogram of psi error on swapped voxels
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, snr in zip(axes, snr_list):
        errs = psi_errs_by_snr[snr]
        ax.hist(errs, bins=25, range=(-600, 600), color="steelblue", edgecolor="black", alpha=0.8)
        ax.axvline(434.3, color="crimson", linestyle="--", label="+434 Hz (main fat peak)")
        ax.axvline(-434.3, color="orange", linestyle="--", label="-434 Hz")
        ax.set_title(f"SNR={snr:.0f} (n_swaps={errs.size})")
        ax.set_xlabel("psi_hat - psi_true (Hz)")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Swapped voxel count")
    axes[0].legend(fontsize=8)
    fig.suptitle("Stage 2 (a): Field-Map Error (psi_hat - psi_true) on Swapped Voxels")
    fig.tight_layout()
    fig.savefig(out_dir / "stage2_swap_psi_hist.png", dpi=150)
    plt.close(fig)

    out = {"swap_diagnostics": diag_rows, "narrow_psi_200hz": narrow_rows}
    (out_dir / "stage2_narrow_psi.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_stage2_diagnostics()
