"""Stage 1: 1-voxel CRB, Jacobian FD verification, and multi-start NLLS SNR sweep."""

from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kspace_pdff_sim.crb import crb_summary
from kspace_pdff_sim.metrics import (
    compute_scalar_metrics,
    misclassification_rate_threshold,
    water_fat_swap_rate,
)
from kspace_pdff_sim.physics import (
    compute_pdff,
    default_echo_times,
    forward_signal_1voxel,
    hamilton_2011_3t,
    jacobian_1voxel,
)
from kspace_pdff_sim.solvers import fit_1voxel_from_init, fit_1voxel_multistart


def check_jacobian_fd(theta: np.ndarray, te_sec: np.ndarray) -> float:
    """Verify analytical Jacobian against central finite differences; return max rel error."""
    spec = hamilton_2011_3t()
    j_ana = jacobian_1voxel(theta, te_sec, spec)
    eps = np.array([1e-6, 1e-6, 1e-6, 1e-5, 1e-5], dtype=np.float64)
    j_fd = np.zeros_like(j_ana)
    for k in range(5):
        d = np.zeros(5, dtype=np.float64)
        d[k] = eps[k]
        j_fd[:, k] = (
            forward_signal_1voxel(theta + d, te_sec, spec)
            - forward_signal_1voxel(theta - d, te_sec, spec)
        ) / (2.0 * eps[k])
    max_col_rel = 0.0
    for k in range(5):
        col_rel = float(np.linalg.norm(j_ana[:, k] - j_fd[:, k]) / np.linalg.norm(j_fd[:, k]))
        max_col_rel = max(max_col_rel, col_rel)
    return max_col_rel


def run_stage1(
    seed: int = 42,
    n_trials: int = 500,
    snr_list: list[float] | None = None,
    out_dir: Path | None = None,
) -> dict:
    """Run Stage 1 simulation and save summary JSON and plots."""
    if snr_list is None:
        snr_list = [5.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0]
    if out_dir is None:
        out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    spec = hamilton_2011_3t()
    te_sec = default_echo_times(n_echoes=6, te1_ms=1.2, spacing_ms=1.0)

    # Ground-truth liver voxel: 10% PDFF, moderate R2*=50 s^-1, B0 offset psi=25 Hz
    theta_true = np.array([0.90, 0.10, 0.40, 50.0, 25.0], dtype=np.float64)
    pdff_true = float(compute_pdff(theta_true[0], theta_true[1]))
    r2s_true = float(theta_true[3])
    psi_true = float(theta_true[4])
    m0 = float(theta_true[0] + theta_true[1])  # SNR = M0 / sigma

    jac_rel_err = check_jacobian_fd(theta_true, te_sec)
    print(f"Jacobian vs central FD max column relative error: {jac_rel_err:.3e}")

    s_clean = forward_signal_1voxel(theta_true, te_sec, spec)

    rows: list[dict] = []
    t0 = time.perf_counter()

    for snr in snr_list:
        sigma = m0 / snr
        crb = crb_summary(theta_true, te_sec, sigma, spec)

        pdff_hats = np.empty(n_trials, dtype=np.float64)
        r2s_hats = np.empty(n_trials, dtype=np.float64)
        psi_hats = np.empty(n_trials, dtype=np.float64)
        se_pdffs = np.empty(n_trials, dtype=np.float64)
        se_r2ss = np.empty(n_trials, dtype=np.float64)
        rss_ms = np.empty(n_trials, dtype=np.float64)
        ys = np.empty((n_trials, te_sec.size), dtype=np.complex128)

        for i in range(n_trials):
            # Circular complex Gaussian noise: E[|n|^2] = sigma^2
            noise = (sigma / np.sqrt(2.0)) * (
                rng.standard_normal(te_sec.size) + 1j * rng.standard_normal(te_sec.size)
            )
            y = s_clean + noise
            ys[i] = y
            fit = fit_1voxel_multistart(y, te_sec, spec, sigma_est=sigma)
            pdff_hats[i] = fit.pdff_hat
            r2s_hats[i] = fit.theta_hat[3]
            psi_hats[i] = fit.theta_hat[4]
            se_pdffs[i] = fit.se_pdff
            se_r2ss[i] = fit.se_r2s
            rss_ms[i] = fit.rss

        swapped_mask = np.abs(pdff_hats - (1.0 - pdff_true)) < np.abs(pdff_hats - pdff_true)
        n_swaps = int(np.sum(swapped_mask))
        n_opt_fail = 0
        n_lik_ambig = 0
        if n_swaps > 0:
            for idx in np.where(swapped_mask)[0]:
                fit_true = fit_1voxel_from_init(ys[idx], te_sec, spec, theta_true, sigma_est=sigma)
                if fit_true.rss < rss_ms[idx] - 1e-10:
                    n_opt_fail += 1
                else:
                    n_lik_ambig += 1

        noswap_pdff = pdff_hats[~swapped_mask]
        noswap_m = compute_scalar_metrics(noswap_pdff, pdff_true)

        pdff_m = compute_scalar_metrics(pdff_hats, pdff_true, ses=se_pdffs)
        r2s_m = compute_scalar_metrics(r2s_hats, r2s_true, ses=se_r2ss)
        miscls = misclassification_rate_threshold(pdff_hats, pdff_true, threshold=0.05)
        swap = water_fat_swap_rate(pdff_hats, pdff_true, psi_hats, psi_true)

        row = {
            "snr": float(snr),
            "sigma": float(sigma),
            "n_trials": n_trials,
            "pdff_crb_std": crb["crb_std_pdff"],
            "pdff_bias": pdff_m["bias"],
            "pdff_std": pdff_m["std"],
            "pdff_rmse": pdff_m["rmse"],
            "pdff_std_over_crb": pdff_m["std"] / crb["crb_std_pdff"],
            "pdff_noswap_bias": noswap_m["bias"],
            "pdff_noswap_std": noswap_m["std"],
            "pdff_noswap_std_over_crb": noswap_m["std"] / crb["crb_std_pdff"],
            "pdff_cov95": pdff_m["coverage_95"],
            "r2s_crb_std": crb["crb_std_r2s"],
            "r2s_bias": r2s_m["bias"],
            "r2s_std": r2s_m["std"],
            "r2s_rmse": r2s_m["rmse"],
            "r2s_std_over_crb": r2s_m["std"] / crb["crb_std_r2s"],
            "r2s_cov95": r2s_m["coverage_95"],
            "miscls_5pct": miscls,
            "swap_rate": swap,
            "n_swaps": n_swaps,
            "n_opt_fail": n_opt_fail,
            "n_lik_ambig": n_lik_ambig,
            "frac_opt_fail": (n_opt_fail / n_swaps) if n_swaps > 0 else 0.0,
            "frac_lik_ambig": (n_lik_ambig / n_swaps) if n_swaps > 0 else 0.0,
        }
        rows.append(row)
        print(
            f"SNR={snr:4.0f} | PDFF noswap bias={row['pdff_noswap_bias']:+.4f} "
            f"std={row['pdff_noswap_std']:.4f} (CRB={row['pdff_crb_std']:.4f}, "
            f"ratio={row['pdff_noswap_std_over_crb']:.2f}) | "
            f"swaps={n_swaps:3d} (opt_fail={n_opt_fail}, lik_ambig={n_lik_ambig})"
        )

    elapsed = time.perf_counter() - t0
    print(f"Stage 1 finished in {elapsed:.1f} s")

    summary = {
        "seed": seed,
        "n_trials": n_trials,
        "spectrum": spec.name,
        "te_ms": (te_sec * 1e3).tolist(),
        "theta_true": theta_true.tolist(),
        "pdff_true": pdff_true,
        "jacobian_fd_max_rel_err": jac_rel_err,
        "rows": rows,
    }
    json_path = out_dir / "stage1_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))

    # Plot 4-panel summary
    snrs = np.array([r["snr"] for r in rows])
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ax = axes[0, 0]
    ax.loglog(snrs, [r["pdff_crb_std"] * 100 for r in rows], "k--", label="CRB std")
    ax.loglog(snrs, [r["pdff_std"] * 100 for r in rows], "o-", label="Empirical std")
    ax.loglog(snrs, [r["pdff_rmse"] * 100 for r in rows], "s:", label="Empirical RMSE")
    ax.set_xlabel("SNR (M0 / sigma)")
    ax.set_ylabel("PDFF error (% points)")
    ax.set_title("PDFF Precision & RMSE vs CRB")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    ax.loglog(snrs, [r["r2s_crb_std"] for r in rows], "k--", label="CRB std")
    ax.loglog(snrs, [r["r2s_std"] for r in rows], "o-", label="Empirical std")
    ax.loglog(snrs, [r["r2s_rmse"] for r in rows], "s:", label="Empirical RMSE")
    ax.set_xlabel("SNR (M0 / sigma)")
    ax.set_ylabel("R2* error (s^-1)")
    ax.set_title("R2* Precision & RMSE vs CRB")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    ax.semilogx(snrs, [r["pdff_cov95"] for r in rows], "o-", label="PDFF 95% CI cov")
    ax.semilogx(snrs, [r["r2s_cov95"] for r in rows], "s-", label="R2* 95% CI cov")
    ax.axhline(0.95, color="k", linestyle="--", label="Nominal 0.95")
    ax.set_ylim(0.5, 1.02)
    ax.set_xlabel("SNR (M0 / sigma)")
    ax.set_ylabel("Coverage")
    ax.set_title("95% Interval Coverage")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    ax.semilogx(snrs, [r["swap_rate"] * 100 for r in rows], "o-", label="Water-fat swap (%)")
    ax.semilogx(snrs, [r["miscls_5pct"] * 100 for r in rows], "s-", label="5% threshold miscls (%)")
    ax.set_xlabel("SNR (M0 / sigma)")
    ax.set_ylabel("Rate (%)")
    ax.set_title("Water-Fat Swap & 5% PDFF Misclassification")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.suptitle("Stage 1: 1-Voxel Multi-Echo GRE (PDFF=10%, R2*=50 s^-1, psi=25 Hz, N=500/SNR)")
    fig.tight_layout()
    fig_path = out_dir / "stage1_snr_sweep.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    return summary


if __name__ == "__main__":
    run_stage1()
