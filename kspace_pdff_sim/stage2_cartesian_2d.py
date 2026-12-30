"""Stage 2: 2D phantom, full Cartesian sampling.

Compares:
  (a) Voxelwise fit on complex images
  (b) Direct k-space fit
  (c1) Magnitude image fit (plain NLLS)
  (c2) Magnitude image fit (Rician MLE)

FFT normalization:
  Unitary 2D FFT (numpy.fft.fft2 / ifft2 with norm='ortho'), so Parseval's
  theorem holds with factor 1 and circular complex Gaussian k-space noise
  E[|n_k|^2] = sigma^2 transforms to E[|n_img|^2] = sigma^2 per voxel.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kspace_pdff_sim.operators import fft2_ortho, ifft2_ortho
from kspace_pdff_sim.phantom import Phantom2D, forward_image_2d, make_liver_phantom_2d
from kspace_pdff_sim.physics import default_echo_times, hamilton_2011_3t
from kspace_pdff_sim.solvers_2d import (
    FitResult2D,
    fit_2d_image_complex,
    fit_2d_kspace_direct,
    fit_2d_magnitude,
    varpro_init_2d,
)


def evaluate_2d_fit(fit: FitResult2D, ph: Phantom2D) -> dict[str, float]:
    """Compute all-voxel and swap-excluded metrics over foreground voxels."""
    m = ph.fg_mask
    pdff_hat = fit.pdff[m]
    pdff_true = ph.pdff[m]
    r2s_hat = fit.r2s[m]
    r2s_true = ph.r2s[m]

    swapped = np.abs(pdff_hat - (1.0 - pdff_true)) < np.abs(pdff_hat - pdff_true)
    swap_rate = float(np.mean(swapped))

    err_pdff = pdff_hat - pdff_true
    err_r2s = r2s_hat - r2s_true
    miscls = float(np.mean((pdff_hat >= 0.05) != (pdff_true >= 0.05)))

    noswap = ~swapped
    err_pdff_ns = err_pdff[noswap]
    err_r2s_ns = err_r2s[noswap]

    return {
        "pdff_bias": float(np.mean(err_pdff)),
        "pdff_std": float(np.std(err_pdff, ddof=1)),
        "pdff_rmse": float(np.sqrt(np.mean(err_pdff ** 2))),
        "r2s_bias": float(np.mean(err_r2s)),
        "r2s_std": float(np.std(err_r2s, ddof=1)),
        "r2s_rmse": float(np.sqrt(np.mean(err_r2s ** 2))),
        "miscls_5pct": miscls,
        "swap_rate": swap_rate,
        "pdff_noswap_bias": float(np.mean(err_pdff_ns)),
        "pdff_noswap_std": float(np.std(err_pdff_ns, ddof=1)),
        "pdff_noswap_rmse": float(np.sqrt(np.mean(err_pdff_ns ** 2))),
        "r2s_noswap_bias": float(np.mean(err_r2s_ns)),
        "r2s_noswap_std": float(np.std(err_r2s_ns, ddof=1)),
        "r2s_noswap_rmse": float(np.sqrt(np.mean(err_r2s_ns ** 2))),
    }


def max_param_diff(a: FitResult2D, b: FitResult2D, mask: np.ndarray) -> dict[str, float]:
    """Maximum per-voxel absolute difference between two 2D fits over mask."""
    phi_diff = np.abs((a.phi[mask] - b.phi[mask] + np.pi) % (2.0 * np.pi) - np.pi)
    return {
        "max_diff_rho_w": float(np.max(np.abs(a.rho_w[mask] - b.rho_w[mask]))),
        "max_diff_rho_f": float(np.max(np.abs(a.rho_f[mask] - b.rho_f[mask]))),
        "max_diff_phi": float(np.max(phi_diff)),
        "max_diff_r2s": float(np.max(np.abs(a.r2s[mask] - b.r2s[mask]))),
        "max_diff_psi": float(np.max(np.abs(a.psi[mask] - b.psi[mask]))),
        "max_diff_pdff": float(np.max(np.abs(a.pdff[mask] - b.pdff[mask]))),
    }


def run_stage2(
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
    img_clean = forward_image_2d(ph.rho_w, ph.rho_f, ph.phi, ph.r2s, ph.psi, te_sec, spec)
    k_clean = fft2_ortho(img_clean)
    n_fg = int(np.sum(ph.fg_mask))
    print(f"Phantom: {ph.ny}x{ph.nx}, foreground voxels={n_fg}")

    rows: list[dict] = []
    t0 = time.perf_counter()

    for snr in snr_list:
        sigma = 1.0 / snr  # M0 = 1.0 across foreground
        n_k = (sigma / np.sqrt(2.0)) * (
            rng.standard_normal(k_clean.shape) + 1j * rng.standard_normal(k_clean.shape)
        )
        k_noisy = k_clean + n_k
        img_noisy = ifft2_ortho(k_noisy)

        theta0 = varpro_init_2d(img_noisy, te_sec, spec, mask=ph.fg_mask)
        fit_a = fit_2d_image_complex(img_noisy, te_sec, spec, theta0, mask=ph.fg_mask)
        fit_b = fit_2d_kspace_direct(k_noisy, te_sec, spec, theta0, mask=ph.fg_mask)
        fit_c_nlls = fit_2d_magnitude(img_noisy, te_sec, spec, sigma, mode="nlls", mask=ph.fg_mask)
        fit_c_rice = fit_2d_magnitude(img_noisy, te_sec, spec, sigma, mode="rician", mask=ph.fg_mask)

        diffs = max_param_diff(fit_a, fit_b, ph.fg_mask)
        print(
            f"\nSNR={snr:.0f} | Max |(a)-(b)|: "
            f"PDFF={diffs['max_diff_pdff']:.2e}, R2*={diffs['max_diff_r2s']:.2e}, "
            f"psi={diffs['max_diff_psi']:.2e}, phi={diffs['max_diff_phi']:.2e}"
        )

        methods = {
            "a_img_complex": evaluate_2d_fit(fit_a, ph),
            "b_kspace_direct": evaluate_2d_fit(fit_b, ph),
            "c1_mag_nlls": evaluate_2d_fit(fit_c_nlls, ph),
            "c2_mag_rician": evaluate_2d_fit(fit_c_rice, ph),
        }
        for name, m_res in methods.items():
            print(
                f"  {name:16s} | ALL: PDFF bias={m_res['pdff_bias']:+.4f} rmse={m_res['pdff_rmse']:.4f} "
                f"R2* rmse={m_res['r2s_rmse']:.2f} swap={m_res['swap_rate']:.3f} miscls5%={m_res['miscls_5pct']:.3f} | "
                f"NOSWAP: PDFF bias={m_res['pdff_noswap_bias']:+.4f} std={m_res['pdff_noswap_std']:.4f} "
                f"R2* rmse={m_res['r2s_noswap_rmse']:.2f}"
            )

        rows.append({"snr": float(snr), "sigma": float(sigma), "ab_max_diff": diffs, "methods": methods})

        if snr == 15.0:
            _save_maps_plot(ph, fit_a, fit_b, fit_c_nlls, fit_c_rice, out_dir / "stage2_maps_snr15.png")

    elapsed = time.perf_counter() - t0
    print(f"\nStage 2 finished in {elapsed:.1f} s")

    summary = {
        "seed": seed,
        "phantom_shape": [ph.ny, ph.nx],
        "n_fg_voxels": n_fg,
        "fft_norm": "ortho (unitary 2D FFT)",
        "rows": rows,
    }
    (out_dir / "stage2_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _save_maps_plot(
    ph: Phantom2D,
    fit_a: FitResult2D,
    fit_b: FitResult2D,
    fit_c_nlls: FitResult2D,
    fit_c_rice: FitResult2D,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    m = ph.fg_mask
    panels_pdff = [
        ("Truth PDFF", ph.pdff),
        ("(a) Img Complex", fit_a.pdff),
        ("(b) Direct k-space", fit_b.pdff),
        ("(c1) Mag NLLS", fit_c_nlls.pdff),
        ("(c2) Mag Rician", fit_c_rice.pdff),
    ]
    panels_r2s = [
        ("Truth R2*", ph.r2s),
        ("(a) Img Complex", fit_a.r2s),
        ("(b) Direct k-space", fit_b.r2s),
        ("(c1) Mag NLLS", fit_c_nlls.r2s),
        ("(c2) Mag Rician", fit_c_rice.r2s),
    ]
    for col, (title, arr) in enumerate(panels_pdff):
        im = axes[0, col].imshow(np.where(m, arr * 100.0, np.nan), vmin=0, vmax=35, cmap="viridis")
        axes[0, col].set_title(title)
        axes[0, col].axis("off")
        if col == 4:
            fig.colorbar(im, ax=axes[0, col], fraction=0.046, label="PDFF (%)")

    for col, (title, arr) in enumerate(panels_r2s):
        im = axes[1, col].imshow(np.where(m, arr, np.nan), vmin=20, vmax=140, cmap="magma")
        axes[1, col].set_title(title)
        axes[1, col].axis("off")
        if col == 4:
            fig.colorbar(im, ax=axes[1, col], fraction=0.046, label="R2* (s^-1)")

    fig.suptitle("Stage 2 (SNR=15, Full Cartesian): PDFF (%) and R2* (s^-1)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_stage2()
