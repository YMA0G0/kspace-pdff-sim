"""Stage 3: ROI-wise constant (PDFF, R2*) with spatially varying (phi, psi).

Both image-based and direct k-space methods share the exact same ROI assumption,
parameterization, initialization, bounds, and L-BFGS-B optimizer.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from kspace_pdff_sim.operators import fft2_ortho, ifft2_ortho
from kspace_pdff_sim.phantom import forward_image_2d, make_liver_phantom_2d
from kspace_pdff_sim.physics import default_echo_times, hamilton_2011_3t
from kspace_pdff_sim.solvers_2d import fit_2d_image_complex, varpro_init_2d
from kspace_pdff_sim.solvers_roi import (
    fit_roi_image_complex,
    fit_roi_kspace_direct,
    init_roi_params,
)
from kspace_pdff_sim.stage2_cartesian_2d import evaluate_2d_fit, max_param_diff


def run_stage3(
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

    rows: list[dict] = []
    t0 = time.perf_counter()

    for snr in snr_list:
        sigma = 1.0 / snr
        n_k = (sigma / np.sqrt(2.0)) * (
            rng.standard_normal(k_clean.shape) + 1j * rng.standard_normal(k_clean.shape)
        )
        k_noisy = k_clean + n_k
        img_noisy = ifft2_ortho(k_noisy)

        # Stage 2 voxelwise baseline
        theta0_vox = varpro_init_2d(img_noisy, te_sec, spec, mask=ph.fg_mask)
        fit_vox = fit_2d_image_complex(img_noisy, te_sec, spec, theta0_vox, mask=ph.fg_mask)

        # Stage 3 ROI image & k-space
        x0, roi_ids, fg_roi_idx = init_roi_params(img_noisy, te_sec, spec, ph.roi_labels, ph.fg_mask)
        fit_roi_img = fit_roi_image_complex(
            img_noisy, te_sec, spec, ph.roi_labels, ph.fg_mask, x0, roi_ids, fg_roi_idx
        )
        fit_roi_ksp = fit_roi_kspace_direct(
            k_noisy, te_sec, spec, ph.roi_labels, ph.fg_mask, x0, roi_ids, fg_roi_idx
        )

        diffs = max_param_diff(fit_roi_img, fit_roi_ksp, ph.fg_mask)
        print(
            f"\nSNR={snr:.0f} | Max |ROI_img - ROI_ksp|: "
            f"PDFF={diffs['max_diff_pdff']:.2e}, R2*={diffs['max_diff_r2s']:.2e}, "
            f"psi={diffs['max_diff_psi']:.2e}, phi={diffs['max_diff_phi']:.2e}"
        )

        methods = {
            "voxelwise_img": evaluate_2d_fit(fit_vox, ph),
            "roi_img": evaluate_2d_fit(fit_roi_img, ph),
            "roi_kspace": evaluate_2d_fit(fit_roi_ksp, ph),
        }
        for name, m_res in methods.items():
            print(
                f"  {name:14s} | PDFF bias={m_res['pdff_bias']:+.5f} rmse={m_res['pdff_rmse']:.5f} "
                f"R2* bias={m_res['r2s_bias']:+.2f} rmse={m_res['r2s_rmse']:.2f} "
                f"swap={m_res['swap_rate']:.3f} miscls5%={m_res['miscls_5pct']:.3f}"
            )

        rows.append({"snr": float(snr), "sigma": float(sigma), "ab_max_diff": diffs, "methods": methods})

    elapsed = time.perf_counter() - t0
    print(f"\nStage 3 finished in {elapsed:.1f} s")

    summary = {"seed": seed, "rows": rows}
    (out_dir / "stage3_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_stage3()
