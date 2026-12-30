"""Follow-up to Stage 4, Factor (i) before Factor (ii):
1. Brodsky et al. (2008)-style image-based readout chemical-shift + B0/R2* correction (img_brodsky).
2. Evaluate 24x24 Factor (i) with eroded ROIs (0, 1, and 2 pixels, same mask for all methods).
3. Repeat Factor (i) on 96x96 at the same readout bandwidth per pixel (1250 Hz/px => T_read = 0.8 ms).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import binary_erosion

from kspace_pdff_sim.basis import poly2d_ortho_basis
from kspace_pdff_sim.operators import fft2_ortho, ifft2_ortho
from kspace_pdff_sim.phantom import Phantom2D, forward_image_2d
from kspace_pdff_sim.physics import default_echo_times, hamilton_2011_3t
from kspace_pdff_sim.readout import forward_kspace_readout, recon_readout_corrected
from kspace_pdff_sim.solvers_stage4 import (
    Stage4FitResult,
    fit_roi_basis_image,
    fit_roi_basis_kspace_readout,
    init_roi_basis_params,
)
from kspace_pdff_sim.stage2_cartesian_2d import evaluate_2d_fit
from kspace_pdff_sim.stage4_factor1_readout import make_stage4_phantom


def erode_phantom_for_eval(ph: Phantom2D, n_pixels: int) -> Phantom2D:
    """Return a Phantom2D whose fg_mask/roi_labels are eroded by n_pixels per ROI."""
    if n_pixels <= 0:
        return ph
    struct = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    new_fg = np.zeros_like(ph.fg_mask)
    new_labels = np.zeros_like(ph.roi_labels)
    for r_id in sorted(ph.roi_names.keys()):
        rmask = ph.roi_labels == r_id
        eroded = binary_erosion(rmask, structure=struct, iterations=n_pixels)
        new_fg |= eroded
        new_labels[eroded] = r_id
    return Phantom2D(
        ny=ph.ny,
        nx=ph.nx,
        rho_w=ph.rho_w,
        rho_f=ph.rho_f,
        phi=ph.phi,
        r2s=ph.r2s,
        psi=ph.psi,
        pdff=ph.pdff,
        fg_mask=new_fg,
        roi_labels=new_labels,
        roi_names=ph.roi_names,
    )


def fit_img_brodsky(
    k_noisy: np.ndarray,
    te_sec: np.ndarray,
    spectrum,
    roi_labels: np.ndarray,
    fg_mask: np.ndarray,
    basis: np.ndarray,
    t_read_sec: float,
    roi_ids: np.ndarray,
    fg_roi_idx: np.ndarray,
    res_init: Stage4FitResult,
    n_iters: int = 2,
) -> Stage4FitResult:
    """Brodsky et al. (2008)-style iterative image-space chemical-shift + B0/R2* correction."""
    res_curr = res_init
    for _ in range(n_iters):
        m = res_curr.maps
        k_ro = forward_kspace_readout(m.rho_w, m.rho_f, m.phi, m.r2s, m.psi, te_sec, spectrum, t_read_sec)
        k_te = fft2_ortho(forward_image_2d(m.rho_w, m.rho_f, m.phi, m.r2s, m.psi, te_sec, spectrum))
        img_corr = ifft2_ortho(k_noisy - (k_ro - k_te))
        res_curr = fit_roi_basis_image(
            img_corr, te_sec, spectrum, roi_labels, fg_mask, basis, res_curr.x_hat, roi_ids, fg_roi_idx,
            multistart=False,
        )
    return res_curr


def _summarize_evals(per_method: dict[str, list[dict]], n_seeds: int) -> dict:
    summary_methods = {}
    for m_name, recs in per_method.items():
        pdff_rmses = np.array([r["pdff_rmse"] for r in recs])
        r2s_rmses = np.array([r["r2s_rmse"] for r in recs])
        summary_methods[m_name] = {
            "pdff_rmse_mean": float(np.mean(pdff_rmses)),
            "pdff_rmse_std": float(np.std(pdff_rmses, ddof=1)),
            "r2s_rmse_mean": float(np.mean(r2s_rmses)),
        }

    img_baselines = [n for n in per_method.keys() if n != "kspace_direct"]
    best_img = min(img_baselines, key=lambda n: summary_methods[n]["pdff_rmse_mean"])
    rmse_ksp = np.array([r["pdff_rmse"] for r in per_method["kspace_direct"]])
    rmse_best = np.array([r["pdff_rmse"] for r in per_method[best_img]])
    diff = rmse_ksp - rmse_best
    mean_diff = float(np.mean(diff))
    se_diff = float(np.std(diff, ddof=1) / np.sqrt(n_seeds))
    ci95 = [mean_diff - 1.95996 * se_diff, mean_diff + 1.95996 * se_diff]
    rel_red = -100.0 * mean_diff / float(np.mean(rmse_best))

    return {
        "best_img_baseline": best_img,
        "methods": summary_methods,
        "paired_diff_pp": {
            "mean_pp": mean_diff * 100.0,
            "ci95_pp": [ci95[0] * 100.0, ci95[1] * 100.0],
            "relative_reduction_pct": rel_red,
        },
    }


def _run_single_seed(args: tuple) -> dict[int, dict[str, dict]]:
    (
        s_idx,
        base_seed,
        sigma,
        k_clean,
        ph,
        eval_phs,
        erode_list,
        te_sec,
        spec,
        basis,
        roi_ids,
        fg_roi_idx,
        t_read_sec,
        include_cg_corr,
    ) = args
    rng = np.random.default_rng(base_seed + s_idx)
    n_k = (sigma / np.sqrt(2.0)) * (
        rng.standard_normal(k_clean.shape) + 1j * rng.standard_normal(k_clean.shape)
    )
    k_noisy = k_clean + n_k
    img_naive = ifft2_ortho(k_noisy)

    x0, _, _ = init_roi_basis_params(img_naive, te_sec, spec, ph.roi_labels, ph.fg_mask, basis)

    res_naive = fit_roi_basis_image(
        img_naive, te_sec, spec, ph.roi_labels, ph.fg_mask, basis, x0, roi_ids, fg_roi_idx
    )
    fits = {"img_naive": res_naive.maps}

    for e in erode_list:
        if e > 0:
            ph_e = eval_phs[e]
            b_e = poly2d_ortho_basis(ph_e.fg_mask, degree=2)
            r_fg_e = ph_e.roi_labels[ph_e.fg_mask]
            r_ids_e = np.unique(r_fg_e)
            r_ids_e = r_ids_e[r_ids_e > 0]
            fg_r_idx_e = np.searchsorted(r_ids_e, r_fg_e)
            x0_e, _, _ = init_roi_basis_params(img_naive, te_sec, spec, ph_e.roi_labels, ph_e.fg_mask, b_e)
            res_ne = fit_roi_basis_image(
                img_naive, te_sec, spec, ph_e.roi_labels, ph_e.fg_mask, b_e, x0_e, r_ids_e, fg_r_idx_e
            )
            fits[f"img_naive_fit_erode{e}"] = res_ne.maps

    if include_cg_corr:
        img_corr = recon_readout_corrected(
            k_noisy, te_sec, res_naive.maps.psi, res_naive.maps.r2s, t_read_sec, reg_lambda=1e-3
        )
        res_corr = fit_roi_basis_image(
            img_corr, te_sec, spec, ph.roi_labels, ph.fg_mask, basis, x0, roi_ids, fg_roi_idx
        )
        fits["img_corr"] = res_corr.maps

    res_brod = fit_img_brodsky(
        k_noisy, te_sec, spec, ph.roi_labels, ph.fg_mask, basis, t_read_sec, roi_ids, fg_roi_idx, res_naive
    )
    fits["img_brodsky"] = res_brod.maps

    ksp_kwargs = (
        {"ftol": 1e-11, "gtol": 1e-6, "maxiter": 60, "psi_offsets_hz": (-434.0, 0.0, 434.0)}
        if ph.ny >= 96
        else {"ftol": 1e-12, "gtol": 1e-8, "maxiter": 250}
    )
    res_ksp = fit_roi_basis_kspace_readout(
        k_noisy, te_sec, spec, ph.roi_labels, ph.fg_mask, basis, t_read_sec, x0, roi_ids, fg_roi_idx,
        **ksp_kwargs,
    )
    fits["kspace_direct"] = res_ksp.maps

    out: dict[int, dict[str, dict]] = {e: {} for e in erode_list}
    for e in erode_list:
        for m_name, f_map in fits.items():
            if m_name.startswith("img_naive_fit_erode") and not m_name.endswith(f"erode{e}"):
                continue
            out[e][m_name] = evaluate_2d_fit(f_map, eval_phs[e])
    return out


def run_matrix(
    ny: int,
    nx: int,
    erode_list: list[int],
    n_seeds: int = 50,
    snr: float = 15.0,
    t_read_ms: float = 0.8,
    base_seed: int = 100,
    include_cg_corr: bool = True,
    n_workers: int = 10,
) -> list[dict]:
    ph = make_stage4_phantom(ny=ny, nx=nx)
    eval_phs = {e: erode_phantom_for_eval(ph, e) for e in erode_list}

    spec = hamilton_2011_3t()
    te_sec = default_echo_times(n_echoes=6, te1_ms=1.2, spacing_ms=1.0)
    t_read_sec = t_read_ms * 1e-3

    basis = poly2d_ortho_basis(ph.fg_mask, degree=2)
    k_clean = forward_kspace_readout(
        ph.rho_w, ph.rho_f, ph.phi, ph.r2s, ph.psi, te_sec, spec, t_read_sec
    )
    sigma = 1.0 / snr

    roi_fg = ph.roi_labels[ph.fg_mask]
    roi_ids = np.unique(roi_fg)
    roi_ids = roi_ids[roi_ids > 0]
    fg_roi_idx = np.searchsorted(roi_ids, roi_fg)

    names = (
        ["img_naive"]
        + (["img_corr"] if include_cg_corr else [])
        + ["img_brodsky", "kspace_direct"]
    )
    evals_by_erode: dict[int, dict[str, list[dict]]] = {}
    for e in erode_list:
        e_names = names + ([f"img_naive_fit_erode{e}"] if e > 0 else [])
        evals_by_erode[e] = {n: [] for n in e_names}

    t0 = time.perf_counter()
    tasks = [
        (
            s_idx,
            base_seed,
            sigma,
            k_clean,
            ph,
            eval_phs,
            erode_list,
            te_sec,
            spec,
            basis,
            roi_ids,
            fg_roi_idx,
            t_read_sec,
            include_cg_corr,
        )
        for s_idx in range(n_seeds)
    ]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idx, res_seed in enumerate(ex.map(_run_single_seed, tasks)):
            for e in erode_list:
                for m_name in evals_by_erode[e]:
                    evals_by_erode[e][m_name].append(res_seed[e][m_name])
            if (idx + 1) % 10 == 0 or idx == 0:
                print(f"  [{ny}x{nx}] seed {idx+1}/{n_seeds} ({time.perf_counter()-t0:.1f}s)", flush=True)

    out_list = []
    for e in erode_list:
        s_dict = _summarize_evals(evals_by_erode[e], n_seeds)
        s_dict["matrix"] = [ny, nx]
        s_dict["erode_px"] = e
        s_dict["n_fg_voxels"] = int(np.sum(eval_phs[e].fg_mask))
        s_dict["n_seeds"] = n_seeds
        out_list.append(s_dict)
    return out_list


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== 24x24 (erode = 0, 1, 2 px) ===")
    res_24 = run_matrix(24, 24, erode_list=[0, 1, 2], n_seeds=50, include_cg_corr=True)
    for r in res_24:
        _print_res(r)

    print("\n=== 96x96 (erode = 0 px, same 1250 Hz/px BW) ===")
    res_96 = run_matrix(96, 96, erode_list=[0], n_seeds=50, include_cg_corr=False, n_workers=6)
    for r in res_96:
        _print_res(r)

    (out_dir / "stage4_factor1_followup.json").write_text(json.dumps(res_24 + res_96, indent=2))


def _print_res(res: dict) -> None:
    print(f"\nSummary {res['matrix']} erode={res['erode_px']} (fg={res['n_fg_voxels']}):")
    for m_name, m in res["methods"].items():
        print(f"  {m_name:14s} | PDFF RMSE = {m['pdff_rmse_mean']*100:.3f}±{m['pdff_rmse_std']*100:.3f} pp | R2* RMSE = {m['r2s_rmse_mean']:.2f}")
    d = res["paired_diff_pp"]
    print(
        f"  Paired diff vs {res['best_img_baseline']}: {d['mean_pp']:+.4f} pp "
        f"(95% CI [{d['ci95_pp'][0]:+.4f}, {d['ci95_pp'][1]:+.4f}] pp), rel = {d['relative_reduction_pct']:+.2f}%"
    )


if __name__ == "__main__":
    main()
