"""Unit tests for Stage 3: ROI parameterization and image vs k-space agreement."""

from __future__ import annotations

import numpy as np

from kspace_pdff_sim.operators import fft2_ortho, ifft2_ortho
from kspace_pdff_sim.phantom import forward_image_2d, make_liver_phantom_2d
from kspace_pdff_sim.physics import default_echo_times, hamilton_2011_3t
from kspace_pdff_sim.solvers_roi import (
    fit_roi_image_complex,
    fit_roi_kspace_direct,
    init_roi_params,
)


def test_roi_image_vs_kspace_agreement() -> None:
    rng = np.random.default_rng(11)
    ph = make_liver_phantom_2d(ny=12, nx=12)
    spec = hamilton_2011_3t()
    te = default_echo_times()
    img_clean = forward_image_2d(ph.rho_w, ph.rho_f, ph.phi, ph.r2s, ph.psi, te, spec)

    sigma = 1.0 / 15.0
    n_k = (sigma / np.sqrt(2.0)) * (
        rng.standard_normal(img_clean.shape) + 1j * rng.standard_normal(img_clean.shape)
    )
    k_noisy = fft2_ortho(img_clean) + n_k
    img_noisy = ifft2_ortho(k_noisy)

    x0, roi_ids, fg_roi_idx = init_roi_params(img_noisy, te, spec, ph.roi_labels, ph.fg_mask)
    fit_img = fit_roi_image_complex(img_noisy, te, spec, ph.roi_labels, ph.fg_mask, x0, roi_ids, fg_roi_idx)
    fit_ksp = fit_roi_kspace_direct(k_noisy, te, spec, ph.roi_labels, ph.fg_mask, x0, roi_ids, fg_roi_idx)

    m = ph.fg_mask
    assert np.max(np.abs(fit_img.pdff[m] - fit_ksp.pdff[m])) < 1e-6
    assert np.max(np.abs(fit_img.r2s[m] - fit_ksp.r2s[m])) < 1e-4
    assert np.max(np.abs(fit_img.psi[m] - fit_ksp.psi[m])) < 1e-4
