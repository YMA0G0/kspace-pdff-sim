"""Unit tests for Stage 4: readout forward/adjoint gradient and zero-readout equivalence."""

from __future__ import annotations

import numpy as np

from kspace_pdff_sim.basis import poly2d_ortho_basis
from kspace_pdff_sim.operators import fft2_ortho
from kspace_pdff_sim.phantom import forward_image_2d, make_liver_phantom_2d
from kspace_pdff_sim.physics import default_echo_times, hamilton_2011_3t
from kspace_pdff_sim.readout import forward_kspace_readout
from kspace_pdff_sim.solvers_stage4 import (
    init_roi_basis_params,
    kspace_readout_roi_basis_loss_and_grad,
)


def test_readout_zero_equals_fft2_ortho() -> None:
    ph = make_liver_phantom_2d(ny=12, nx=12)
    spec = hamilton_2011_3t()
    te = default_echo_times()
    img = forward_image_2d(ph.rho_w, ph.rho_f, ph.phi, ph.r2s, ph.psi, te, spec)
    k_std = fft2_ortho(img)
    k_ro0 = forward_kspace_readout(ph.rho_w, ph.rho_f, ph.phi, ph.r2s, ph.psi, te, spec, t_read_sec=0.0)
    assert np.allclose(k_std, k_ro0, atol=1e-12)


def test_kspace_readout_gradient_vs_fd() -> None:
    rng = np.random.default_rng(9)
    ph = make_liver_phantom_2d(ny=12, nx=12)
    spec = hamilton_2011_3t()
    te = default_echo_times()
    t_read = 0.8e-3
    k_clean = forward_kspace_readout(ph.rho_w, ph.rho_f, ph.phi, ph.r2s, ph.psi, te, spec, t_read)
    k_noisy = k_clean + 0.05 * (rng.standard_normal(k_clean.shape) + 1j * rng.standard_normal(k_clean.shape))

    basis = poly2d_ortho_basis(ph.fg_mask, degree=2)
    x0, roi_ids, fg_roi_idx = init_roi_basis_params(
        np.fft.ifft2(k_noisy, norm="ortho"), te, spec, ph.roi_labels, ph.fg_mask, basis
    )
    n_roi = roi_ids.size
    n_basis = basis.shape[1]

    _, grad_ana = kspace_readout_roi_basis_loss_and_grad(
        x0, k_noisy, te, spec, t_read, n_roi, n_basis, fg_roi_idx, ph.fg_mask, basis
    )
    eps = 1e-6
    grad_fd = np.zeros_like(grad_ana)
    for k in range(x0.size):
        d = np.zeros_like(x0)
        d[k] = eps
        lp, _ = kspace_readout_roi_basis_loss_and_grad(
            x0 + d, k_noisy, te, spec, t_read, n_roi, n_basis, fg_roi_idx, ph.fg_mask, basis
        )
        lm, _ = kspace_readout_roi_basis_loss_and_grad(
            x0 - d, k_noisy, te, spec, t_read, n_roi, n_basis, fg_roi_idx, ph.fg_mask, basis
        )
        grad_fd[k] = (lp - lm) / (2.0 * eps)

    rel_err = np.linalg.norm(grad_ana - grad_fd) / np.linalg.norm(grad_fd)
    assert rel_err < 1e-7, f"Readout k-space grad FD mismatch: {rel_err}"
