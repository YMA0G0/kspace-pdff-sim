"""Unit tests for Stage 2: unitary FFT, noise preservation, and (a) vs (b) agreement."""

from __future__ import annotations

import numpy as np

from kspace_pdff_sim.operators import fft2_ortho, ifft2_ortho
from kspace_pdff_sim.phantom import forward_image_2d, make_liver_phantom_2d
from kspace_pdff_sim.physics import default_echo_times, hamilton_2011_3t
from kspace_pdff_sim.solvers_2d import (
    fit_2d_image_complex,
    fit_2d_kspace_direct,
    varpro_init_2d,
)


def test_unitary_fft_parseval_and_noise() -> None:
    rng = np.random.default_rng(123)
    x = rng.standard_normal((6, 16, 16)) + 1j * rng.standard_normal((6, 16, 16))
    k = fft2_ortho(x)
    x_rec = ifft2_ortho(k)
    assert np.allclose(x, x_rec, atol=1e-12)
    assert np.isclose(np.sum(np.abs(x) ** 2), np.sum(np.abs(k) ** 2), rtol=1e-12)

    # Circular complex Gaussian noise variance E|n|^2 = sigma^2 preserved under ifft2_ortho
    sigma = 0.1
    n_k = (sigma / np.sqrt(2.0)) * (
        rng.standard_normal((100, 32, 32)) + 1j * rng.standard_normal((100, 32, 32))
    )
    n_img = ifft2_ortho(n_k)
    assert np.isclose(np.mean(np.abs(n_img) ** 2), sigma ** 2, rtol=0.03)


def test_image_vs_kspace_exact_agreement() -> None:
    rng = np.random.default_rng(7)
    ph = make_liver_phantom_2d(ny=12, nx=12)
    spec = hamilton_2011_3t()
    te = default_echo_times()
    img_clean = forward_image_2d(ph.rho_w, ph.rho_f, ph.phi, ph.r2s, ph.psi, te, spec)

    sigma = 1.0 / 20.0
    n_k = (sigma / np.sqrt(2.0)) * (
        rng.standard_normal(img_clean.shape) + 1j * rng.standard_normal(img_clean.shape)
    )
    k_noisy = fft2_ortho(img_clean) + n_k
    img_noisy = ifft2_ortho(k_noisy)

    theta0 = varpro_init_2d(img_noisy, te, spec, mask=ph.fg_mask)
    fit_a = fit_2d_image_complex(img_noisy, te, spec, theta0, mask=ph.fg_mask)
    fit_b = fit_2d_kspace_direct(k_noisy, te, spec, theta0, mask=ph.fg_mask)

    m = ph.fg_mask
    assert np.max(np.abs(fit_a.pdff[m] - fit_b.pdff[m])) < 1e-5
    assert np.max(np.abs(fit_a.r2s[m] - fit_b.r2s[m])) < 1e-3
    assert np.max(np.abs(fit_a.psi[m] - fit_b.psi[m])) < 1e-3
