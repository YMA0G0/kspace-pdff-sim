"""Unit tests for 8-coil sensitivities, optimal combination, and noncentral-chi likelihood/CRB."""

from __future__ import annotations

import numpy as np

from kspace_pdff_sim.coils import (
    crb_pdff_rss_1voxel,
    make_coil_sensitivities,
    nc_chi_nll_and_dnu,
    optimal_coil_combine,
    rss_magnitude,
)
from kspace_pdff_sim.crb import crb_pdff_variance
from kspace_pdff_sim.physics import default_echo_times, hamilton_2011_3t


def test_coil_sensitivities_normalization_and_noise() -> None:
    sens = make_coil_sensitivities(16, 16, n_coils=8)
    assert sens.shape == (8, 16, 16)
    sos = np.sum(np.abs(sens) ** 2, axis=0)
    assert np.allclose(sos, 1.0, atol=1e-12)

    rng = np.random.default_rng(5)
    sigma = 0.05
    n_c = (sigma / np.sqrt(2.0)) * (
        rng.standard_normal((8, 6, 16, 16)) + 1j * rng.standard_normal((8, 6, 16, 16))
    )
    n_comb = optimal_coil_combine(n_c, sens)
    assert np.isclose(np.mean(np.abs(n_comb) ** 2), sigma ** 2, rtol=0.05)


def test_nc_chi_gradient_vs_fd() -> None:
    rng = np.random.default_rng(8)
    m_obs = np.abs(1.0 + 0.1 * rng.standard_normal(6))
    nu = np.linspace(0.5, 1.0, 6)
    sigma = 0.08
    _, d_nu = nc_chi_nll_and_dnu(m_obs, nu, sigma, n_coils=8)
    eps = 1e-6
    d_fd = np.zeros_like(d_nu)
    for k in range(6):
        d = np.zeros(6)
        d[k] = eps
        lp, _ = nc_chi_nll_and_dnu(m_obs, nu + d, sigma, n_coils=8)
        lm, _ = nc_chi_nll_and_dnu(m_obs, nu - d, sigma, n_coils=8)
        d_fd[k] = (lp - lm) / (2.0 * eps)
    assert np.allclose(d_nu, d_fd, rtol=1e-6)


def test_rss_crb_exceeds_complex_crb() -> None:
    spec = hamilton_2011_3t()
    te = default_echo_times()
    theta = np.array([0.94, 0.06, 0.3, 55.0, 20.0])
    sigma = 1.0 / 15.0
    crb_complex = float(np.sqrt(crb_pdff_variance(theta, te, sigma, spec)))
    crb_rss = crb_pdff_rss_1voxel(theta, te, sigma, spec, n_coils=8)
    assert crb_rss > crb_complex
