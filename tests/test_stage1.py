"""Unit tests for Stage 1: physics, Jacobian, CRB, and 1-voxel solver."""

from __future__ import annotations

import numpy as np
import pytest

from kspace_pdff_sim.crb import crb_matrix, crb_pdff_variance, fisher_information_matrix
from kspace_pdff_sim.physics import (
    compute_pdff,
    default_echo_times,
    forward_signal_1voxel,
    hamilton_2011_3t,
    jacobian_1voxel,
    pdff_gradient,
)
from kspace_pdff_sim.solvers import fit_1voxel_multistart


def test_fat_spectrum_properties() -> None:
    spec = hamilton_2011_3t()
    assert np.isclose(np.sum(spec.weights), 1.0, atol=1e-12)
    # Main methylene peak (-3.40 ppm) at 3T should be near -434 Hz (negative sign convention)
    df = spec.df_hz
    assert np.isclose(df[1], -3.40 * 42.577478518 * 3.0, rtol=1e-6)
    assert df[1] < -430.0 and df[1] > -440.0
    # Olefinic peak (+0.60 ppm) should be positive
    assert df[-1] > 0.0


def test_jacobian_against_finite_differences() -> None:
    spec = hamilton_2011_3t()
    te = default_echo_times()
    theta = np.array([0.85, 0.15, -0.7, 55.0, 35.0], dtype=np.float64)
    j_analytic = jacobian_1voxel(theta, te, spec)

    eps_vec = np.array([1e-6, 1e-6, 1e-6, 1e-5, 1e-5], dtype=np.float64)
    j_fd = np.zeros_like(j_analytic)
    for k in range(5):
        d = np.zeros(5, dtype=np.float64)
        d[k] = eps_vec[k]
        s_plus = forward_signal_1voxel(theta + d, te, spec)
        s_minus = forward_signal_1voxel(theta - d, te, spec)
        j_fd[:, k] = (s_plus - s_minus) / (2.0 * eps_vec[k])

    rel_err = np.linalg.norm(j_analytic - j_fd) / np.linalg.norm(j_fd)
    assert rel_err < 1e-7, f"Jacobian FD mismatch: rel_err={rel_err}"


def test_pdff_gradient_against_finite_differences() -> None:
    theta = np.array([0.88, 0.12, 0.3, 45.0, -20.0], dtype=np.float64)
    g_analytic = pdff_gradient(theta)
    eps = 1e-7
    g_fd = np.zeros(5, dtype=np.float64)
    for k in range(5):
        d = np.zeros(5, dtype=np.float64)
        d[k] = eps
        p_plus = compute_pdff(theta[0] + d[0], theta[1] + d[1])
        p_minus = compute_pdff(theta[0] - d[0], theta[1] - d[1])
        g_fd[k] = (p_plus - p_minus) / (2.0 * eps)
    assert np.allclose(g_analytic, g_fd, atol=1e-8)


def test_fisher_and_crb_properties() -> None:
    spec = hamilton_2011_3t()
    te = default_echo_times()
    theta = np.array([0.90, 0.10, 0.4, 50.0, 25.0], dtype=np.float64)
    sigma = 0.05
    fim = fisher_information_matrix(theta, te, sigma, spec)
    assert np.allclose(fim, fim.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(fim)
    assert np.all(eigvals > 0.0)
    cov = crb_matrix(theta, te, sigma, spec)
    assert np.allclose(fim @ cov, np.eye(5), atol=1e-9)
    assert crb_pdff_variance(theta, te, sigma, spec) > 0.0


@pytest.mark.parametrize("psi_true", [-180.0, 0.0, 25.0, 195.0])
def test_solver_noiseless_recovery(psi_true: float) -> None:
    spec = hamilton_2011_3t()
    te = default_echo_times()
    theta_true = np.array([0.85, 0.15, 0.6, 60.0, psi_true], dtype=np.float64)
    y = forward_signal_1voxel(theta_true, te, spec)
    res = fit_1voxel_multistart(y, te, spec, sigma_est=1e-6)
    assert res.success
    assert np.isclose(res.pdff_hat, 0.15, atol=1e-5)
    assert np.isclose(res.theta_hat[3], 60.0, atol=1e-3)
    assert np.isclose(res.theta_hat[4], psi_true, atol=1e-3)
