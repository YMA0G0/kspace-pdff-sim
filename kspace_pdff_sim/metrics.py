"""Evaluation metrics for PDFF, R2*, CI coverage, misclassification, and swap rate."""

from __future__ import annotations

import numpy as np


def compute_scalar_metrics(
    estimates: np.ndarray,
    truth: float,
    ses: np.ndarray | None = None,
    z_crit: float = 1.959963984540054,
) -> dict[str, float]:
    """Compute bias, std, RMSE, and optional 95% Wald interval coverage."""
    est = np.asarray(estimates, dtype=np.float64)
    err = est - truth
    out = {
        "bias": float(np.mean(err)),
        "std": float(np.std(est, ddof=1)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
    }
    if ses is not None:
        se_arr = np.asarray(ses, dtype=np.float64)
        valid = np.isfinite(se_arr)
        if np.any(valid):
            covered = (est[valid] - z_crit * se_arr[valid] <= truth) & (
                truth <= est[valid] + z_crit * se_arr[valid]
            )
            out["coverage_95"] = float(np.mean(covered))
        else:
            out["coverage_95"] = np.nan
    return out


def misclassification_rate_threshold(
    pdff_estimates: np.ndarray,
    pdff_truth: float,
    threshold: float = 0.05,
) -> float:
    """Fraction of trials whose classification (PDFF >= threshold) differs from truth."""
    est = np.asarray(pdff_estimates, dtype=np.float64)
    true_pos = pdff_truth >= threshold
    pred_pos = est >= threshold
    return float(np.mean(pred_pos != true_pos))


def water_fat_swap_rate(
    pdff_estimates: np.ndarray,
    pdff_truth: float,
    psi_estimates: np.ndarray | None = None,
    psi_truth: float | None = None,
    pdff_tol: float = 0.25,
) -> float:
    """Detect water-fat swaps (e.g. PDFF_hat near 1 - PDFF_true or |PDFF_hat - PDFF_true| > pdff_tol)."""
    est = np.asarray(pdff_estimates, dtype=np.float64)
    # A swap sends PDFF near (1 - PDFF_true), and for PDFF=0.10 -> 0.90, error > 0.25.
    # Also check if |PDFF_hat - (1 - PDFF_true)| < |PDFF_hat - PDFF_true| when PDFF_true != 0.5.
    if abs(pdff_truth - 0.5) > 0.05:
        swapped = np.abs(est - (1.0 - pdff_truth)) < np.abs(est - pdff_truth)
    else:
        swapped = np.abs(est - pdff_truth) > pdff_tol
        if psi_estimates is not None and psi_truth is not None:
            swapped = swapped | (np.abs(np.asarray(psi_estimates) - psi_truth) > 200.0)
    return float(np.mean(swapped))
