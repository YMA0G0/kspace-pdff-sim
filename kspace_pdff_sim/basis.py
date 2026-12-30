"""Smooth low-order spatial basis for phi and psi fields."""

from __future__ import annotations

import numpy as np


def poly2d_ortho_basis(fg_mask: np.ndarray, degree: int = 2) -> np.ndarray:
    """Return orthonormal 2D polynomial basis B of shape (N_fg, N_basis) over fg_mask."""
    ny, nx = fg_mask.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    yn = (yy[fg_mask] - (ny - 1) / 2.0) / max(ny / 2.0, 1.0)
    xn = (xx[fg_mask] - (nx - 1) / 2.0) / max(nx / 2.0, 1.0)

    cols = []
    for total_deg in range(degree + 1):
        for py in range(total_deg + 1):
            px = total_deg - py
            cols.append((xn ** px) * (yn ** py))
    mat = np.column_stack(cols)
    q, _ = np.linalg.qr(mat)
    # Ensure first basis column has positive mean (represents constant offset)
    if np.mean(q[:, 0]) < 0:
        q[:, 0] *= -1.0
    return q
