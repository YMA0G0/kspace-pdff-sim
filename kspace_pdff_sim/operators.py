"""Unitary 2D FFT operators for Cartesian k-space <-> image space."""

from __future__ import annotations

import numpy as np


def fft2_ortho(img: np.ndarray) -> np.ndarray:
    """Unitary 2D FFT along the last two axes (norm='ortho', Parseval-preserving)."""
    return np.fft.fft2(img, axes=(-2, -1), norm="ortho")


def ifft2_ortho(kspace: np.ndarray) -> np.ndarray:
    """Unitary 2D inverse FFT along the last two axes (norm='ortho', Parseval-preserving)."""
    return np.fft.ifft2(kspace, axes=(-2, -1), norm="ortho")
