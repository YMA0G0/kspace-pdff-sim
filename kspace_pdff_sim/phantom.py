"""2D liver-like multi-ROI phantom generator for Stages 2-5."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .physics import FatSpectrum, compute_pdff


@dataclass(frozen=True)
class Phantom2D:
    """2D multi-echo GRE phantom with ground-truth parameter maps and ROI masks."""

    ny: int
    nx: int
    rho_w: np.ndarray
    rho_f: np.ndarray
    phi: np.ndarray
    r2s: np.ndarray
    psi: np.ndarray
    pdff: np.ndarray
    fg_mask: np.ndarray
    roi_labels: np.ndarray
    roi_names: dict[int, str]


def make_liver_phantom_2d(ny: int = 24, nx: int = 24) -> Phantom2D:
    """Create a 24x24 2D phantom with 4 liver/steatosis ROIs inside an elliptical body."""
    yy, xx = np.mgrid[0:ny, 0:nx]
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    yn = (yy - cy) / (0.44 * ny)
    xn = (xx - cx) / (0.44 * nx)
    fg_mask = (yn ** 2 + xn ** 2) <= 1.0

    rho_w = np.zeros((ny, nx), dtype=np.float64)
    rho_f = np.zeros((ny, nx), dtype=np.float64)
    r2s = np.zeros((ny, nx), dtype=np.float64)
    roi_labels = np.zeros((ny, nx), dtype=np.int32)

    # Smooth background phase and B0 field map across foreground
    phi = np.where(fg_mask, 0.35 + 0.25 * np.sin(2.0 * yn) * np.cos(1.5 * xn), 0.0)
    psi = np.where(fg_mask, 20.0 + 30.0 * xn - 15.0 * yn, 0.0)

    # Partition foreground into 4 quadrants / ROIs with distinct PDFF and R2*
    roi1 = fg_mask & (yy < cy) & (xx < cx)   # Normal liver: PDFF=3%, R2*=45
    roi2 = fg_mask & (yy < cy) & (xx >= cx)  # Mild steatosis: PDFF=10%, R2*=55
    roi3 = fg_mask & (yy >= cy) & (xx < cx)  # Moderate steatosis: PDFF=22%, R2*=65
    roi4 = fg_mask & (yy >= cy) & (xx >= cx) # Iron + mild fat: PDFF=8%, R2*=110

    specs = [
        (1, roi1, 0.97, 0.03, 45.0),
        (2, roi2, 0.90, 0.10, 55.0),
        (3, roi3, 0.78, 0.22, 65.0),
        (4, roi4, 0.92, 0.08, 110.0),
    ]
    for label, mask, w_val, f_val, r2_val in specs:
        roi_labels[mask] = label
        rho_w[mask] = w_val
        rho_f[mask] = f_val
        r2s[mask] = r2_val

    pdff = np.where(fg_mask, compute_pdff(rho_w, rho_f), 0.0)
    roi_names = {
        1: "Normal (PDFF=3%, R2*=45)",
        2: "Mild (PDFF=10%, R2*=55)",
        3: "Moderate (PDFF=22%, R2*=65)",
        4: "Iron+Fat (PDFF=8%, R2*=110)",
    }
    return Phantom2D(
        ny=ny,
        nx=nx,
        rho_w=rho_w,
        rho_f=rho_f,
        phi=phi,
        r2s=r2s,
        psi=psi,
        pdff=pdff,
        fg_mask=fg_mask,
        roi_labels=roi_labels,
        roi_names=roi_names,
    )


def forward_image_2d(
    rho_w: np.ndarray,
    rho_f: np.ndarray,
    phi: np.ndarray,
    r2s: np.ndarray,
    psi: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
) -> np.ndarray:
    """Compute 2D multi-echo complex image stack of shape (M, Ny, Nx)."""
    te = te_sec[:, None, None]
    c = spectrum.c_te(te_sec)[:, None, None]
    e = np.exp(1j * phi[None, :, :] - r2s[None, :, :] * te + 1j * 2.0 * np.pi * psi[None, :, :] * te)
    return (rho_w[None, :, :] + rho_f[None, :, :] * c) * e
