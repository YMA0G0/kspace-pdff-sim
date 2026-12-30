"""Physical forward model, multi-peak fat spectrum, and analytical Jacobians.

Fat spectrum source:
    Hamilton G, Yokoo T, Bydder M, Cruite I, Schroeder ME, Sirlin CB, Middleton MS.
    "In vivo characterization of the liver fat 1H MR spectrum."
    NMR in Biomedicine, 2011; 24(7): 784-790.
    (6-peak liver fat model as standardized in Hernando et al., MRM 2012; 67: 638-644
    and the ISMRM Fat-Water Toolbox.)

Sign convention:
    Water resonance is at 4.70 ppm. Upfield fat resonances (0.90, 1.30, 2.10, 2.75, 4.20 ppm)
    have LOWER Larmor frequencies than water (df_p < 0), while the olefinic peak (5.30 ppm)
    has a HIGHER Larmor frequency than water (df_p > 0).
    In the forward model:
        s(TE) = (rho_w + rho_f * c(TE)) * exp(i * phi) * exp(-R2s * TE) * exp(i * 2*pi * psi * TE)
        c(TE) = sum_p a_p * exp(i * 2*pi * df_p * TE)
    positive psi corresponds to higher Larmor frequency (same sign convention as df_p).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# Gyromagnetic ratio for 1H in MHz/T (CODATA)
GAMMA_BAR_MHZ_PER_T = 42.577478518

# Hamilton et al. (2011) 6-peak human liver fat spectrum at 3T:
# Chemical shifts relative to water (4.70 ppm) in ppm:
#   0.90 ppm (-3.80), 1.30 ppm (-3.40), 2.10 ppm (-2.60),
#   2.75 ppm (-1.95), 4.20 ppm (-0.50), 5.30 ppm (+0.60)
HAMILTON_2011_DELTA_PPM = np.array([-3.80, -3.40, -2.60, -1.95, -0.50, 0.60], dtype=np.float64)
_RAW_WEIGHTS = np.array([0.087, 0.693, 0.128, 0.004, 0.039, 0.048], dtype=np.float64)
HAMILTON_2011_WEIGHTS = _RAW_WEIGHTS / np.sum(_RAW_WEIGHTS)


@dataclass(frozen=True)
class FatSpectrum:
    """Multi-peak (or single-peak) fat spectrum specification."""

    name: str
    delta_ppm: np.ndarray
    weights: np.ndarray
    b0_tesla: float = 3.0

    def __post_init__(self) -> None:
        if self.delta_ppm.shape != self.weights.shape:
            raise ValueError("delta_ppm and weights must have the same shape.")
        if not np.isclose(np.sum(self.weights), 1.0, atol=1e-6):
            raise ValueError(f"weights must sum to 1.0, got {np.sum(self.weights)}")

    @property
    def df_hz(self) -> np.ndarray:
        """Frequency offsets relative to water in Hz at b0_tesla."""
        f0_mhz = GAMMA_BAR_MHZ_PER_T * self.b0_tesla
        return self.delta_ppm * f0_mhz

    def c_te(self, te_sec: np.ndarray) -> np.ndarray:
        """Complex fat dephasing factor c(TE) = sum_p a_p * exp(i * 2*pi * df_p * TE)."""
        te_sec = np.asarray(te_sec, dtype=np.float64)
        phase = 2.0 * np.pi * te_sec[:, None] * self.df_hz[None, :]
        return np.sum(self.weights[None, :] * np.exp(1j * phase), axis=1)


def hamilton_2011_3t() -> FatSpectrum:
    """Return the default 3T 6-peak liver fat spectrum (Hamilton et al. 2011)."""
    return FatSpectrum(
        name="Hamilton2011_6peak_3T",
        delta_ppm=HAMILTON_2011_DELTA_PPM.copy(),
        weights=HAMILTON_2011_WEIGHTS.copy(),
        b0_tesla=3.0,
    )


def single_peak_3t() -> FatSpectrum:
    """Return a single-peak (-3.40 ppm) 3T fat spectrum (for Stage 5 misspecification)."""
    return FatSpectrum(
        name="SinglePeak_3T",
        delta_ppm=np.array([-3.40], dtype=np.float64),
        weights=np.array([1.0], dtype=np.float64),
        b0_tesla=3.0,
    )


def default_echo_times(n_echoes: int = 6, te1_ms: float = 1.2, spacing_ms: float = 1.0) -> np.ndarray:
    """Return echo times in seconds: default [1.2, 2.2, 3.2, 4.2, 5.2, 6.2] ms."""
    return (te1_ms + np.arange(n_echoes, dtype=np.float64) * spacing_ms) * 1e-3


def forward_signal_1voxel(
    theta: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
) -> np.ndarray:
    """Compute 1-voxel multi-echo GRE signal s(TE) in C^M.

    Args:
        theta: [rho_w, rho_f, phi, R2s, psi], where R2s is in s^-1 and psi in Hz.
        te_sec: Echo times in seconds, shape (M,).
        spectrum: FatSpectrum instance.

    Returns:
        Complex signal array of shape (M,).
    """
    rho_w, rho_f, phi, r2s, psi = [float(x) for x in theta]
    te_sec = np.asarray(te_sec, dtype=np.float64)
    c = spectrum.c_te(te_sec)
    e = np.exp(1j * phi - r2s * te_sec + 1j * 2.0 * np.pi * psi * te_sec)
    return (rho_w + rho_f * c) * e


def jacobian_1voxel(
    theta: np.ndarray,
    te_sec: np.ndarray,
    spectrum: FatSpectrum,
) -> np.ndarray:
    """Compute complex analytical Jacobian ds/dtheta of shape (M, 5).

    Columns correspond to [rho_w, rho_f, phi, R2s, psi].
    """
    rho_w, rho_f, phi, r2s, psi = [float(x) for x in theta]
    te_sec = np.asarray(te_sec, dtype=np.float64)
    c = spectrum.c_te(te_sec)
    e = np.exp(1j * phi - r2s * te_sec + 1j * 2.0 * np.pi * psi * te_sec)
    s = (rho_w + rho_f * c) * e

    jac = np.empty((te_sec.size, 5), dtype=np.complex128)
    jac[:, 0] = e
    jac[:, 1] = c * e
    jac[:, 2] = 1j * s
    jac[:, 3] = -te_sec * s
    jac[:, 4] = 1j * 2.0 * np.pi * te_sec * s
    return jac


def compute_pdff(rho_w: float | np.ndarray, rho_f: float | np.ndarray) -> float | np.ndarray:
    """Compute PDFF = rho_f / (rho_w + rho_f)."""
    denom = rho_w + rho_f
    if isinstance(denom, np.ndarray):
        return np.divide(rho_f, denom, out=np.zeros_like(denom, dtype=np.float64), where=denom > 0)
    return rho_f / denom if denom > 0 else 0.0


def pdff_gradient(theta: np.ndarray) -> np.ndarray:
    """Gradient of PDFF = rho_f / (rho_w + rho_f) wrt [rho_w, rho_f, phi, R2s, psi]."""
    rho_w, rho_f = float(theta[0]), float(theta[1])
    denom = rho_w + rho_f
    if denom <= 0:
        raise ValueError("rho_w + rho_f must be positive to compute PDFF gradient.")
    denom_sq = denom * denom
    return np.array([-rho_f / denom_sq, rho_w / denom_sq, 0.0, 0.0, 0.0], dtype=np.float64)
