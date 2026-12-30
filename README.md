# kspace-pdff-sim

A purely synthetic, multi-coil MRI Proton Density Fat Fraction (PDFF) and k-space simulation benchmark comparing complex coil-combined, magnitude-only (noncentral-chi), spatially denoised, and direct k-space estimators against analytical Cramér–Rao bounds (CRB).

> **Scientific Positioning:** This is a **computational simulation and research software artifact**. It uses **100% synthetic phantom data**, is **not** a clinical validation study, does **not** establish diagnostic performance, and its outputs must **not** be interpreted as patient measurements.

## Overview & Motivation

Multi-coil PDFF estimation faces a fundamental trade-off between voxelwise noise reduction and ROI-level bias. Discarding phase via root-sum-of-squares (RSS) magnitude introduces Rician/noncentral-chi bias, while spatial Gaussian denoising reduces voxelwise RMSE at the cost of cross-ROI fat bleeding. This simulator quantifies these effects across SNR regimes against analytical Fisher-information CRBs.

## Simulation Model & Mathematical Formulation

- **6-Peak Liver Fat Spectrum (`physics.py`):** Uses the 3T Hamilton et al. (2011) 6-peak liver fat spectrum ($\delta_{\text{ppm}} = [-3.80, -3.40, -2.60, -1.95, -0.50, +0.60]$ relative to water at $4.70\text{ ppm}$):
  $$s(\mathrm{TE}) = (\rho_w + \rho_f \, c(\mathrm{TE})) \, e^{i\phi} \, e^{-R_2^* \mathrm{TE}} \, e^{i 2\pi \psi \mathrm{TE}}, \qquad c(\mathrm{TE}) = \sum_p a_p e^{i 2\pi \Delta f_p \mathrm{TE}}$$
- **Multi-Coil Model (`coils.py`):** 8 synthetic 2D complex coil sensitivities $S_c(y, x)$ normalized so $\sum_{c=1}^C |S_c|^2 = 1$, with i.i.d. complex Gaussian noise $\mathcal{CN}(0, \sigma^2)$ per coil.
- **PDFF Definition:** $\mathrm{PDFF} = \frac{\rho_f}{\rho_w + \rho_f} \in [0, 1]$ (reported in percentage points, pp).
- **Estimators (`solvers.py`, `solvers_2d.py`, `solvers_roi.py`, `solvers_stage4.py`):**
  1. `step1_raw_mc`: Raw multi-coil complex MLE.
  2. `step2_opt_comb`: Optimal Roemer/SENSE coil combination (exact sufficient statistic when sensitivities are known).
  3. `step3_rss_mag`: RSS magnitude MLE under noncentral-$\chi_{2C}$ likelihood.
  4. `step4_rss_denoise`: Step 3 followed by foreground-normalized 2D Gaussian smoothing ($\sigma = 0.8\text{ px}$).
  5. `kspace_direct` vs `img_naive` vs `img_brodsky`: Direct k-space vs image-domain ROI-basis fitting (`stage4_factor1_readout.py`).

## Parameter, Unit, and Assumption Tables

| Symbol | Meaning | Units / Convention |
|---|---|---|
| $\mathrm{TE}$ | Echo time | seconds (`s`) |
| $\Delta f_p$ | Fat peak frequency offset vs. water ($4.70\text{ ppm}$) | $\text{Hz}$ ($\delta_{\text{ppm}} \cdot \bar{\gamma} B_0$, $\bar{\gamma} = 42.577478518\text{ MHz/T}$) |
| $\psi$ | $B_0$ off-resonance field map | $\text{Hz}$ (positive $\psi$ = higher Larmor frequency, matching $\Delta f_p$) |
| $R_2^*$ | Effective transverse relaxation rate | $\text{s}^{-1}$ |
| $\mathrm{PDFF}$ | $\rho_f / (\rho_w + \rho_f)$ | Fraction in $[0, 1]$ internally; RMSE reported in percentage points (`pp`) |

**Model Assumptions:**
- Single shared $R_2^*$ for water and fat; known 6-peak liver fat spectrum (Hamilton et al., 2011) at $B_0 = 3.0\text{ T}$.
- Known coil sensitivities $S_c(y, x)$ ($\sum_c |S_c|^2 = 1$) for `step2_opt_comb`; i.i.d. $\mathcal{CN}(0, \sigma^2)$ noise per coil.
- Unitary 2D orthogonal FFT (`fft2_ortho` / `ifft2_ortho`, preserving Parseval's identity).

## Synthetic Data Generation & Example Results

- **Phantom (`stage4_coil_pipeline.py`):** Synthetic $24\times 24$ circular foreground (`348` foreground voxels) containing 4 ROIs at `4%`, `6%`, `8%`, and `15%` PDFF, evaluated over `50` Monte Carlo seeds.
- **Observed Simulation Finding (`results/stage4_coil_pipeline.json`, `SNR=15`):**
  - Voxelwise PDFF RMSE drops from `26.49 pp` (`step3_rss_mag`) to `4.77 pp` (`step4_rss_denoise`).
  - However, ROI-wise PDFF RMSE and `5%`-threshold misclassification **worsen** under `step4_rss_denoise` due to cross-ROI fat bleeding (`15%` fat leaking into `4%/6%` ROIs), where the unsmoothed CRB no longer applies.
  - `kspace_direct` (`0.00303`) outperforms `img_naive` (`0.00515`) and ties `img_brodsky` (`0.00299`).
- **Convergence Failures (`results/stage4_coil_pipeline.json`, `50` seeds × `348` fg voxels = `17,400` voxel fits per SNR):**
  - Voxelwise `nonconv_count`: `SNR=10` (`step1: 1751`, `step2: 8120`, `step3: 3710`, `step4: 3314`); `SNR=15` (`2091 / 8883 / 4593 / 3576`); `SNR=30` (`3536 / 9428 / 5280 / 3298`).
  - ROI-wise `nonconv_count` (`200` ROI fits per SNR): `SNR=10` (`19 / 19 / 1 / 1`); `SNR=15` (`25 / 25 / 6 / 2`); `SNR=30` (`23 / 23 / 1 / 2`).

## Installation

```bash
git clone https://github.com/YMA0G0/kspace-pdff-sim.git
cd kspace-pdff-sim
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Example Usage & Reproducibility

```bash
# Run the full 50-seed 8-coil pipeline (writes to results/)
python -m kspace_pdff_sim.stage4_coil_pipeline
```

## Tests

```bash
pytest -v tests/
# Verified: 16 passed (CRB/Jacobian finite-difference checks, Parseval/FFT unitarity, noiseless recovery, noncentral-chi gradients)
```

## Limitations

- Synthetic $24\times 24$ phantom only; no real MRI k-space or patient data.
- Known coil sensitivities assumed for `step2_opt_comb`.
- High non-convergence counts occur in voxelwise MLE at low SNR (`SNR=10`), documented in `results/stage4_coil_pipeline.json`.

## References

- Hamilton G. et al., *In vivo characterization of the liver fat 1H MR spectrum*, NMR in Biomedicine, 2011; 24(7): 784–790.
- Hernando D. et al., *MRM*, 2012; 67: 638–644.

## License

MIT License ([LICENSE](LICENSE)).
