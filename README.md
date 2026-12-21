# DSPkit

[![CI](https://github.com/LuigiCaglio/DSPkit/actions/workflows/ci.yml/badge.svg)](https://github.com/LuigiCaglio/DSPkit/actions/workflows/ci.yml)
[![Docs](https://github.com/LuigiCaglio/DSPkit/actions/workflows/docs.yml/badge.svg)](https://LuigiCaglio.github.io/DSPkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/LuigiCaglio/DSPkit/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://zenodo.org/badge/1175596692.svg)](https://doi.org/10.5281/zenodo.22257118)

**[Documentation](https://LuigiCaglio.github.io/DSPkit)** · **[Local web app](https://github.com/LuigiCaglio/DSPkit-app)**

A lightweight Digital Signal Processing (DSP) toolkit for time series data. Mostly for plotting and visual analysis.
Based on NumPy + SciPy + Matplotlib.

---

## Features

| Module | Functions |
|---|---|
| `spectral` | FFT amplitude spectrum, Welch PSD, Blackman-Tukey PSD, AR (Burg / Yule-Walker) PSD, CSD, coherence, autocorrelation, resolution bandwidth and segment-length advice |
| `filters` | Lowpass / highpass / bandpass / bandstop / notch filters, design from a stopband attenuation target, decimation |
| `utils` | Detrend, RMS, peak, crest factor, integration, differentiation |
| `timefreq` | STFT spectrogram, CWT scalogram (Morlet), Wigner-Ville, Smoothed Pseudo WVD |
| `instantaneous` | Hilbert envelope, instantaneous phase & frequency |
| `emd` | Empirical Mode Decomposition, Hilbert-Huang Transform, marginal spectrum |
| `peaks` | Peak detection, bandwidth / Q-factor estimation, harmonic identification |
| `indicators` | Spectral entropy, kurtosis, skewness, RMS / energy / frequency tracking |
| `frf` | H1 / H2 / H3 estimators with coherence, MIMO FRFs with input conditioning, error spectrum of a linear predictor |
| `response` | SDOF response, response spectrum, log decrement, random decrement |
| `multisensor` | Correlation matrix, coherence matrix, PSD matrix, multiple and partial coherence |
| `fdd` | Frequency Domain Decomposition (FDD/EFDD) — natural frequencies, mode shapes, damping |
| `statistics` | PDF estimation (KDE), histograms, joint distributions, covariance, Mahalanobis distance, normality assessment, mutual information |
| `io` | Read MATLAB `.mat` files into channels, sample rate and channel names |
| `plots` | Thin matplotlib wrappers for every analysis output |

---

## Installation

```bash
pip install dspkit-toolbox
```

The package is imported as `dspkit`. Install it, not `dspkit`, which on PyPI is
an unrelated project with the same import name. If you installed DSPkit from
GitHub before, run `pip uninstall dspkit` first.

**Requirements:** Python ≥ 3.10, NumPy ≥ 1.24, SciPy ≥ 1.10, Matplotlib ≥ 3.7

---

## Quick start

```python
import numpy as np
import dspkit as dsp

# Simulate a 2DOF structural response
from dspkit._testing import generate_2dof, natural_frequencies_2dof

fs = 1000.0
t, a1, a2 = generate_2dof(duration=60.0, fs=fs, noise_std=1.0,
                           output="acceleration", seed=42)

# Welch PSD
freqs, Pxx = dsp.psd(a1, fs, nperseg=4096)
dsp.plot_psd(freqs, Pxx, title="Welch PSD — mass 1")

# Peak detection
peak_freqs, peak_vals, proms = dsp.find_peaks(freqs, Pxx, distance_hz=5.0)
dsp.plot_peaks(freqs, Pxx, peak_freqs, peak_vals, db=True)

# FDD — Operational Modal Analysis
data = np.vstack([a1, a2])
freqs, S, U = dsp.fdd_svd(data, fs, nperseg=4096)
peak_freqs, peak_idx = dsp.fdd_peak_picking(freqs, S, distance_hz=5.0, max_peaks=2)
modes = dsp.fdd_mode_shapes(U, peak_idx)
dsp.plot_singular_values(freqs, S, peak_freqs=peak_freqs)

# Bandpass filter around first mode
fn1, fn2 = natural_frequencies_2dof()
a1_bp = dsp.bandpass(a1, fs, low=fn1 - 3, high=fn1 + 3)

# Hilbert envelope
env, phase, fi = dsp.hilbert_attributes(a1_bp, fs)

# EMD
imfs, residue = dsp.emd(a1)
envs, inst_freqs = dsp.hht(imfs, fs)

# PDF estimation
xi, density = dsp.pdf_estimate(a1)
dsp.plot_pdf(xi, density, hist_data=a1)
```

---

## Examples

Runnable scripts with plots are in the [`examples/`](https://github.com/LuigiCaglio/DSPkit/tree/main/examples) folder:

| Script | Demonstrates |
|---|---|
| `example_spectral.py` | FFT, Welch PSD, coherence, autocorrelation |
| `example_filters_utils.py` | Filtering, notch, decimation, integration, signal metrics |
| `example_timefreq.py` | STFT, CWT, Wigner-Ville, Smoothed Pseudo WVD |
| `example_instantaneous.py` | Hilbert envelope, instantaneous frequency & phase |
| `example_emd.py` | EMD, HHT time-frequency scatter, marginal spectrum, damping |
| `example_peaks_indicators.py` | Peak detection, bandwidth, harmonics, SHM indicators |
| `example_fdd.py` | FDD/EFDD: singular values, mode shapes, damping estimation |
| `example_multisensor_stats.py` | Correlation/coherence matrices, PDF, joint distributions, Mahalanobis |

```bash
python examples/example_spectral.py
```

---

## Documentation

Full API reference and narrative guides:
**[https://LuigiCaglio.github.io/DSPkit](https://LuigiCaglio.github.io/DSPkit)**

To build docs locally:

```bash
pip install -e ".[docs]"
mkdocs serve
```

---

## Development

```bash
pip install -e ".[dev]"
pytest
```

---

## License

[MIT](https://github.com/LuigiCaglio/DSPkit/blob/main/LICENSE)
