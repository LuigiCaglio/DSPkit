"""
DSPkit — a digital signal processing toolkit for time series data.
"""

__version__ = "0.8.0"

from dspkit.spectral import (
    fft_spectrum,
    blackman_tukey_psd,
    lag_window,
    LAG_WINDOWS,
    NONNEGATIVE_LAG_WINDOWS,
    psd,
    ar_psd,
    ar_order_selection,
    AR_METHODS,
    csd,
    coherence,
    resolution_bandwidth,
    segment_advice,
    autocorrelation,
    cross_correlation,
)
from dspkit.filters import (
    lowpass,
    highpass,
    bandpass,
    bandstop,
    notch,
    decimate,
    design_filter,
    FilterDesign,
)
from dspkit.utils import (
    detrend,
    rms,
    peak,
    crest_factor,
    integrate,
    differentiate,
    integrate_fft,
    differentiate_fft,
)
from dspkit.timefreq import (
    stft,
    cwt_scalogram,
    wigner_ville,
    smoothed_pseudo_wv,
    synchrosqueeze_stft,
)
from dspkit.frf import (
    frf,
    frf_mimo,
    error_spectrum,
)
from dspkit.response import (
    sdof_response,
    response_spectrum,
    log_decrement,
    random_decrement,
)
from dspkit.instantaneous import (
    analytic_signal,
    hilbert_envelope,
    envelope_spectrum,
    instantaneous_phase,
    instantaneous_freq,
    hilbert_attributes,
)
from dspkit.emd import (
    emd,
    hht,
    hht_marginal_spectrum,
)
from dspkit.peaks import (
    find_peaks,
    peak_bandwidth,
    find_harmonics,
)
from dspkit.indicators import (
    spectral_entropy,
    kurtosis,
    skewness,
    rms_variation,
    frequency_shift,
    energy_variation,
    windowed_stats,
)
from dspkit.multisensor import (
    correlation_matrix,
    coherence_matrix,
    psd_matrix,
    multiple_coherence,
    partial_coherence,
)
from dspkit.cube import (
    SpectralCube,
    spectral_cube,
)
from dspkit.fdd import (
    fdd_svd,
    fdd_peak_picking,
    fdd_mode_shapes,
    efdd_damping,
)
from dspkit.statistics import (
    pdf_estimate,
    histogram,
    joint_histogram,
    covariance_matrix,
    mahalanobis,
    qq_normal,
    normality,
    mutual_information,
    mi_significance,
)
from dspkit.io import (
    load_mat,
    MatRecord,
)
from dspkit.plots import (
    plot_signal,
    plot_fft,
    plot_psd,
    plot_csd,
    plot_coherence,
    plot_autocorrelation,
    plot_cross_correlation,
    plot_spectrogram,
    plot_scalogram,
    plot_wvd,
    plot_peaks,
    plot_singular_values,
    plot_mode_shape,
    plot_pdf,
    plot_joint_histogram,
    plot_correlation_matrix,
    plot_indicators,
)

__all__ = [
    # spectral
    "fft_spectrum",
    "psd",
    "ar_psd",
    "ar_order_selection",
    "AR_METHODS",
    "resolution_bandwidth",
    "segment_advice",
    "csd",
    "coherence",
    "autocorrelation",
    "cross_correlation",
    # filters
    "lowpass",
    "highpass",
    "bandpass",
    "bandstop",
    "notch",
    "decimate",
    "design_filter",
    "FilterDesign",
    # utils
    "detrend",
    "rms",
    "peak",
    "crest_factor",
    "integrate",
    "differentiate",
    "blackman_tukey_psd",
    "lag_window",
    "integrate_fft",
    "differentiate_fft",
    "frf",
    "frf_mimo",
    "error_spectrum",
    "sdof_response",
    "response_spectrum",
    "log_decrement",
    "random_decrement",
    "envelope_spectrum",
    # timefreq
    "stft",
    "cwt_scalogram",
    "wigner_ville",
    "synchrosqueeze_stft",
    "smoothed_pseudo_wv",
    # instantaneous
    "analytic_signal",
    "hilbert_envelope",
    "instantaneous_phase",
    "instantaneous_freq",
    "hilbert_attributes",
    # emd / hht
    "emd",
    "hht",
    "hht_marginal_spectrum",
    # peaks
    "find_peaks",
    "peak_bandwidth",
    "find_harmonics",
    # indicators
    "spectral_entropy",
    "kurtosis",
    "skewness",
    "rms_variation",
    "frequency_shift",
    "energy_variation",
    "windowed_stats",
    # multisensor
    "correlation_matrix",
    "coherence_matrix",
    "psd_matrix",
    "multiple_coherence",
    "partial_coherence",
    # cube
    "SpectralCube",
    "spectral_cube",
    # fdd
    "fdd_svd",
    "fdd_peak_picking",
    "fdd_mode_shapes",
    "efdd_damping",
    # statistics
    "pdf_estimate",
    "histogram",
    "joint_histogram",
    "covariance_matrix",
    "mahalanobis",
    "qq_normal",
    "normality",
    "mutual_information",
    "mi_significance",
    # io
    "load_mat",
    "MatRecord",
    # plots
    "plot_signal",
    "plot_fft",
    "plot_psd",
    "plot_csd",
    "plot_coherence",
    "plot_autocorrelation",
    "plot_cross_correlation",
    "plot_spectrogram",
    "plot_scalogram",
    "plot_wvd",
    "plot_peaks",
    "plot_singular_values",
    "plot_mode_shape",
    "plot_pdf",
    "plot_joint_histogram",
    "plot_correlation_matrix",
    "plot_indicators",
]
