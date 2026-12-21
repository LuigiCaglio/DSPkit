"""
Digital filter design and application.

All filters use second-order sections (SOS) internally for numerical stability.
Zero-phase filtering (sosfiltfilt) is the default — suitable for offline analysis.
For causal (real-time) filtering, pass ``zero_phase=False``.

Functions
---------
lowpass     -- Butterworth lowpass
highpass    -- Butterworth highpass
bandpass    -- Butterworth bandpass
bandstop    -- Butterworth bandstop
notch       -- IIR notch (single frequency)
decimate    -- downsample with anti-aliasing lowpass
design_filter -- lowest-order filter for a passband / stopband requirement
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy import signal as _signal


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _apply(sos: np.ndarray, x: np.ndarray, zero_phase: bool) -> np.ndarray:
    if zero_phase:
        return _signal.sosfiltfilt(sos, x)
    return _signal.sosfilt(sos, x)


def _validate_cutoff(cutoff: float, fs: float, label: str = "cutoff") -> None:
    nyq = fs / 2.0
    if not (0 < cutoff < nyq):
        raise ValueError(
            f"{label} must be in (0, {nyq}) Hz for fs={fs} Hz, got {cutoff}"
        )


# ---------------------------------------------------------------------------
# Filter functions
# ---------------------------------------------------------------------------

def lowpass(
    x: np.ndarray,
    fs: float,
    cutoff: float,
    order: int = 4,
    zero_phase: bool = True,
) -> np.ndarray:
    """
    Butterworth lowpass filter.

    Parameters
    ----------
    x : array_like, shape (N,)
        Input signal.
    fs : float
        Sampling frequency [Hz].
    cutoff : float
        -3 dB cutoff frequency [Hz].
    order : int
        Filter order. With ``zero_phase=True`` the effective order is doubled
        (forward + reverse pass).
    zero_phase : bool
        If ``True`` (default), use zero-phase filtering (``sosfiltfilt``).
        If ``False``, use causal filtering (``sosfilt``).

    Returns
    -------
    ndarray, shape (N,)
    """
    _validate_cutoff(cutoff, fs, "cutoff")
    sos = _signal.butter(order, cutoff, btype="low", fs=fs, output="sos")
    return _apply(sos, np.asarray(x, dtype=float), zero_phase)


def highpass(
    x: np.ndarray,
    fs: float,
    cutoff: float,
    order: int = 4,
    zero_phase: bool = True,
) -> np.ndarray:
    """
    Butterworth highpass filter.

    Parameters
    ----------
    x : array_like, shape (N,)
    fs : float
        Sampling frequency [Hz].
    cutoff : float
        -3 dB cutoff frequency [Hz].
    order : int
    zero_phase : bool

    Returns
    -------
    ndarray, shape (N,)
    """
    _validate_cutoff(cutoff, fs, "cutoff")
    sos = _signal.butter(order, cutoff, btype="high", fs=fs, output="sos")
    return _apply(sos, np.asarray(x, dtype=float), zero_phase)


def bandpass(
    x: np.ndarray,
    fs: float,
    low: float,
    high: float,
    order: int = 4,
    zero_phase: bool = True,
) -> np.ndarray:
    """
    Butterworth bandpass filter.

    Parameters
    ----------
    x : array_like, shape (N,)
    fs : float
        Sampling frequency [Hz].
    low : float
        Lower -3 dB cutoff [Hz].
    high : float
        Upper -3 dB cutoff [Hz].
    order : int
        Order of each lowpass/highpass section (total order = 2 * order).
    zero_phase : bool

    Returns
    -------
    ndarray, shape (N,)
    """
    _validate_cutoff(low, fs, "low")
    _validate_cutoff(high, fs, "high")
    if low >= high:
        raise ValueError(f"low ({low}) must be less than high ({high})")
    sos = _signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return _apply(sos, np.asarray(x, dtype=float), zero_phase)


def bandstop(
    x: np.ndarray,
    fs: float,
    low: float,
    high: float,
    order: int = 4,
    zero_phase: bool = True,
) -> np.ndarray:
    """
    Butterworth bandstop (band-reject) filter.

    Parameters
    ----------
    x : array_like, shape (N,)
    fs : float
        Sampling frequency [Hz].
    low : float
        Lower edge of the stop band [Hz].
    high : float
        Upper edge of the stop band [Hz].
    order : int
    zero_phase : bool

    Returns
    -------
    ndarray, shape (N,)
    """
    _validate_cutoff(low, fs, "low")
    _validate_cutoff(high, fs, "high")
    if low >= high:
        raise ValueError(f"low ({low}) must be less than high ({high})")
    sos = _signal.butter(order, [low, high], btype="bandstop", fs=fs, output="sos")
    return _apply(sos, np.asarray(x, dtype=float), zero_phase)


def notch(
    x: np.ndarray,
    fs: float,
    freq: float,
    q: float = 30.0,
    zero_phase: bool = True,
) -> np.ndarray:
    """
    IIR notch filter at a single frequency.

    Common uses: remove mains hum (50 or 60 Hz) or a known harmonic.

    Parameters
    ----------
    x : array_like, shape (N,)
    fs : float
        Sampling frequency [Hz].
    freq : float
        Notch frequency [Hz].
    q : float
        Quality factor. Higher Q → narrower notch.
        Typical values: 10 (broad) to 50 (narrow). Default 30.
    zero_phase : bool

    Returns
    -------
    ndarray, shape (N,)
    """
    _validate_cutoff(freq, fs, "freq")
    b, a = _signal.iirnotch(freq, q, fs=fs)
    x = np.asarray(x, dtype=float)
    if zero_phase:
        return _signal.filtfilt(b, a, x)
    return _signal.lfilter(b, a, x)


def decimate(
    x: np.ndarray,
    fs: float,
    target_fs: float,
    zero_phase: bool = True,
) -> tuple[np.ndarray, float]:
    """
    Downsample a signal with an anti-aliasing lowpass filter.

    The decimation factor must be a positive integer (fs / target_fs).
    For non-integer ratios, use ``scipy.signal.resample_poly`` directly.

    Parameters
    ----------
    x : array_like, shape (N,)
    fs : float
        Original sampling frequency [Hz].
    target_fs : float
        Target sampling frequency [Hz]. Must satisfy ``fs / target_fs``
        is close to a positive integer.
    zero_phase : bool
        If ``True`` (default), use a FIR anti-aliasing filter with
        zero phase delay. If ``False``, use an IIR (Chebyshev type I)
        filter (matches ``scipy.signal.decimate`` default).

    Returns
    -------
    x_decimated : ndarray
        Downsampled signal.
    target_fs : float
        Actual output sampling frequency (same as ``target_fs`` input,
        returned for convenience when chaining calls).
    """
    ratio = fs / target_fs
    q = int(round(ratio))
    if q < 1:
        raise ValueError(f"target_fs ({target_fs}) must be less than fs ({fs})")
    if not np.isclose(ratio, q, rtol=1e-3):
        raise ValueError(
            f"fs / target_fs = {ratio:.4f} is not close to an integer. "
            "For non-integer ratios use scipy.signal.resample_poly."
        )
    ftype = "fir" if zero_phase else "iir"
    x_dec = _signal.decimate(np.asarray(x, dtype=float), q, ftype=ftype, zero_phase=zero_phase)
    return x_dec, float(target_fs)


# ---------------------------------------------------------------------------
# Design from an attenuation target
# ---------------------------------------------------------------------------

#: Largest number of poles :func:`design_filter` accepts.
MAX_POLES = 50
#: Above this many poles a design carries a warning about ringing.
WARN_POLES = 20

_KINDS = {"lowpass": "Low-pass", "highpass": "High-pass",
          "bandpass": "Band-pass", "bandstop": "Band-stop"}
_FAMILIES = {"butter": _signal.buttord, "cheby1": _signal.cheb1ord,
             "cheby2": _signal.cheb2ord, "ellip": _signal.ellipord}


@dataclass(frozen=True)
class FilterDesign:
    """A filter designed by :func:`design_filter`."""

    kind: str
    family: str
    fs: float
    passband: tuple          #: passband edges [Hz]
    stopband: tuple          #: stopband edges [Hz]
    passband_loss: float     #: largest allowed loss, total [dB]
    stopband_atten: float    #: smallest allowed attenuation, total [dB]
    zero_phase: bool
    order: int               #: order of one pass, as scipy counts it
    poles: int               #: poles of one pass (twice the order for band filters)
    wn: tuple                #: natural frequencies [Hz]
    sos: np.ndarray
    passband_db: tuple       #: achieved total gain at each passband edge [dB]
    stopband_db: tuple       #: achieved total gain at each stopband edge [dB]
    warning: str             #: empty when there is nothing to warn about

    @property
    def passes(self) -> int:
        return 2 if self.zero_phase else 1

    @property
    def min_samples(self) -> int:
        """Shortest record :meth:`apply` accepts."""
        if not self.zero_phase:
            return 1
        ntaps = 2 * len(self.sos) + 1
        ntaps -= min(int((self.sos[:, 2] == 0).sum()), int((self.sos[:, 5] == 0).sum()))
        return 3 * ntaps + 1

    def response_db(self, freqs: np.ndarray) -> np.ndarray:
        """Total gain in dB, after both passes if zero-phase. Floored at -240 dB."""
        _, h = _signal.sosfreqz(self.sos, worN=np.asarray(freqs, dtype=float), fs=self.fs)
        mag = np.maximum(np.abs(h), 1e-20)
        return np.maximum(self.passes * 20.0 * np.log10(mag), -240.0)

    def apply(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if len(x) < self.min_samples:
            raise ValueError(
                f"The record has {len(x)} samples; forward-backward filtering with "
                f"this design needs at least {self.min_samples}."
            )
        return _apply(self.sos, x, self.zero_phase)


def _edges(value, kind: str, label: str, fs: float) -> tuple:
    band = kind in ("bandpass", "bandstop")
    values = tuple(float(v) for v in np.atleast_1d(np.asarray(value, dtype=float)))
    if len(values) != (2 if band else 1):
        raise ValueError(f"{_KINDS[kind]} needs {'two' if band else 'one'} {label.lower()} "
                         f"{'edges' if band else 'edge'}.")
    nyq = fs / 2.0
    for v in values:
        if not (np.isfinite(v) and v > 0):
            raise ValueError(f"{label} edges must be finite numbers above 0 Hz.")
        if v >= nyq:
            raise ValueError(f"{label} edges must be below the Nyquist frequency ({nyq:g} Hz).")
    return values


def design_filter(
    kind: str,
    fs: float,
    passband,
    stopband,
    passband_loss: float = 1.0,
    stopband_atten: float = 60.0,
    family: str = "butter",
    zero_phase: bool = True,
) -> FilterDesign:
    """
    Lowest-order filter that meets a passband and a stopband requirement.

    The dB values describe the **total** effect on the data. With
    ``zero_phase=True`` the signal passes the filter twice, so each pass is
    designed for half of each value.

    Parameters
    ----------
    kind : {'lowpass', 'highpass', 'bandpass', 'bandstop'}
    fs : float
        Sampling frequency [Hz].
    passband, stopband : float or pair of float
        Edge frequencies [Hz]; pairs for band filters.
    passband_loss : float
        Largest loss allowed at the passband edges [dB].
    stopband_atten : float
        Smallest attenuation required from the stopband edges on [dB].
    family : {'butter', 'cheby1', 'cheby2', 'ellip'}
    zero_phase : bool

    Returns
    -------
    FilterDesign

    Raises
    ------
    ValueError
        For unusable inputs, or if the target needs more than ``MAX_POLES``.
    """
    if kind not in _KINDS:
        raise ValueError(f"'{kind}' is not a filter type that can be designed from a target.")
    if family not in _FAMILIES:
        raise ValueError(f"'{family}' is not a known filter family.")
    fs, passband_loss, stopband_atten = float(fs), float(passband_loss), float(stopband_atten)
    if not (np.isfinite(fs) and fs > 0):
        raise ValueError("The sample rate has to be greater than zero.")
    wp = _edges(passband, kind, "Passband", fs)
    ws = _edges(stopband, kind, "Stopband", fs)
    if not (np.isfinite(passband_loss) and passband_loss > 0):
        raise ValueError("Passband loss must be above 0 dB.")
    if not (np.isfinite(stopband_atten) and stopband_atten > passband_loss):
        raise ValueError("Stopband attenuation must be larger than the passband loss.")
    if stopband_atten > 200:
        raise ValueError("Stopband attenuation must be at most 200 dB.")
    if kind == "lowpass" and not wp[0] < ws[0]:
        raise ValueError("Low-pass: the stopband edge must be above the passband edge.")
    if kind == "highpass" and not ws[0] < wp[0]:
        raise ValueError("High-pass: the stopband edge must be below the passband edge.")
    if kind == "bandpass" and not ws[0] < wp[0] < wp[1] < ws[1]:
        raise ValueError("Band-pass: the edges must be ordered stopband low < passband low "
                         "< passband high < stopband high.")
    if kind == "bandstop" and not wp[0] < ws[0] < ws[1] < wp[1]:
        raise ValueError("Band-stop: the edges must be ordered passband low < stopband low "
                         "< stopband high < passband high.")

    band = len(wp) == 2
    passes = 2 if zero_phase else 1
    rp, rs = passband_loss / passes, stopband_atten / passes
    arg = (lambda v: list(v)) if band else (lambda v: v[0])
    too_high = (f"This target needs more than {MAX_POLES} poles. Widen the transition band, "
                "ask for less attenuation or choose another family.")
    try:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            order, wn = _FAMILIES[family](arg(wp), arg(ws), rp, rs, fs=fs)
    except (OverflowError, ZeroDivisionError):
        raise ValueError(too_high) from None
    order = int(order)
    poles = order * (2 if band else 1)
    if not 0 < poles <= MAX_POLES:
        raise ValueError(too_high)
    wn = tuple(float(v) for v in np.atleast_1d(wn))

    common = dict(btype=kind, fs=fs, output="sos")
    if family == "butter":
        sos = _signal.butter(order, arg(wn), **common)
    elif family == "cheby1":
        sos = _signal.cheby1(order, rp, arg(wn), **common)
    elif family == "cheby2":
        sos = _signal.cheby2(order, rs, arg(wn), **common)
    else:
        sos = _signal.ellip(order, rp, rs, arg(wn), **common)

    warning = ""
    if poles > WARN_POLES:
        warning = (f"This design has {poles} poles. Expect ringing and long transients "
                   "at both ends of the signal.")
    design = FilterDesign(kind, family, fs, wp, ws, passband_loss, stopband_atten,
                          bool(zero_phase), order, poles, wn, sos, (), (), warning)
    pass_db = tuple(float(v) for v in design.response_db(wp))
    stop_db = tuple(float(v) for v in design.response_db(ws))
    # Guard against a design that lost its precision.
    if (not np.isfinite(sos).all() or min(pass_db) < -passband_loss - 0.01
            or max(stop_db) > -stopband_atten + 0.01):
        raise ValueError("This target cannot be designed accurately. Widen the transition "
                         "band or ask for less attenuation.")
    return replace(design, passband_db=pass_db, stopband_db=stop_db)
