"""Tests for dspkit.filters.design_filter: a design must really meet its target."""

import numpy as np
import pytest

from dspkit.filters import design_filter

FS = 200.0
FAMILIES = ["butter", "cheby1", "cheby2", "ellip"]
CASES = [
    ("lowpass", 5.0, 8.0),
    ("highpass", 8.0, 5.0),
    ("bandpass", (10.0, 20.0), (7.0, 28.0)),
    ("bandstop", (10.0, 30.0), (15.0, 22.0)),
]


def _measured_db(design, freq, n=40000):
    """Gain of a tone actually filtered, away from the ends of the record."""
    t = np.arange(n) / design.fs
    x = np.sin(2 * np.pi * freq * t)
    y = design.apply(x)
    mid = slice(n // 4, 3 * n // 4)
    return 20 * np.log10(np.std(y[mid]) / np.std(x[mid]))


@pytest.mark.parametrize("zero_phase", [True, False])
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("kind,wp,ws", CASES)
def test_meets_target_at_edges_and_on_signals(kind, wp, ws, family, zero_phase):
    d = design_filter(kind, FS, wp, ws, 1.0, 40.0, family, zero_phase)
    assert min(d.passband_db) >= -1.01
    assert max(d.stopband_db) <= -39.99
    for f in np.atleast_1d(wp):
        assert _measured_db(d, f) >= -1.05
    for f in np.atleast_1d(ws):
        assert _measured_db(d, f) <= -39.9


@pytest.mark.parametrize("family", FAMILIES)
def test_targets_are_total_not_per_pass(family):
    """Zero-phase halves the per-pass values, so it needs no higher order."""
    zp = design_filter("lowpass", FS, 5, 8, 3, 60, family, True)
    causal = design_filter("lowpass", FS, 5, 8, 3, 60, family, False)
    assert zp.order <= causal.order
    assert zp.passband_db[0] >= -3.01 and zp.passband_db[0] < -2.0


def test_known_orders():
    orders = [design_filter("lowpass", 100, 5, 8, 3, 60, f).order for f in FAMILIES]
    assert orders == [9, 5, 5, 4]


def test_response_floor_is_finite():
    d = design_filter("lowpass", FS, 5, 8)
    assert np.isfinite(d.response_db(np.linspace(0, FS / 2, 101))).all()


def test_warning_and_refusal():
    assert design_filter("lowpass", 100, 5, 8).warning == ""
    assert "poles" in design_filter("bandpass", 100, (5, 15), (4, 18), 1, 60).warning
    with pytest.raises(ValueError, match="more than 50 poles"):
        design_filter("lowpass", 1000, 5, 5.5, 1, 80)
    with pytest.raises(ValueError, match="more than 50 poles"):
        design_filter("lowpass", 1000, 5, 5 + 1e-13, 1, 80)


def test_short_record_is_refused():
    d = design_filter("lowpass", FS, 5, 8)
    d.apply(np.zeros(d.min_samples))
    with pytest.raises(ValueError, match="at least"):
        d.apply(np.zeros(d.min_samples - 1))


@pytest.mark.parametrize("args,message", [
    (("lowpass", FS, 8, 5), "above the passband"),
    (("highpass", FS, 5, 8), "below the passband"),
    (("bandpass", FS, (10, 20), (12, 28)), "Band-pass"),
    (("bandstop", FS, (10, 30), (5, 22)), "Band-stop"),
    (("lowpass", FS, 5, 100), "Nyquist"),
    (("lowpass", FS, 0, 8), "above 0 Hz"),
    (("lowpass", FS, float("nan"), 8), "finite"),
    (("lowpass", FS, 5, 8, 0, 60), "above 0 dB"),
    (("lowpass", FS, 5, 8, 3, 3), "larger than"),
    (("lowpass", FS, 5, 8, 1, float("inf")), "larger than"),
    (("lowpass", FS, 5, 8, 1, 500), "at most 200"),
    (("notch", FS, 5, 8), "filter type"),
    (("lowpass", FS, 5, 8, 1, 60, "bessel"), "family"),
    (("bandpass", FS, 10, 28), "two"),
])
def test_validation(args, message):
    with pytest.raises(ValueError, match=message):
        design_filter(*args)
