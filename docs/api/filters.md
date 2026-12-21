# Filters

Zero-phase IIR filtering and decimation.

The cutoff-and-order filters use Butterworth SOS design (`scipy.signal.butter` + `sosfiltfilt`) for numerical stability and zero group-delay distortion — appropriate for offline SHM analysis where phase matters. [`design_filter`](#design-from-an-attenuation-target) instead takes the requirement and picks the order.

!!! note "Zero-phase vs causal"
    `zero_phase=True` (default) applies the filter twice (forward + backward), doubling the effective order and producing exactly zero phase shift. Set `zero_phase=False` for causal (real-time) processing.

![Filtering and utilities example](../images/filters_utils.png)

---

::: dspkit.filters.lowpass

---

::: dspkit.filters.highpass

---

::: dspkit.filters.bandpass

---

::: dspkit.filters.bandstop

---

::: dspkit.filters.notch

---

::: dspkit.filters.decimate

---

## Design from an attenuation target

State the passband edge, the stopband edge and the two dB values; `design_filter` returns the lowest-order filter that meets them.

```python
design = dsp.design_filter("lowpass", fs, passband=5, stopband=8,
                           passband_loss=1, stopband_atten=60, family="butter")
y = design.apply(x)
design.order, design.passband_db, design.stopband_db
```

The dB values are the **total** effect on the data. With `zero_phase=True` the signal passes the filter twice, so each pass is designed for half of each value. This differs from `lowpass` and its siblings, whose cutoff is the -3 dB point of one pass (-6 dB after `zero_phase`).

| `family` | Passband | Stopband | Order |
| --- | --- | --- | --- |
| `butter` | flat | falls steadily | highest |
| `cheby1` | ripple up to the allowed loss | falls steadily | lower |
| `cheby2` | flat | ripple | lower |
| `ellip` | ripple | ripple | lowest |

Targets needing more than 50 poles are refused; above 20 the design carries a warning. Band filters have twice as many poles as their order.

::: dspkit.filters.design_filter

::: dspkit.filters.FilterDesign
